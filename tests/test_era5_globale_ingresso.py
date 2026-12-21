"""ERA5 globale a 2 gradi come terza griglia (todo A27): lettore, slot non scritti, ingresso,
statistiche, campione, config e avvio dell'addestramento. Store sintetici piccoli."""

from __future__ import annotations

import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import xarray as xr
from test_dataset import LettoreFinto, stats_neutre

import dwf.train as train
from dwf.config import Config
from dwf.data.dataset import (
    KEY_FEATURES,
    DatasetError,
    WeatherWindowDataset,
    chiama_rete,
    ingressi_rete,
    split_baselines,
)
from dwf.data.era5_globale import (
    CAMPI_AZZERATI_NEL_RIQUADRO,
    CAMPI_ERA5_GLOBALE,
    KEY_ERA5_GLOBALE,
    LATITUDINI_ERA5_GLOBALE,
    LONGITUDINI_ERA5_GLOBALE,
    Era5GlobaleError,
    LettoreEra5Globale,
    geometria_era5_globale,
    ingresso_era5_globale,
    n_canali_era5_globale,
    nome_statistica,
    statistiche_era5_globale,
    unisci_statistiche,
)
from dwf.data.features import InputLayout, NormStats
from dwf.data.finestra_ifs import LettoreFinestra
from dwf.data.ingressi_ifs import IngressiIfsError, LettoreIngressiIfs, ingressi_ifs_del_modello
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.griglia_globale import _geometria
from dwf.predict import predict_window
from dwf.provenienza import _configurazione_canonica, impronta_configurazione
from scripts import previsione_operativa as operativa
from scripts import scarica_era5_globale as scarico

RADICE = Path(__file__).resolve().parents[1]
PROVA = RADICE / "configs" / "h_6h_5g_grezzi_globale.yaml"
ORIGINE = np.datetime64("2002-01-01T00", "ns")
PASSO = np.timedelta64(6, "h")
RIQUADRO = scarico.maschera_riquadro()


def tempi(n_slot: int) -> np.ndarray:
    return ORIGINE + np.arange(n_slot) * PASSO


def valore_atteso(campo: str, slot: int, scarto: float = 0.0) -> np.ndarray:
    """Il campo di `store_globale` allo slot: 10 * (posizione del campo + 1) + slot + `scarto`, piu'
    un gradiente in latitudine; 0 nel riquadro per i campi che lo store regionale ha gia'."""
    base = 10.0 * (CAMPI_ERA5_GLOBALE.index(campo) + 1) + slot + scarto
    valori = base + 0.01 * np.arange(91)[:, None] + np.zeros((1, 180))
    if campo in CAMPI_AZZERATI_NEL_RIQUADRO:
        valori = np.where(RIQUADRO, 0.0, valori)
    return valori.astype(np.float32)


def store_globale(
    percorso: Path, n_slot: int, non_scritti: tuple[int, ...] = (), scarto: float = 0.0
) -> Path:
    """Store con la struttura di `scarica_era5_globale.crea_store`, corto sull'asse degli slot;
    `scarto` distingue uno store di analisi IFS da quello ERA5."""
    dimensioni = ("slot", "latitude", "longitude")
    dati: dict[str, Any] = {
        campo: (
            dimensioni,
            np.stack([valore_atteso(campo, slot, scarto) for slot in range(n_slot)]),
        )
        for campo in CAMPI_ERA5_GLOBALE
    }
    scritto = np.ones(n_slot, dtype=np.uint8)
    scritto[list(non_scritti)] = 0
    dati["scritto"] = (("slot",), scritto)
    dati["riquadro_h"] = (("latitude", "longitude"), RIQUADRO.astype(np.uint8))
    xr.Dataset(
        dati,
        coords={
            "valid_time": ("slot", tempi(n_slot)),
            "latitude": LATITUDINI_ERA5_GLOBALE,
            "longitude": LONGITUDINI_ERA5_GLOBALE,
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    return percorso


def stats_globali(media: float = 0.0, deviazione: float = 1.0) -> NormStats:
    nomi = [nome_statistica(campo) for campo in CAMPI_ERA5_GLOBALE]
    return NormStats(
        mean=dict.fromkeys(nomi, media),
        std=dict.fromkeys(nomi, deviazione),
        transform=dict.fromkeys(nomi, "identity"),
        scale=dict.fromkeys(nomi, 1.0),
        computed_on_split="train",
    )


class LettoreConGlobale(LettoreFinto):
    """`LettoreFinto` con accanto un lettore ERA5 globale vero su uno store sintetico; istanti
    senza fuso come quelli di `ZarrWindowReader`."""

    def __init__(self, layout: InputLayout, globale: LettoreEra5Globale) -> None:
        super().__init__(layout)
        self.lettore_globale = globale
        self.riquadro_globale = globale.riquadro

    def valid_time(self, slot_index: int) -> datetime:
        return super().valid_time(slot_index).replace(tzinfo=None)

    def campi_globali(self, start: int, length: int) -> dict[str, np.ndarray]:
        return self.lettore_globale.finestra(start, length)


def test_i_campi_sono_quelli_dello_scarico() -> None:
    assert tuple(campo.nome for campo in scarico.CAMPI) == CAMPI_ERA5_GLOBALE
    regionali = {campo.nome for campo in scarico.CAMPI if campo.nel_regionale}
    assert regionali == set(CAMPI_AZZERATI_NEL_RIQUADRO)
    np.testing.assert_array_equal(scarico.LATITUDINI, LATITUDINI_ERA5_GLOBALE)
    np.testing.assert_array_equal(scarico.LONGITUDINI, LONGITUDINI_ERA5_GLOBALE)


def test_il_lettore_non_legge_slot_non_scritti_ne_oltre_lo_store(tmp_path: Path) -> None:
    lettore = LettoreEra5Globale(
        store_globale(tmp_path / "globale.zarr", 8, non_scritti=(5,)), tempi_regionali=tempi(12)
    )
    finestra = lettore.finestra(1, 3)
    assert set(finestra) == set(CAMPI_ERA5_GLOBALE)
    for campo in ("u250", "t2m"):
        assert finestra[campo].shape == (3, 91, 180) and finestra[campo].dtype == np.float32
        np.testing.assert_array_equal(finestra[campo][2], valore_atteso(campo, 3))
    # Lo slot 5 non e' scritto e lo store finisce all'8, mentre quello regionale continua.
    assert lettore.inizi_non_scritti([0, 3, 4, 5, 6, 7], 2) == [4, 5, 7]
    for inizio, lunghezza in ((4, 3), (6, 3)):
        with pytest.raises(Era5GlobaleError, match="non scritti"):
            lettore.finestra(inizio, lunghezza)
    assert lettore.finestra(6, 2)["v10"].shape == (2, 91, 180)
    copia = pickle.loads(pickle.dumps(lettore))
    np.testing.assert_array_equal(copia.finestra(1, 1)["z250"], finestra["z250"][:1])
    np.testing.assert_array_equal(copia.riquadro, RIQUADRO)


def test_il_lettore_rifiuta_un_altro_asse_degli_slot_e_uno_store_assente(tmp_path: Path) -> None:
    percorso = store_globale(tmp_path / "globale.zarr", 4)
    with pytest.raises(Era5GlobaleError, match="slot"):
        LettoreEra5Globale(percorso, tempi_regionali=tempi(6) + PASSO)
    with pytest.raises(Era5GlobaleError, match="assente"):
        LettoreEra5Globale(tmp_path / "manca.zarr")


def test_statistiche_proprie_fuori_dal_riquadro_per_i_campi_azzerati(tmp_path: Path) -> None:
    lettore = LettoreEra5Globale(store_globale(tmp_path / "globale.zarr", 4, non_scritti=(3,)))
    stats = statistiche_era5_globale(lettore, [0, 1, 2])
    for campo in ("t2m", "u250"):
        campi = np.stack([valore_atteso(campo, slot) for slot in range(3)])
        attesi = campi[:, ~RIQUADRO] if campo in CAMPI_AZZERATI_NEL_RIQUADRO else campi
        assert stats.mean[nome_statistica(campo)] == pytest.approx(attesi.mean(), rel=1e-6)
        assert stats.std[nome_statistica(campo)] == pytest.approx(attesi.std(), rel=1e-4)
    with pytest.raises(Era5GlobaleError, match="non scritti"):
        statistiche_era5_globale(lettore, [2, 3])
    regionali = stats_neutre(InputLayout.from_config(Config.load(RADICE / "configs/default.yaml")))
    unite = unisci_statistiche(regionali, stats)
    assert set(unite.mean) == set(regionali.mean) | set(stats.mean)
    assert unite.mean["t2m"] == 0.0 and unite.mean[nome_statistica("t2m")] > 100.0
    with pytest.raises(Era5GlobaleError, match="due volte"):
        unisci_statistiche(unite, stats)


def test_l_ingresso_azzera_nel_riquadro_solo_i_campi_regionali() -> None:
    slot = 2
    valori = {
        campo: np.stack([valore_atteso(campo, passo) for passo in range(slot)])
        for campo in CAMPI_ERA5_GLOBALE
    }
    ingresso = ingresso_era5_globale(valori, stats_globali(media=5.0, deviazione=2.0), RIQUADRO)
    assert ingresso.shape == (n_canali_era5_globale(slot), 91, 180)
    assert ingresso.dtype == np.float32

    def canale(campo: str, passo: int) -> np.ndarray:
        return ingresso[CAMPI_ERA5_GLOBALE.index(campo) * slot + passo]

    attesa_t2m = (valore_atteso("t2m", 1) - 5.0) / 2.0
    np.testing.assert_allclose(canale("t2m", 1)[~RIQUADRO], attesa_t2m[~RIQUADRO], rtol=1e-6)
    assert not canale("t2m", 1)[RIQUADRO].any()
    # Il vento a 250 hPa resta anche dentro il riquadro: lo store regionale non lo ha.
    np.testing.assert_allclose(canale("u250", 0), (valore_atteso("u250", 0) - 5.0) / 2.0)
    statici = ingresso[-3:]
    np.testing.assert_array_equal(statici[0], RIQUADRO.astype(np.float32))
    seno = np.sin(np.radians(LATITUDINI_ERA5_GLOBALE))
    np.testing.assert_allclose(statici[1, :, 7], seno, atol=1e-6)
    np.testing.assert_allclose(statici[2, 45], 1.0, atol=1e-6)


def test_il_campione_porta_l_ingresso_globale_fino_alla_rete(tmp_path: Path) -> None:
    base = Config.load(RADICE / "configs" / "default.yaml")
    # Non si rivalida: default.yaml ha l'architettura globale e slot alle 06, 12 e 18.
    config = base.model_copy(
        update={"features": base.features.model_copy(update={"include_era5_globale": True})}
    )
    layout = InputLayout.from_config(config)
    assert layout.include_era5_globale
    globale = LettoreEra5Globale(store_globale(tmp_path / "globale.zarr", 24, non_scritti=(22,)))
    stats = unisci_statistiche(stats_neutre(layout), stats_globali())
    dataset = WeatherWindowDataset(
        config, layout, stats, [0, 1, 2], LettoreConGlobale(layout, globale), crop_size=None
    )
    ingressi = config.windows.input_slots
    campione = dataset[1]
    attesa = ingresso_era5_globale(globale.finestra(1, ingressi), stats, RIQUADRO)
    assert campione[KEY_ERA5_GLOBALE].shape == (n_canali_era5_globale(ingressi), 91, 180)
    np.testing.assert_array_equal(campione[KEY_ERA5_GLOBALE].numpy(), attesa)
    assert campione[KEY_FEATURES].shape[0] == layout.n_channels
    bersagli, riferimenti = split_baselines(campione)
    assert KEY_ERA5_GLOBALE not in bersagli and KEY_ERA5_GLOBALE not in riferimenti

    ricevuti: dict[str, torch.Tensor] = {}

    def rete(caratteristiche: torch.Tensor, **nominali: torch.Tensor) -> torch.Tensor:
        ricevuti.update(nominali)
        return caratteristiche

    chiama_rete(rete, campione, aggiungi_lotto=True)
    assert ricevuti["globale"].shape == (1, *campione[KEY_ERA5_GLOBALE].shape)
    with pytest.raises(DatasetError, match="ERA5 globale"):
        ingressi_rete(campione)
    # La finestra che inizia allo slot 2 tocca lo slot 22, non scritto: si ferma.
    with pytest.raises(Era5GlobaleError, match="non scritti"):
        dataset[2]
    # Spenta, nessun ingresso globale e nessuna lettura dello store.
    layout_spento = InputLayout.from_config(base)
    spento = WeatherWindowDataset(
        base, layout_spento, stats_neutre(layout_spento), [0], LettoreFinto(layout_spento)
    )
    assert KEY_ERA5_GLOBALE not in spento[0]


def test_la_config_di_prova_e_la_ricetta_di_d46_con_la_griglia_globale() -> None:
    prova = Config.load(PROVA, project_root=RADICE)
    d46 = Config.load(RADICE / "configs" / "h_6h_5g_grezzi.yaml", project_root=RADICE)
    # Impronta di D46 misurata prima della griglia globale: le chiavi nuove spente non la cambiano.
    assert impronta_configurazione(d46).startswith("0a80f2bcee7e")
    canonica = _configurazione_canonica(d46)
    assert not {"include_era5_globale", "era5_globale_store"} & set(canonica["features"])
    assert not {"globale_patch", "globale_compressione"} & set(canonica["model"])
    assert impronta_configurazione(prova) != impronta_configurazione(d46)
    assert prova.features.include_era5_globale
    assert prova.era5_globale_path == RADICE / "datasets" / "era5_globale_2p0.zarr"
    dati_prova, dati_d46 = prova.model_dump(), d46.model_dump()
    nuovi_del_modello = (
        "globale_patch",
        "globale_compressione",
        "globale_interrogazioni_per_pezzo",
        "innesto_raggruppamento_chiavi",
    )
    # Decisione dell'autore 19/12: in A27 niente INCA v2, senza dati nel suo periodo.
    assert prova.features.inca_store_v2 is None and prova.features.inca_raccordo is None
    for dati in (dati_prova, dati_d46):
        dati.pop("paths")
        for campo in (
            "include_era5_globale",
            "era5_globale_store",
            "inca_store_v2",
            "inca_raccordo",
        ):
            dati["features"].pop(campo)
        for campo in nuovi_del_modello:
            dati["model"].pop(campo)
    assert dati_prova == dati_d46
    assert prova.model.innesto_raggruppamento_chiavi == 1
    assert prova.model.globale_interrogazioni_per_pezzo == 1024
    assert d46.model.innesto_raggruppamento_chiavi is None
    assert d46.model.globale_interrogazioni_per_pezzo is None
    assert not {"innesto_raggruppamento_chiavi", "globale_interrogazioni_per_pezzo"} & set(
        canonica["model"]
    )
    altra = prova.model_dump()
    altra["model"]["globale_compressione"] = 4
    assert impronta_configurazione(Config.model_validate(altra)) != impronta_configurazione(prova)


SENZA_INCA = {
    "features": {"include_inca": False},
    "model": {"innesto_integrato": False, "innesto_raggruppamento_chiavi": None},
}
INCA_A_PARTE = {"innesto_integrato": False, "innesto_raggruppamento_chiavi": None}


@pytest.mark.parametrize(
    ("modifiche", "messaggio"),
    [
        ({**SENZA_INCA, "training": {"crop_size": 64}}, "include_era5_globale vuole il dominio"),
        (
            {
                "features": {"include_inca": False},
                "model": {**SENZA_INCA["model"], "dense_mixing": True},
            },
            "include_era5_globale non e' implementato con dense_mixing",
        ),
        (
            {
                "features": {"include_inca": False},
                "model": {
                    **SENZA_INCA["model"],
                    "architecture": "global",
                    "gated_attention": False,
                },
            },
            "include_era5_globale richiede model.architecture window_gist",
        ),
        ({"model": INCA_A_PARTE}, "con INCA richiede model.innesto_integrato"),
        (
            {"model": {"innesto_integrato": False}},
            "innesto_raggruppamento_chiavi richiede model.innesto_integrato",
        ),
        ({"model": {"globale_patch": 0}}, "globale_patch"),
        ({"model": {"innesto_raggruppamento_chiavi": 0}}, "innesto_raggruppamento_chiavi"),
        ({"model": {"globale_interrogazioni_per_pezzo": 0}}, "globale_interrogazioni_per_pezzo"),
        (
            {"features": {"include_era5_globale": False}},
            "globale_interrogazioni_per_pezzo richiede features.include_era5_globale",
        ),
    ],
)
def test_le_combinazioni_incoerenti_si_rifiutano(
    modifiche: dict[str, dict[str, object]], messaggio: str
) -> None:
    dati = Config.load(PROVA, project_root=RADICE).model_dump()
    for sezione, valori in modifiche.items():
        dati[sezione].update(valori)
    with pytest.raises(ValueError, match=messaggio):
        Config.model_validate(dati)


def test_la_griglia_globale_vuole_slot_ogni_6_ore() -> None:
    dati = Config.load(RADICE / "configs" / "default.yaml").model_dump()
    dati["model"]["architecture"] = "window_gist"
    Config.model_validate(dati)
    dati["features"]["include_era5_globale"] = True
    with pytest.raises(ValueError, match="slot ogni 6 ore"):
        Config.model_validate(dati)


def test_build_network_costruisce_la_griglia_globale(monkeypatch: pytest.MonkeyPatch) -> None:
    dati = Config.load(PROVA, project_root=RADICE).model_dump()
    dati["model"].update({"embed_channels": 32, "heads": 2, "global_blocks": 1})
    piccola = Config.model_validate(dati)
    # La geometria INCA vera viene dallo store, qui assente: un riquadro di 8 x 9 pixel.
    righe, colonne = np.meshgrid(
        np.linspace(114.0, 116.0, 8), np.linspace(208.0, 211.0, 9), indexing="ij"
    )
    monkeypatch.setattr(train, "geometria_innesto_config", lambda config: (righe, colonne, 0.7))
    layout = InputLayout.from_config(piccola)
    uscite = OutputLayout.from_targets(piccola.targets, piccola.windows.output_slots)
    rete = train.build_network(piccola, uscite, layout.n_channels, input_layout=layout)
    griglia = rete.griglia_globale
    assert griglia is not None and griglia.forma == (91, 180) and griglia.griglia_token == (23, 45)
    assert griglia.spec.in_channels == n_canali_era5_globale(21) == 16 * 21 + 3
    assert (griglia.spec.patch, griglia.spec.compressione) == (4, 1)
    # Il token (2, 17) copre 74-68 N e 44-38 W: celle regionali 16 e -4 di media, cioe' i token
    # grossi (16 - 1,5) / 4 e (-4 - 1,5) / 4, appena a ovest del bordo a 40 W.
    torch.testing.assert_close(griglia.posizioni_token[2 * 45 + 17], torch.tensor([3.625, -1.375]))
    righe_globali, _ = geometria_era5_globale(north=75.0, west=-40.0, grid=0.25)
    assert righe_globali[7, 0] == pytest.approx(-4.0) and righe_globali[8, 0] == pytest.approx(4.0)


def test_l_addestramento_non_parte_con_lo_store_globale_incompleto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config.load(PROVA, project_root=tmp_path)
    layout = InputLayout.from_config(config)
    globale = LettoreEra5Globale(store_globale(tmp_path / "globale.zarr", 40, non_scritti=(31,)))
    monkeypatch.setattr(
        train, "sample_starts", lambda config, fold, split: [0, 2] if split == "train" else [11]
    )
    monkeypatch.setattr(train, "compute_fold_stats", lambda *args, **kwargs: stats_neutre(layout))
    monkeypatch.setattr(
        train,
        "build_reader",
        lambda config, layout, cache_size=None: LettoreConGlobale(layout, globale),
    )
    with pytest.raises(train.TrainingError, match="1 finestre su 3"):
        train.train_fold(config, 0, device="cpu", verbose=False)
    assert not config.fold_dir(0).exists()
    with pytest.raises(train.TrainingError, match="estensione"):
        train.train_fold(config, 0, device="cpu", verbose=False, extend_from=tmp_path / "altra")


# --------------------------------------------------------------------------- #
# Validazione con ingressi IFS: anche la griglia globale riceve analisi IFS (decisione dell'autore)
# --------------------------------------------------------------------------- #

SCARTO_IFS = 1000.0


def store_ifs_regionale(percorso: Path, lettore: LettoreConGlobale, n_slot: int) -> Path:
    """Analisi IFS regionali di t2m sul reticolo e sugli istanti del lettore finto."""
    istanti = np.array([lettore.valid_time(slot) for slot in range(n_slot)], "datetime64[ns]")
    xr.Dataset(
        {"t2m": (("slot", "latitude", "longitude"), np.full((n_slot, 12, 14), 280.0, np.float32))},
        coords={
            "slot": np.arange(n_slot),
            "valid_time": ("slot", istanti),
            "latitude": lettore.latitudes,
            "longitude": lettore.longitudes,
        },
    ).to_zarr(percorso, consolidated=True, zarr_format=2)
    return percorso


def test_con_ingressi_ifs_la_griglia_globale_riceve_le_analisi_ifs(tmp_path: Path) -> None:
    base = Config.load(RADICE / "configs" / "default.yaml")
    # Non si rivalida: default.yaml ha l'architettura globale e slot alle 06, 12 e 18.
    config = base.model_copy(
        update={"features": base.features.model_copy(update={"include_era5_globale": True})}
    )
    layout = InputLayout.from_config(config)
    ingressi = config.windows.input_slots
    era5 = LettoreConGlobale(layout, LettoreEra5Globale(store_globale(tmp_path / "e.zarr", 24)))
    ifs_globale = LettoreEra5Globale(
        store_globale(tmp_path / "i.zarr", 24, non_scritti=(0, 23), scarto=SCARTO_IFS),
        tempi_regionali=era5.lettore_globale.tempi,
    )
    regionale = store_ifs_regionale(tmp_path / "ifs.zarr", era5, 60)
    con_ifs = LettoreIngressiIfs(era5, regionale, ["t2m"], ingressi=ingressi, globale=ifs_globale)
    np.testing.assert_array_equal(
        con_ifs.campi_globali(1, ingressi)["u250"][0], valore_atteso("u250", 1, SCARTO_IFS)
    )
    np.testing.assert_array_equal(con_ifs.riquadro_globale, RIQUADRO)
    with pytest.raises(Era5GlobaleError, match="non scritti"):
        con_ifs.campi_globali(0, ingressi)
    # Senza lo store IFS globale i campi globali non si leggono: l'ERA5 non si mescola all'IFS.
    senza = LettoreIngressiIfs(era5, regionale, ["t2m"], ingressi=ingressi)
    with pytest.raises(IngressiIfsError, match="store delle analisi IFS globali"):
        senza.campi_globali(1, ingressi)
    copia = pickle.loads(pickle.dumps(con_ifs))
    np.testing.assert_array_equal(
        copia.campi_globali(2, 1)["v10"][0], valore_atteso("v10", 2, SCARTO_IFS)
    )

    stats = unisci_statistiche(stats_neutre(layout), stats_globali())
    validazione = WeatherWindowDataset(
        config, layout, stats, [1], con_ifs, deterministic_crops=True, ingressi_ifs=True
    )
    addestramento = WeatherWindowDataset(config, layout, stats, [1], era5)
    attesa_ifs = ingresso_era5_globale(ifs_globale.finestra(1, ingressi), stats, RIQUADRO)
    np.testing.assert_array_equal(validazione[0][KEY_ERA5_GLOBALE].numpy(), attesa_ifs)
    attesa_era5 = ingresso_era5_globale(era5.campi_globali(1, ingressi), stats, RIQUADRO)
    np.testing.assert_array_equal(addestramento[0][KEY_ERA5_GLOBALE].numpy(), attesa_era5)


class _Fermati(Exception):
    """Ferma `train_fold` dopo la costruzione dei due dataset."""


class ReteConGlobale(torch.nn.Module):
    """Uscita nulla della forma giusta; conserva l'ingresso globale che riceve."""

    def __init__(self, uscita: OutputLayout, forma: tuple[int, int]) -> None:
        super().__init__()
        self._forma = (1, uscita.total_channels, *forma)
        self.globale: np.ndarray | None = None

    def forward(self, ingresso: torch.Tensor, *, globale: torch.Tensor) -> torch.Tensor:
        self.globale = globale[0].numpy().copy()
        return torch.zeros(self._forma)


def test_valutazione_ed_esercizio_danno_alla_griglia_globale_le_analisi_ifs(
    tmp_path: Path,
) -> None:
    base = Config.load(RADICE / "configs" / "default.yaml", project_root=tmp_path)
    config = base.model_copy(
        update={"features": base.features.model_copy(update={"include_era5_globale": True})}
    )
    layout = InputLayout.from_config(config)
    ingressi = config.windows.input_slots
    era5 = LettoreConGlobale(layout, LettoreEra5Globale(store_globale(tmp_path / "e.zarr", 40)))
    config.ifs_globale_path.parent.mkdir(parents=True)
    ifs_globale = LettoreEra5Globale(
        store_globale(config.ifs_globale_path, 40, non_scritti=(12,), scarto=SCARTO_IFS)
    )
    store_ifs_regionale(config.ifs_store_path, era5, 60)

    # Valutazione: lo store IFS globale della config; fuori le finestre con lo slot 12.
    lettore, mensile = ingressi_ifs_del_modello(config, era5, ["t2m"], correzione=None)
    assert mensile is None
    inizi = list(range(40 - ingressi + 1))
    assert lettore.inizi_coperti(inizi) == [inizio for inizio in inizi if inizio > 12]
    stats = unisci_statistiche(stats_neutre(layout), stats_globali())
    atteso = ingresso_era5_globale(ifs_globale.finestra(13, ingressi), stats, RIQUADRO)
    validazione = WeatherWindowDataset(
        config, layout, stats, [13], lettore, deterministic_crops=True, ingressi_ifs=True
    )
    np.testing.assert_array_equal(validazione[0][KEY_ERA5_GLOBALE].numpy(), atteso)
    # Il controllo con ERA5 resta sull'ERA5 globale.
    controllo = WeatherWindowDataset(config, layout, stats, [13], era5, deterministic_crops=True)
    np.testing.assert_array_equal(
        controllo[0][KEY_ERA5_GLOBALE].numpy(),
        ingresso_era5_globale(era5.campi_globali(13, ingressi), stats, RIQUADRO),
    )

    # Esercizio: la finestra in memoria e lo store IFS globale sull'asse degli slot.
    istanti = [era5.valid_time(13 + passo) for passo in range(ingressi)]
    finestra = LettoreFinestra(
        dict(era5.read_window(13, ingressi)), istanti, era5.static, era5.latitudes, era5.longitudes
    )
    uscita = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    rete = ReteConGlobale(uscita, era5.shape)
    operativo = operativa.LettoreConGlobale(finestra, ifs_globale, 13)
    predict_window(config, rete, layout, uscita, stats, operativo, 0, ingressi_ifs=True)
    np.testing.assert_array_equal(rete.globale, atteso)
    with pytest.raises(Era5GlobaleError, match="non scritti"):
        operativa.LettoreConGlobale(finestra, ifs_globale, 0).campi_globali(0, ingressi)


def test_i_modelli_senza_griglia_globale_non_aprono_lo_store_ifs_globale(
    tmp_path: Path,
) -> None:
    config = Config.load(RADICE / "configs" / "default.yaml", project_root=tmp_path)
    layout = InputLayout.from_config(config)
    era5 = LettoreConGlobale(layout, LettoreEra5Globale(store_globale(tmp_path / "e.zarr", 40)))
    config.ifs_store_path.parent.mkdir(parents=True)
    store_ifs_regionale(config.ifs_store_path, era5, 60)
    assert not config.ifs_globale_path.exists()
    lettore, _ = ingressi_ifs_del_modello(config, era5, ["t2m"], correzione=None)
    inizi = list(range(20))
    assert lettore.inizi_coperti(inizi) == inizi
    with pytest.raises(IngressiIfsError, match="store delle analisi IFS globali"):
        lettore.campi_globali(0, 1)


def test_la_validazione_con_ingressi_ifs_legge_lo_store_ifs_globale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config.load(PROVA, project_root=tmp_path)
    assert config.training.validazione_ingressi_ifs
    layout = InputLayout.from_config(config)
    era5 = LettoreEra5Globale(store_globale(tmp_path / "globale.zarr", 40))
    monkeypatch.setattr(
        train, "sample_starts", lambda config, fold, split: [0, 2] if split == "train" else [11]
    )
    monkeypatch.setattr(train, "compute_fold_stats", lambda *args, **kwargs: stats_neutre(layout))
    monkeypatch.setattr(
        train,
        "build_reader",
        lambda config, layout, cache_size=None: LettoreConGlobale(layout, era5),
    )

    class Differenze:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.variabili, self.lunghezza, self.sequenze_per_ora = ("t2m",), 21, {}

    registrati: list[Any] = []

    class IngressiIfs:
        """Al posto di `LettoreIngressiIfs`: registra il lettore globale ricevuto."""

        def __init__(self, base: Any, *args: object, globale: Any = None, **kwargs: object):
            self.base, self.globale = base, globale
            registrati.append(self)

        def inizi_coperti(self, inizi: list[int]) -> list[int]:
            return list(inizi)

        def __getattr__(self, nome: str) -> Any:
            if nome.startswith("__") or nome in ("base", "globale"):
                raise AttributeError(nome)
            return getattr(self.base, nome)

    caricati: list[Any] = []

    def carica(dataset: Any, *args: object, **kwargs: object) -> None:
        caricati.append(dataset)
        if len(caricati) == 2:
            raise _Fermati

    monkeypatch.setattr(train, "LettoreDifferenzeIfs", Differenze)
    monkeypatch.setattr(train, "CorrezioneMensileIfs", lambda *args, **kwargs: object())
    monkeypatch.setattr(train, "LettoreIngressiIfs", IngressiIfs)
    monkeypatch.setattr(train, "make_loader", carica)

    with pytest.raises(Era5GlobaleError, match="assente"):
        train.train_fold(config, 0, device="cpu", verbose=False)
    percorso = config.ifs_globale_path
    assert percorso == tmp_path / "datasets" / "ifs_globale_2p0.zarr"
    percorso.parent.mkdir()
    # Le finestre di validazione leggono gli slot 11-31: il 20 manca.
    store_globale(percorso, 40, non_scritti=(20,), scarto=SCARTO_IFS)
    with pytest.raises(train.TrainingError, match="senza analisi IFS globali"):
        train.train_fold(config, 0, device="cpu", verbose=False)
    assert not registrati
    shutil.rmtree(percorso)
    store_globale(percorso, 40, non_scritti=(0, 1, 2, 3), scarto=SCARTO_IFS)
    with pytest.raises(_Fermati):
        train.train_fold(config, 0, device="cpu", verbose=False)
    (lettore_val,) = registrati
    assert isinstance(lettore_val.globale, LettoreEra5Globale)
    np.testing.assert_array_equal(
        lettore_val.globale.finestra(11, 1)["u250"][0], valore_atteso("u250", 11, SCARTO_IFS)
    )
    addestramento, validazione = caricati
    assert validazione.reader is lettore_val and addestramento.reader is not lettore_val
    assert not config.fold_dir(0).exists()


def test_le_chiavi_del_ramo_globale_della_prova_a_piena_taglia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """442 blocchi grossi, 25 token grossi attorno al riquadro INCA, 2193 token INCA (o 143 blocchi
    INCA raggruppati 4 x 4) e 1035 token globali: 3695 chiavi (1645 con INCA raggruppata)."""
    dati = Config.load(PROVA, project_root=RADICE).model_dump()
    dati["model"].update({"embed_channels": 32, "heads": 2, "global_blocks": 1})
    # Riquadro INCA vero (172 x 203 pixel da 1 km) attorno a PDI, sulla griglia regionale.
    righe, colonne = np.meshgrid(
        np.linspace(111.24, 117.4, 172), np.linspace(201.44, 211.92, 203), indexing="ij"
    )
    monkeypatch.setattr(train, "geometria_innesto_config", lambda config: (righe, colonne, 0.69))
    for raggruppamento, fini, totale in ((1, 2193, 3695), (None, 143, 1645)):
        dati["model"]["innesto_raggruppamento_chiavi"] = raggruppamento
        config = Config.model_validate(dati)
        layout = InputLayout.from_config(config)
        uscite = OutputLayout.from_targets(config.targets, config.windows.output_slots)
        rete = train.build_network(config, uscite, layout.n_channels, input_layout=layout)
        assert rete.innesto.griglia_token == (43, 51)
        assert len(rete.innesto.posizioni_chiavi_aggiunte) == 25 + fini
        assert len(rete.griglia_globale.posizioni_chiavi) == 1035
        geometria = _geometria(
            66, 101, 16, 4, torch.device("cpu"), torch.float32, rete.innesto, rete.griglia_globale
        )
        assert geometria[2].shape == (totale, 8)
