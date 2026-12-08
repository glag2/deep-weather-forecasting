"""Corse IFS all'ingresso a 1 km di WindowGist con INCA (D41 v1): canali, interpolazione, rete,
congelamento, media esponenziale, passo della sorgente, pausa di P, epoche e plateau come train.py
(anche dallo stato salvato col passo costante), avanzamento, voci della cronologia, misure a 1 km
della validazione e best contro lo stato alla ripresa. Offline, su CPU, con dati sintetici."""

import json
from dataclasses import fields
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import dwf.persistence as persistence
import scripts.rifinisci_corse_ifs as rifinisci_corse_ifs
from dwf.checkpoint import (
    contenuti_dello_stato,
    load_training_state,
    restore_training_state,
    save_training_state,
)
from dwf.config import Config
from dwf.data.corse_ifs import (
    CANALI_CORSE_IFS,
    SCADENZE_ORE,
    CorseIfsError,
    DatasetCorseIfs,
    LettoreCorseIfs,
    cumulata_monotona,
    interpola_bilineare,
    nome_corsa,
    nomi_canali,
    pesi_bilineari,
    pioggia_6h_mm,
)
from dwf.data.dataset import ChiaveCampione, WeatherWindowDataset
from dwf.data.features import NormStats
from dwf.data.inca import KEY_INCA, chiave_inca
from dwf.models.heads import OutputLayout
from dwf.models.losses import PerditaInnesto, soft_clamp
from dwf.models.window_gist.corse_ifs import (
    CHIAVE_CORSE_IFS,
    ReteCorseIfsError,
    allarga_ingresso_inca,
    congela_tranne_inca,
    media_della_parte_inca,
    salva_rete_corse_ifs,
)
from dwf.models.window_gist.innesto import InnestoSpec, blocco_innesto
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec
from dwf.optim import gruppi_di_decadimento
from dwf.persistence import (
    GENERAZIONE_NAME,
    METADATA_NAME,
    NUOVA_GENERAZIONE,
    load_model,
    salva_generazione,
    save_model,
)
from dwf.train import (
    EpochRecord,
    FattorePlateau,
    TrainingError,
    _errore_t2m_fine,
    _scrivi_avanzamento,
    riduci_su_plateau,
    stato_del_migliore,
)
from scripts.rifinisci_corse_ifs import (
    CONFIG,
    MONITOR,
    RADICE,
    MisureFini,
    controlla_latest,
    converti_al_plateau,
    descrizione_del_passo,
    durata_attesa,
    limiti_della_config,
    livello_all_epoca,
    pianificatore_del_passo,
    piano_della_ripresa,
    riga_di_epoca,
    riprendi_il_plateau,
    segna_avanzamento,
    sovrapposta_alla_pausa,
    voce_di_epoca,
)

# Griglia dell'archivio delle corse: latitudini da nord a sud, longitudini da ovest a est.
LAT_IFS = np.round(np.arange(48.0, 45.2, -0.25), 2).astype(np.float32)
LON_IFS = np.round(np.arange(10.5, 14.6, 0.25), 2).astype(np.float32)
CANALI_INCA = 212


def _stats() -> NormStats:
    nomi = ("t2m", "u10", "v10", "tp")
    return NormStats(
        mean={nome: 0.0 for nome in nomi} | {"t2m": 5.0},
        std={nome: 1.0 for nome in nomi} | {"t2m": 10.0},
        transform={nome: "identity" for nome in nomi} | {"tp": "log1p"},
        scale={nome: 1.0 for nome in nomi} | {"tp": 1000.0},
        computed_on_split="train",
    )


def _pixel() -> tuple[np.ndarray, np.ndarray]:
    """Pixel come nello store INCA: righe da sud a nord, colonne da ovest a est."""
    return np.meshgrid(np.linspace(45.9, 47.4, 7), np.linspace(11.2, 13.9, 9), indexing="ij")


def _scrivi_corsa(cartella, giorno: date) -> None:
    forma = (len(SCADENZE_ORE), LAT_IFS.size, LON_IFS.size)
    np.savez_compressed(
        cartella / nome_corsa(giorno),
        latitudini=LAT_IFS,
        longitudini=LON_IFS,
        t2m=np.full(forma, 15.0, np.float32),
        tcc=np.full(forma, np.nan, np.float32),
        u10=np.full(forma, 3.0, np.float32),
        v10=np.full(forma, -1.0, np.float32),
        # 2 mm ogni 6 ore, cumulati dall'inizio della corsa come nell'archivio.
        tp=np.cumsum(np.full(forma, 0.002, np.float32), axis=0),
        sf=np.full(forma, np.nan, np.float32),
    )


def test_pioggia_a_6_ore_dalla_cumulata():
    cumulata = np.array([0.001, 0.003, 0.003, 0.0029, 0.005], np.float32).reshape(5, 1, 1)
    pioggia = pioggia_6h_mm(cumulata)[:, 0, 0]
    # La cumulata che scende di 0,1 mm non aggiunge pioggia: il totale resta quello della corsa.
    np.testing.assert_allclose(pioggia, [1.0, 1.9, 0.0, 0.0, 2.1], atol=1e-4)
    assert pioggia.sum() == pytest.approx(5.0, abs=1e-4)


def test_cumulata_monotona_toglie_le_oscillazioni_e_tiene_i_mancanti():
    # Passo di quantizzazione dell'open data dal 21/10/2026: 0,122 mm.
    passo = 0.000122
    cumulata = np.array([0.0, passo, 0.0, passo, 2 * passo, np.nan, 2 * passo])
    monotona = cumulata_monotona(cumulata)
    presenti = [0, 1, 2, 3, 4, 6]
    np.testing.assert_allclose(monotona[presenti], [0.0, 0.0, 0.0, passo, 2 * passo, 2 * passo])
    assert np.isnan(monotona[5])
    assert np.all(np.diff(monotona[presenti]) >= 0)


def test_bilineare_conserva_orientamento_e_valori_noti():
    lat, lon = _pixel()
    lineare = 2.0 * LAT_IFS[:, None].astype(np.float64) - 0.5 * LON_IFS[None, :]
    campi = interpola_bilineare(
        np.stack([lineare, lineare + 1.0]), pesi_bilineari(LAT_IFS, LON_IFS, lat, lon)
    )
    assert campi.shape == (2, *lat.shape) and campi.dtype == np.float32
    # Un campo lineare torna esatto pixel per pixel, nell'ordine dei pixel: la riga 0 resta a sud.
    np.testing.assert_allclose(campi[0], 2.0 * lat - 0.5 * lon, atol=1e-4)
    np.testing.assert_allclose(campi[1], 2.0 * lat - 0.5 * lon + 1.0, atol=1e-4)
    assert campi[0, -1, 0] > campi[0, 0, 0]
    nodi = np.random.default_rng(0).normal(size=(LAT_IFS.size, LON_IFS.size))
    pesi_nodi = pesi_bilineari(
        LAT_IFS, LON_IFS, np.array([[46.5, 47.75]]), np.array([[12.5, 10.5]])
    )
    np.testing.assert_allclose(
        interpola_bilineare(nodi, pesi_nodi)[0], [nodi[6, 8], nodi[1, 0]], rtol=1e-6
    )
    with pytest.raises(CorseIfsError):
        pesi_bilineari(LAT_IFS, LON_IFS, np.array([[48.5]]), np.array([[12.0]]))


def test_corsa_assente_o_fuori_ora_da_zeri_e_disponibilita_zero(tmp_path):
    _scrivi_corsa(tmp_path, date(2026, 2, 7))
    lat, lon = _pixel()
    corse = LettoreCorseIfs(tmp_path, lat, lon, _stats())
    presente = corse.canali(datetime(2026, 2, 7, 0))
    assert presente.shape == (CANALI_CORSE_IFS, *lat.shape) == (81, 7, 9)
    assert len(nomi_canali()) == CANALI_CORSE_IFS
    scadenze = len(SCADENZE_ORE)
    # t2m come il canale INCA t2m: (15 - 5) / 10; vento in m/s; pioggia come tp, da mm a m.
    np.testing.assert_allclose(presente[:scadenze], 1.0, rtol=1e-6)
    np.testing.assert_allclose(presente[scadenze : 2 * scadenze], 3.0, rtol=1e-6)
    np.testing.assert_allclose(presente[2 * scadenze : 3 * scadenze], -1.0, rtol=1e-6)
    np.testing.assert_allclose(presente[3 * scadenze : 4 * scadenze], np.log1p(2.0), rtol=1e-5)
    assert (presente[-1] == 1.0).all()
    for riferimento in (datetime(2026, 2, 7, 6), datetime(2026, 2, 8, 0)):
        assente = corse.canali(riferimento)
        assert assente.shape == presente.shape and not assente.any()


class _Bersaglio:
    def __init__(self, name: str, head: str) -> None:
        self.name, self.head = name, head


def _rete(seme: int = 0) -> WindowGistNet:
    layout = OutputLayout.from_targets([_Bersaglio("t2m", "gaussian")], output_slots=2)
    spec = WindowGistSpec(in_channels=3, token_channels=16, patch=4, blocks=2, heads=2, window=4)
    righe, colonne = np.meshgrid(
        np.linspace(9.0, 11.0, 10), np.linspace(12.0, 15.0, 13), indexing="ij"
    )
    innesto = InnestoSpec(in_channels=5, out_channels=2 * 2, channels=8, patch=2, heads=2, window=4)
    torch.manual_seed(seme)
    rete = WindowGistNet(spec, layout, innesto=innesto, geometria_innesto=(righe, colonne, 0.7))
    # Testa e scambi verso il grosso nascono a zero: perturbati, le uscite dipendono da INCA.
    with torch.no_grad():
        for parametro in rete.innesto.parameters():
            if parametro.ndim > 1:
                parametro.add_(0.1 * torch.randn_like(parametro))
    return rete


def test_allargamento_a_pesi_nulli_lascia_uguali_le_uscite():
    rete = _rete()
    caratteristiche, inca = torch.randn(1, 3, 24, 32), torch.randn(1, 5, 10, 13)
    vecchi = rete.innesto.embed.weight.detach().clone()
    with torch.no_grad():
        prima = rete(caratteristiche, inca=inca)
        assert not torch.allclose(rete(caratteristiche, inca=2.0 * inca).fine, prima.fine)
    allarga_ingresso_inca(rete, 3)
    embed = rete.innesto.embed
    assert rete.innesto.spec.in_channels == embed.in_channels == 8
    assert torch.equal(embed.weight[:, :5], vecchi) and not embed.weight[:, 5:].any()
    allargato = torch.cat([inca, 100.0 * torch.randn(1, 3, 10, 13)], dim=1)
    with torch.no_grad():
        dopo = rete(caratteristiche, inca=allargato)
    torch.testing.assert_close(dopo.grossa, prima.grossa)
    torch.testing.assert_close(dopo.fine, prima.fine)
    with pytest.raises(ValueError, match="INCA"):
        rete(caratteristiche, inca=inca)
    # I canali aggiunti ricevono gradiente: possono imparare.
    uscita = rete(caratteristiche, inca=allargato)
    (uscita.grossa.square().sum() + uscita.fine.square().sum()).backward()
    assert embed.weight.grad[:, 5:].abs().sum() > 0


def test_congelamento_lascia_allenabile_solo_la_parte_inca():
    rete = _rete()
    allarga_ingresso_inca(rete, 3)
    allenabili = congela_tranne_inca(rete)
    della_parte = {nome for nome, _ in rete.named_parameters() if nome.startswith("innesto.")}
    assert della_parte and set(allenabili) == della_parte
    assert {nome for nome, p in rete.named_parameters() if p.requires_grad} == della_parte
    gruppi = gruppi_di_decadimento([p for p in rete.parameters() if p.requires_grad], 1e-5)
    assert sum(p.numel() for gruppo in gruppi for p in gruppo["params"]) == sum(
        p.numel() for nome, p in rete.named_parameters() if nome in della_parte
    )
    uscita = rete(torch.randn(1, 3, 24, 32), inca=torch.randn(1, 8, 10, 13))
    (uscita.grossa.square().sum() + uscita.fine.square().sum()).backward()
    assert all(p.grad is None for nome, p in rete.named_parameters() if nome not in della_parte)
    assert rete.innesto.embed.weight.grad is not None


def test_media_esponenziale_solo_della_parte_inca_e_ripresa_esatta(tmp_path):
    rete = _rete()
    allarga_ingresso_inca(rete, 3)
    allenabili = congela_tranne_inca(rete)
    media = media_della_parte_inca(rete, 0.999)
    partenza = {nome: valore.clone() for nome, valore in rete.state_dict().items()}
    assert set(media.ombra) == set(allenabili)
    assert all(torch.equal(media.ombra[nome], partenza[nome]) for nome in allenabili)
    ottimizzatore = torch.optim.AdamW([p for p in rete.parameters() if p.requires_grad], lr=0.01)
    uscita = rete(torch.randn(1, 3, 24, 32), inca=torch.randn(1, 8, 10, 13))
    (uscita.grossa.square().sum() + uscita.fine.square().sum()).backward()
    ottimizzatore.step()
    media.update(rete)
    grezzi = {nome: valore.clone() for nome, valore in rete.state_dict().items()}
    assert any(not torch.equal(grezzi[nome], partenza[nome]) for nome in allenabili)
    # Primo passo della rampa di MediaEsponenziale: coefficiente (1 + 1) / (10 + 1), non 0.999.
    coefficiente = 2 / 11
    for nome in allenabili:
        atteso = coefficiente * partenza[nome] + (1 - coefficiente) * grezzi[nome]
        torch.testing.assert_close(media.ombra[nome], atteso)
    with media.applicata(rete):
        medi = {nome: valore.clone() for nome, valore in rete.state_dict().items()}
    for nome, valore in partenza.items():
        if nome in media.ombra:
            assert torch.equal(medi[nome], media.ombra[nome]), nome
        else:
            # Il resto della rete non si media: esatto nei pesi medi come nei grezzi.
            assert torch.equal(medi[nome], valore) and torch.equal(grezzi[nome], valore), nome
    assert all(torch.equal(valore, grezzi[nome]) for nome, valore in rete.state_dict().items())
    # Lo stato di latest porta la media e i suoi passi: la ripresa continua la stessa rampa.
    save_training_state(
        tmp_path,
        epoch=1,
        best_epoch=1,
        best_val_loss=0.0,
        history=[],
        completed=False,
        optimizer=ottimizzatore,
        scheduler=None,
        media=media,
    )
    ripresa = _rete(seme=1)
    allarga_ingresso_inca(ripresa, 3)
    congela_tranne_inca(ripresa)
    ripresa.load_state_dict(grezzi)
    media_ripresa = media_della_parte_inca(ripresa, 0.999)
    restore_training_state(
        load_training_state(tmp_path),
        optimizer=torch.optim.AdamW([p for p in ripresa.parameters() if p.requires_grad], lr=0.01),
        scheduler=None,
        media=media_ripresa,
    )
    assert media_ripresa.passi == media.passi == 1
    media.update(rete)
    media_ripresa.update(ripresa)
    for nome in allenabili:
        assert torch.equal(media_ripresa.ombra[nome], media.ombra[nome]), nome


def test_salvataggio_della_rete_intera_si_ricarica_in_modo_stretto(tmp_path):
    rete = _rete()
    allarga_ingresso_inca(rete, CANALI_CORSE_IFS)
    with pytest.raises(ReteCorseIfsError):
        salva_rete_corse_ifs(tmp_path / "senza", rete, {})
    salva_rete_corse_ifs(tmp_path / "best", rete, {CHIAVE_CORSE_IFS: {"canali": nomi_canali()}})
    pesi, metadati = load_model(tmp_path / "best")
    assert metadati[CHIAVE_CORSE_IFS]["canali"] == nomi_canali()
    nuova = _rete(seme=1)
    allarga_ingresso_inca(nuova, CANALI_CORSE_IFS)
    nuova.load_state_dict({nome: torch.from_numpy(valori) for nome, valori in pesi.items()})
    for nome, valori in rete.state_dict().items():
        assert torch.equal(nuova.state_dict()[nome], valori), nome


class _Lettore:
    def __init__(self, riferimento: datetime) -> None:
        self.riferimento = riferimento

    def valid_time(self, slot: int) -> datetime:
        return self.riferimento


def _dataset(corse: LettoreCorseIfs, *, deterministico: bool) -> DatasetCorseIfs:
    # Solo gli attributi letti da `_campione_inca`: lettura e normalizzazione sono altrove.
    dataset = DatasetCorseIfs.__new__(DatasetCorseIfs)
    dataset.reader = _Lettore(datetime(2026, 2, 7, 0))
    dataset.input_slots = 21
    dataset.deterministic_crops = deterministico
    dataset._seed = 5
    dataset.crops_per_window = 1
    dataset.corse = corse
    dataset.quota_spenta = 0.1
    dataset._generatori_corse = {}
    return dataset


def test_dataset_accoda_i_canali_e_li_spegne_nel_dieci_per_cento(tmp_path, monkeypatch):
    _scrivi_corsa(tmp_path, date(2026, 2, 7))
    lat, lon = _pixel()
    corse = LettoreCorseIfs(tmp_path, lat, lon, _stats())
    monkeypatch.setattr(
        WeatherWindowDataset,
        "_campione_inca",
        lambda self, inizio: {KEY_INCA: torch.ones(CANALI_INCA, *lat.shape)},
    )

    def spenti(dataset: DatasetCorseIfs, quanti: int) -> list[bool]:
        esiti = []
        for inizio in range(quanti):
            ingresso = dataset._campione_inca(inizio)[KEY_INCA]
            assert ingresso.shape == (CANALI_INCA + CANALI_CORSE_IFS, *lat.shape)
            assert bool((ingresso[:CANALI_INCA] == 1.0).all())
            esiti.append(not bool(ingresso[CANALI_INCA:].any()))
        return esiti

    addestramento = spenti(_dataset(corse, deterministico=False), 1000)
    assert 0.07 < np.mean(addestramento) < 0.13
    # Stesso seme, stesse estrazioni; in validazione mai spenti.
    assert spenti(_dataset(corse, deterministico=False), 200) == addestramento[:200]
    assert not any(spenti(_dataset(corse, deterministico=True), 200))


def test_lo_spegnimento_delle_corse_segue_la_chiave_del_campione(tmp_path, monkeypatch):
    """Con la chiave del campionatore lo spegnimento non dipende dalla copia del dataset
    (operaio) che prepara il campione ne' da una ripresa, e cambia fra le epoche."""
    _scrivi_corsa(tmp_path, date(2026, 2, 7))
    lat, lon = _pixel()
    corse = LettoreCorseIfs(tmp_path, lat, lon, _stats())
    monkeypatch.setattr(
        WeatherWindowDataset,
        "_campione_inca",
        lambda self, inizio: {KEY_INCA: torch.ones(CANALI_INCA, *lat.shape)},
    )

    def spenti(dataset: DatasetCorseIfs, chiavi: list[ChiaveCampione]) -> list[bool]:
        esiti = []
        for chiave in chiavi:
            # Come `WeatherWindowDataset.__getitem__` con la chiave del campionatore.
            dataset._chiave = chiave
            ingresso = dataset._campione_inca(chiave.indice)[KEY_INCA]
            dataset._chiave = None
            esiti.append(not bool(ingresso[CANALI_INCA:].any()))
        return esiti

    chiavi = [ChiaveCampione(indice, epoca) for epoca in range(3) for indice in range(300)]
    continua = spenti(_dataset(corse, deterministico=False), chiavi)
    assert 0.07 < np.mean(continua) < 0.13
    operai = [_dataset(corse, deterministico=False) for _ in range(2)]
    assert [spenti(operai[n % 2], [chiave])[0] for n, chiave in enumerate(chiavi)] == continua
    assert spenti(_dataset(corse, deterministico=False), chiavi[600:]) == continua[600:]
    assert continua[:300] != continua[300:600]
    assert not any(spenti(_dataset(corse, deterministico=True), chiavi[:300]))


def test_livello_del_plateau_rigiocato_dalla_cronologia():
    parametri = {"riscaldamento": 10, "pazienza": 2, "riduzione": 0.5, "minimo": 0.05}
    perdite = [3.0, 2.0, 2.1, 2.2, 2.3, 2.4, 1.0]
    storia = [{"epoch": epoca, "val_loss": valore} for epoca, valore in enumerate(perdite)]
    livelli = [livello_all_epoca(storia, parametri, epoca) for epoca in range(len(perdite))]
    assert livelli == [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25]
    with pytest.raises(TrainingError):
        livello_all_epoca(storia, parametri, len(perdite))


def test_pausa_di_p_prima_di_un_epoca():
    novanta = timedelta(minutes=90)
    assert sovrapposta_alla_pausa(datetime(2026, 12, 4, 7, 31, tzinfo=UTC), novanta)
    assert not sovrapposta_alla_pausa(datetime(2026, 12, 4, 7, 29, tzinfo=UTC), novanta)
    assert sovrapposta_alla_pausa(datetime(2026, 12, 4, 10, 0, tzinfo=UTC), timedelta(minutes=1))
    assert not sovrapposta_alla_pausa(datetime(2026, 12, 4, 10, 30, tzinfo=UTC), novanta)
    assert sovrapposta_alla_pausa(datetime(2026, 12, 3, 23, 0, tzinfo=UTC), timedelta(hours=11))
    assert durata_attesa([{"epoch": 0, "seconds": 100.0}]) == novanta
    storia = [{"epoch": epoca, "seconds": 10.0 * epoca} for epoca in range(8)]
    # La piu' lunga delle ultime 5 epoche misurate (la 0 e' solo validazione) e mezz'ora.
    assert durata_attesa(storia) == timedelta(seconds=70.0 + 1800.0)
    assert durata_attesa(storia[:3]) == timedelta(seconds=20.0 + 1800.0)
    # Epoche 1-23 della corsa (training_state.json del 05/12, s). L'epoca 4, partita alle 07:20,
    # era stimata con la media delle ultime 3 fino alle 08:46 e finiva alle 09:35, dentro P.
    reali = [6352, 4398, 4831, 8084, 5663, 6629, 3931, 3777, 3914, 4220, 3626, 3981]
    reali += [3628, 3163, 3064, 3024, 3294, 3332, 2995, 4406, 4927, 2665, 4758]
    durate = enumerate([300.0, *reali])
    storia = [{"epoch": epoca, "seconds": float(secondi)} for epoca, secondi in durate]
    avvio = datetime(2026, 12, 4, 7, 20, tzinfo=UTC)
    assert not sovrapposta_alla_pausa(avvio, timedelta(seconds=sum(reali[:3]) / 3))
    assert sovrapposta_alla_pausa(avvio, timedelta(seconds=reali[3]))
    assert sovrapposta_alla_pausa(avvio, durata_attesa(storia[:4]))
    # Dalla seconda epoca nessuna e' durata piu' della stima fatta prima di lei.
    assert all(
        durata_attesa(storia[:epoca]) >= timedelta(seconds=storia[epoca]["seconds"])
        for epoca in range(2, len(storia))
    )


def _config() -> Config:
    return Config.load(CONFIG, project_root=RADICE)


def _ottimizzatore(passo: float = 3e-4) -> torch.optim.AdamW:
    """Due gruppi come `gruppi_di_decadimento`, di un parametro ciascuno."""
    parametri = [torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    return torch.optim.AdamW(
        [{"params": parametri[:1]}, {"params": parametri[1:], "weight_decay": 0.0}],
        lr=passo,
        weight_decay=1e-5,
    )


def _storia(perdite: list[float]) -> list[dict[str, float]]:
    return [{"epoch": epoca, MONITOR: valore} for epoca, valore in enumerate(perdite)]


def _stato(perdite: list[float], passi: int, pianificatore=None) -> dict:
    """Le voci di latest che la ripresa legge, come le da' `load_training_state`."""
    migliore = int(np.argmin(perdite))
    return {
        "epoch": len(perdite) - 1,
        "best_epoch": migliore,
        "best_val_loss": perdite[migliore],
        "completed": False,
        "history": _storia(perdite),
        "runtime": {
            "scheduler": None if pianificatore is None else pianificatore.state_dict(),
            "media": {"passi": (len(perdite) - 1) * passi},
        },
    }


def test_epoche_arresto_e_plateau_dalla_configurazione():
    config = _config()
    # I valori di configs/h_6h_5g_innesto_corse_ifs.yaml, gli stessi della versione con INCA.
    assert limiti_della_config(config) == {
        "epoche": 200,
        "pazienza": 30,
        "plateau": {"riscaldamento": 0.01, "pazienza": 4, "riduzione": 0.5, "minimo": 0.05},
    }
    ottimizzatore = _ottimizzatore()
    fattore = pianificatore_del_passo(ottimizzatore, config, 200, 676).lr_lambdas[0]
    # Come build_scheduler in train_fold: riscaldamento sull'1% dei 200 x 676 passi della corsa.
    assert isinstance(fattore, FattorePlateau)
    assert (fattore.riscaldamento, fattore.pazienza, fattore.riduzione, fattore.minimo) == (
        1352,
        4,
        0.5,
        0.05,
    )
    passi = [gruppo["lr"] for gruppo in ottimizzatore.param_groups]
    assert passi == pytest.approx([3e-4 / 1352] * 2)
    dati = config.model_dump()
    dati["training"]["lr_schedule"] = "constant"
    with pytest.raises(TrainingError, match="plateau"):
        limiti_della_config(Config.model_validate(dati))


def test_conversione_dal_passo_costante_come_col_plateau_da_sempre():
    config = _config()
    passi = 3
    # Epoca 0 = la partenza; 4 epoche ferme (la pazienza del plateau) dimezzano il passo.
    storia = _storia([1.0, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99, 0.85, 0.9])
    sempre = _ottimizzatore()
    pianificatore_sempre = pianificatore_del_passo(sempre, config, 200, passi)
    riduzioni = []
    for record in storia:
        for _ in range(passi if record["epoch"] > 0 else 0):
            sempre.step()
            pianificatore_sempre.step()
        riduzioni.append(riduci_su_plateau(pianificatore_sempre, record[MONITOR]))
    assert riduzioni == [None, None, None, None, None, 0.5, None, None, None]
    convertito = _ottimizzatore()
    pianificatore = pianificatore_del_passo(convertito, config, 200, passi)
    fattore = converti_al_plateau(pianificatore, storia, (len(storia) - 1) * passi)
    assert vars(fattore) == vars(pianificatore_sempre.lr_lambdas[0])
    assert pianificatore.last_epoch == pianificatore_sempre.last_epoch == 24
    passo_convertito = [gruppo["lr"] for gruppo in convertito.param_groups]
    assert passo_convertito == pytest.approx([gruppo["lr"] for gruppo in sempre.param_groups])
    assert passo_convertito == pytest.approx([1.5e-4] * 2)
    # Lo stato reale del 04/12: epoche 0-4 tutte migliori, 676 passi l'una.
    reale = _ottimizzatore()
    fattore = converti_al_plateau(
        pianificatore_del_passo(reale, config, 200, 676),
        _storia([0.0905, 0.0727, 0.0670, 0.0587, 0.0491]),
        4 * 676,
    )
    assert (fattore.livello, fattore.migliore, fattore.epoche_ferme) == (1.0, 0.0491, 0)
    assert [gruppo["lr"] for gruppo in reale.param_groups] == pytest.approx([3e-4] * 2)


def test_latest_a_passo_costante_si_converte_e_gli_incoerenti_si_rifiutano():
    config = _config()
    limiti = limiti_della_config(config)
    attesa = descrizione_del_passo(3e-4, 1e-5, 0.999, limiti, 200)
    prima = {"passo": 3e-4, "costante": True, "epoche_massime": 30, "pazienza": 6}
    perdite = [0.0905, 0.0727, 0.0670, 0.0587, 0.0491]
    stato = _stato(perdite, 3)
    assert controlla_latest(stato, prima, attesa)
    pianificatore = pianificatore_del_passo(_ottimizzatore(), config, 200, 3)
    cambio = riprendi_il_plateau(stato, prima, pianificatore, 3, limiti)
    assert (cambio["data"], cambio["dall_epoca"]) == ("2026-12-04", 5)
    assert cambio["testo"].startswith(
        "parametri cambiati dall'autore il 04/12: 200 epoche, plateau come train.py"
    )
    assert "arresto dopo 30 senza miglioramento" in cambio["testo"]
    # Salvato col plateau, lo stato si riprende senza convertirlo e col cambio gia' scritto.
    convertito = _stato(perdite, 3, pianificatore)
    salvato = attesa | {"cambio": cambio}
    assert not controlla_latest(convertito, salvato, attesa)
    ripreso = pianificatore_del_passo(_ottimizzatore(), config, 200, 3)
    ripreso.load_state_dict(convertito["runtime"]["scheduler"])
    assert riprendi_il_plateau(convertito, salvato, ripreso, 3, limiti) == cambio
    incoerenti = [
        (stato | {"history": stato["history"][:2] + stato["history"][3:]}, prima),
        (stato | {"best_epoch": 3}, prima),
        (stato, prima | {"pazienza": 5}),
        (stato, prima | {"costante": False}),
        # Ferma da 6 epoche: coi limiti del passo costante la corsa era gia' finita.
        (_stato([0.05, 0.06, 0.06, 0.07, 0.07, 0.08, 0.08], 3), prima),
        (convertito, salvato | {"pazienza": 20}),
    ]
    for stato_incoerente, metadati_incoerenti in incoerenti:
        with pytest.raises(TrainingError):
            controlla_latest(stato_incoerente, metadati_incoerenti, attesa)
    altro_passo = pianificatore_del_passo(_ottimizzatore(), config, 200, 4)
    with pytest.raises(TrainingError, match="passi della media"):
        riprendi_il_plateau(stato, prima, altro_passo, 4, limiti)
    manomesso = pianificatore.state_dict()
    manomesso["lr_lambdas"] = [voce | {"epoche_ferme": 2} for voce in manomesso["lr_lambdas"]]
    ripreso = pianificatore_del_passo(_ottimizzatore(), config, 200, 3)
    ripreso.load_state_dict(manomesso)
    with pytest.raises(TrainingError, match="rigiocata"):
        riprendi_il_plateau(convertito, salvato, ripreso, 3, limiti)


def test_avanzamento_con_lo_schema_di_train_py(tmp_path, monkeypatch):
    # Lo scrive la funzione di train.py; qui se ne raccolgono i dati invece del file.
    assert rifinisci_corse_ifs._scrivi_avanzamento is _scrivi_avanzamento
    scritti = []
    monkeypatch.setattr(
        rifinisci_corse_ifs,
        "_scrivi_avanzamento",
        lambda percorso, dati: scritti.append((percorso, dati)),
    )
    percorso = tmp_path / "avanzamento.json"
    fasi = [("addestramento", 676), ("validazione media", 50)]
    attese = [{"nome": "addestramento", "totale": 676}, {"nome": "validazione media", "totale": 50}]
    segna = segna_avanzamento(percorso, fasi, 6, 0)
    for fatti in (1, 2, 3, 676):
        segna(fatti)
    # Primo e ultimo batch della fase; in mezzo al piu' ogni 20 s, come train.py.
    assert [dati["fatti"] for _, dati in scritti] == [1, 676]
    assert scritti[0] == (
        percorso,
        {"epoca": 6, "fase": "addestramento", "indice_fase": 0, "fatti": 1, "totale": 676}
        | {"fasi": attese},
    )
    segna_avanzamento(percorso, fasi, 6, 1)(50)
    assert scritti[-1][1] == {
        "epoca": 6,
        "fase": "validazione media",
        "indice_fase": 1,
        "fatti": 50,
        "totale": 50,
        "fasi": attese,
    }


def test_voce_della_cronologia_con_le_chiavi_di_train_py():
    perdita_fine = PerditaInnesto(("t2m", "td2m"), 20, 1.0)
    validazione = {
        "t2m_nll": -0.8,
        "tcc_nll": 1.0,
        "t2m_mae_celsius": 1.5,
        "tp_brier": 0.13,
        "innesto_t2m": 0.02,
        "innesto_td2m": 0.06,
        "innesto_t2m_mae": 1.59,
    }
    allenamento = {"t2m_nll": -0.9, "innesto_t2m": -0.1, "innesto_td2m": 0.0}
    voce = voce_di_epoca(
        5,
        (1.53, allenamento, 4000.0),
        (2.43, validazione, 250.0),
        perdita_fine,
        (676, 50),
        "processo 12.5 GB",
    )
    # Le voci di dwf.train.EpochRecord, con le componenti di run_epoch come sono.
    assert {campo.name for campo in fields(EpochRecord)} <= set(voce)
    assert voce["val_components"] == validazione | {"t2m_mae_1km_celsius": 1.59}
    assert "t2m_mae_1km_celsius" not in validazione and voce["components"] == allenamento
    assert voce["val_1km"] == pytest.approx(0.04) and voce["val_grossa"] == pytest.approx(2.39)
    assert voce["train_1km"] == pytest.approx(-0.05)
    assert (voce["seconds"], voce["seconds_train"], voce["seconds_val"]) == (4250.0, 4000.0, 250.0)
    assert (voce["finestre_train"], voce["finestre_val"]) == (676, 50)
    json.dumps(voce, allow_nan=False)
    partenza = voce_di_epoca(0, None, (2.47, validazione, 254.0), perdita_fine, (676, 50), "")
    assert partenza["train_loss"] is None and partenza["components"] == {}
    with pytest.raises(TrainingError):
        voce_di_epoca(6, None, (float("nan"), validazione, 1.0), perdita_fine, (676, 50), "")


def test_misure_a_1_km_della_validazione_con_la_stessa_perdita():
    """d41-04: spread previsto e MAE di rugiada e vento in unita' fisiche sui punti con INCA,
    senza cambiare perdita, componenti ne' il MAE della temperatura di `run_epoch`."""
    variabili, era5 = ("t2m", "td2m", "u10", "v10"), ("t2m", "d2m", "u10", "v10")
    stats = NormStats(
        mean=dict(zip(era5, (5.0, 1.0, 0.5, -0.5), strict=True)),
        std=dict(zip(era5, (10.0, 8.0, 3.0, 2.0), strict=True)),
        transform=dict.fromkeys(era5, "identity"),
        scale=dict.fromkeys(era5, 1.0),
        computed_on_split="train",
    )
    perdita = PerditaInnesto(variabili, 2, 1.0)
    generatore = torch.Generator().manual_seed(0)
    uscita = torch.randn(1, len(variabili) * 2 * 2, 3, 4, generator=generatore)
    batch = {}
    for colonna, nome in enumerate(variabili):
        for tipo in ("ancora", "bersaglio"):
            batch[chiave_inca(tipo, nome)] = torch.randn(1, 2, 3, 4, generator=generatore)
        # Senza INCA una colonna diversa per variabile: il vento conta dove ci sono u e v.
        maschera = torch.ones(1, 2, 3, 4)
        maschera[..., colonna] = 0.0
        batch[chiave_inca("maschera", nome)] = maschera
    misure = MisureFini(perdita, stats)
    totale, componenti = misure(uscita, batch)
    totale_atteso, componenti_attese = perdita(uscita, batch)
    assert torch.equal(totale, totale_atteso) and componenti.keys() == componenti_attese.keys()
    assert all(torch.equal(componenti[nome], valore) for nome, valore in componenti_attese.items())

    previsti, osservati, presenti, attese = {}, {}, {}, {}
    for nome, variabile in zip(variabili, era5, strict=True):
        scala, centro = stats.std[variabile], stats.mean[variabile]
        media = blocco_innesto(uscita, variabili, 2, nome, "mean")
        media = media + batch[chiave_inca("ancora", nome)]
        previsti[nome] = media.double() * scala + centro
        osservati[nome] = batch[chiave_inca("bersaglio", nome)].double() * scala + centro
        presenti[nome] = batch[chiave_inca("maschera", nome)] > 0
        log_var = blocco_innesto(uscita, variabili, 2, nome, "log_var").double()
        sigma = torch.exp(0.5 * soft_clamp(log_var))[presenti[nome]] * scala
        attese[f"innesto_{nome}_spread"] = float(sigma.mean())
    errore = (previsti["td2m"] - osservati["td2m"]).abs()[presenti["td2m"]]
    attese["innesto_td2m_mae"] = float(errore.mean())
    previsto = torch.hypot(previsti["u10"], previsti["v10"])
    osservato = torch.hypot(osservati["u10"], osservati["v10"])
    vento = presenti["u10"] & presenti["v10"]
    attese["innesto_vento_mae"] = float((previsto - osservato).abs()[vento].mean())
    assert misure.medie() == pytest.approx(attese, rel=1e-5)
    # run_epoch ne legge variabili e scadenze come da PerditaInnesto: stesso MAE della temperatura.
    t2m = _errore_t2m_fine(uscita, batch, perdita, stats)
    assert _errore_t2m_fine(uscita, batch, misure, stats) == t2m
    misure(uscita, batch)
    assert misure.medie() == pytest.approx(attese, rel=1e-5)

    validazione = {nome: float(valore) for nome, valore in componenti.items()} | misure.medie()
    validazione["innesto_t2m_mae"] = t2m[0] / t2m[1]
    voce = voce_di_epoca(1, None, (2.0, validazione, 5.0), perdita, (1, 1), "")
    riga = riga_di_epoca(voce, False)
    assert "; td2m 1 km mae " in riga and "; vento 1 km mae " in riga
    assert f"; spread 1 km t2m {validazione['innesto_t2m_spread']:.2f} td2m " in riga


def test_best_della_rifinitura_contro_lo_stato_di_latest(tmp_path):
    """Come alla ripresa del 05/12: best dell'epoca 9 con la sua perdita a 1 km, latest all'epoca
    23. Una caduta fra latest e best di un'epoca migliore si ripara, il resto si rifiuta."""
    best, pesi = tmp_path / "best", {"w": np.zeros(2, np.float32)}
    save_model(best, pesi, {"epoch": 9, MONITOR: 0.03260259638191201, "val_loss": 2.43})
    assert stato_del_migliore(best, 23, 9, 0.03260259638191201, MONITOR) == "coerente"
    assert stato_del_migliore(best, 24, 24, 0.031, MONITOR, ("indietro",)) == "indietro"
    # best si salva dopo latest: quello dell'epoca dopo non viene da una caduta della rifinitura.
    for epoca, epoca_migliore, perdita in ((23, 9, 0.0326), (23, 10, 0.0326), (8, 8, 0.04)):
        with pytest.raises(TrainingError, match="la ripresa non sceglie da sola"):
            stato_del_migliore(best, epoca, epoca_migliore, perdita, MONITOR, ("indietro",))


def test_monitor_nello_stato_di_latest(tmp_path):
    ottimizzatore = _ottimizzatore()
    pianificatore = pianificatore_del_passo(ottimizzatore, _config(), 200, 3)
    # Come lo scrive `salva` della rifinitura: il monitor in coda allo stato, nella generazione.
    salva_generazione(
        tmp_path,
        contenuti_dello_stato(
            epoch=0,
            best_epoch=0,
            best_val_loss=0.09,
            history=_storia([0.09]),
            completed=False,
            optimizer=ottimizzatore,
            scheduler=pianificatore,
            media=SimpleNamespace(state_dict=dict, passi=0, decay=0.999),
            aggiunte={"monitor": MONITOR},
        ),
    )
    stato = load_training_state(tmp_path)
    assert stato["monitor"] == MONITOR == "val_1km"
    assert list(stato)[-1] == "monitor"
    assert stato["runtime"]["scheduler"]["lr_lambdas"][0]["riscaldamento"] == 6


def _latest_a_passo_costante(perdite: list[float]) -> dict[str, bytes]:
    """Stato e metadati di latest a passo costante dopo `perdite`, come in `salva`."""
    epoca = len(perdite) - 1
    salvato = {"passo": 3e-4, "costante": True, "epoche_massime": 30, "pazienza": 6}
    metadati = {CHIAVE_CORSE_IFS: {"finestre": {"train": 676}}, "ottimizzatore": salvato}
    return contenuti_dello_stato(
        epoch=epoca,
        best_epoch=epoca,
        best_val_loss=perdite[epoca],
        history=_storia(perdite),
        completed=False,
        optimizer=_ottimizzatore(),
        scheduler=None,
        media=SimpleNamespace(state_dict=dict, passi=epoca * 676, decay=0.999),
        aggiunte={"monitor": MONITOR},
    ) | {METADATA_NAME: json.dumps(metadati).encode("utf-8")}


def test_piano_della_ripresa_da_una_pubblicazione_interrotta(tmp_path, monkeypatch):
    """Fermata dopo il manifesto, con un solo file spostato: il piano legge la generazione nuova
    intera, non il miscuglio dei file al loro posto."""
    perdite = [0.0905, 0.0727, 0.0670, 0.0587, 0.0491]
    salva_generazione(tmp_path, _latest_a_passo_costante(perdite[:4]))
    vera = persistence._rinomina
    rinomine = []

    def ferma_alla_terza(sorgente, destinazione):
        rinomine.append(destinazione)
        if len(rinomine) == 3:
            raise RuntimeError("interrotta")
        vera(sorgente, destinazione)

    monkeypatch.setattr(persistence, "_rinomina", ferma_alla_terza)
    with pytest.raises(RuntimeError, match="interrotta"):
        salva_generazione(tmp_path, _latest_a_passo_costante(perdite))
    monkeypatch.undo()
    assert (tmp_path / NUOVA_GENERAZIONE / GENERAZIONE_NAME).is_file()
    piano = piano_della_ripresa(tmp_path, _config())
    assert (piano["epoca_salvata"], piano["prossima_epoca"], piano["passi_fatti"]) == (4, 5, 2704)
    assert load_training_state(tmp_path)["monitor"] == MONITOR


def test_piano_della_ripresa_dal_solo_stato_json(tmp_path):
    perdite = [0.0905, 0.0727, 0.0670, 0.0587, 0.0491]
    save_training_state(
        tmp_path,
        epoch=4,
        best_epoch=4,
        best_val_loss=perdite[4],
        history=_storia(perdite),
        completed=False,
        optimizer=_ottimizzatore(),
        scheduler=None,
        media=SimpleNamespace(state_dict=dict, passi=4 * 676, decay=0.999),
    )
    salvato = {"passo": 3e-4, "costante": True, "epoche_massime": 30, "pazienza": 6}
    (tmp_path / "metadata.json").write_text(
        json.dumps({CHIAVE_CORSE_IFS: {"finestre": {"train": 676}}, "ottimizzatore": salvato}),
        encoding="utf-8",
    )
    piano = piano_della_ripresa(tmp_path, _config())
    assert piano["formato"] == "passo costante, da convertire al plateau"
    assert (piano["passi_per_epoca"], piano["passi_fatti"]) == (676, 2704)
    assert piano["plateau"] == {
        "livello": 1.0,
        "migliore": 0.0491,
        "epoche_ferme": 0,
        "riscaldamento_passi": 1352,
    }
    assert piano["passo_dei_gruppi"] == pytest.approx([3e-4] * 2)
    assert (piano["prossima_epoca"], piano["arresto_se_non_migliora_dopo_l_epoca"]) == (5, 34)
    assert (piano["ultima_epoca"], piano["cambio"]["dall_epoca"]) == (200, 5)
