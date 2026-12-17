"""Vento e umidita' in quota senza rete: registro, config, store con hardlink, ingestione."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import costruisci_store_quota as costruisci
import scarica_quota_era5 as scarica

from dwf.config import Config
from dwf.data.features import InputLayout
from dwf.provenienza import impronta_configurazione
from dwf.variables import pressure_spec, spec_by_short_name

RADICE = Path(__file__).resolve().parents[1]
LATITUDINI = np.array([75.0, 74.75, 74.5], dtype=np.float32)
LONGITUDINI = np.array([-40.0, -39.75, -39.5, -39.25], dtype=np.float32)
# 30/01-03/02/2002: gennaio sugli slot 0-7, febbraio 8-19; con chunk da 6 il chunk 1 e' di entrambi.
INIZIO_ASSE = np.datetime64("2002-01-30T00", "ns")
N_SLOT = 20
SLOT_PER_CHUNK = 6
PARAMETRI_GRIB = {"u": 131, "v": 132, "q": 133}


# --------------------------------------------------------------------------- #
# Registro delle variabili e config
# --------------------------------------------------------------------------- #


def test_vento_e_umidita_in_quota_hanno_nomi_e_unita_attesi() -> None:
    for nome, (variabile, livello) in costruisci.CAMPI_QUOTA.items():
        spec = pressure_spec(variabile, livello)
        assert spec.short_name == nome
        assert spec.kind == "instantaneous" and spec.transform == "identity"
        assert spec.store_offset == 0.0
        assert spec_by_short_name(nome) is spec
    assert pressure_spec("u_component_of_wind", 850).units == "m s-1"
    assert not pressure_spec("v_component_of_wind", 700).non_negative
    assert pressure_spec("specific_humidity", 850).non_negative


def test_i_venti_a_10_e_100_m_restano_quelli_di_superficie() -> None:
    assert spec_by_short_name("u10").cds_name == "10m_u_component_of_wind"
    assert spec_by_short_name("v100").cds_name == "100m_v_component_of_wind"
    with pytest.raises(KeyError, match="campo di superficie"):
        pressure_spec("u_component_of_wind", 10)
    with pytest.raises(KeyError, match="Livello di pressione non pubblicato"):
        pressure_spec("v_component_of_wind", 512)


def test_config_rifiuta_il_vento_a_100_hpa(tmp_path: Path) -> None:
    testo = (RADICE / "configs" / "h_6h_5g_sat40.yaml").read_text(encoding="utf-8").replace(
        "    - {variable: specific_humidity, level: 700}",
        "    - {variable: specific_humidity, level: 700}\n"
        "    - {variable: u_component_of_wind, level: 100}",
    )
    percorso = tmp_path / "configs" / "vento_100.yaml"
    percorso.parent.mkdir()
    percorso.write_text(testo, encoding="utf-8")
    with pytest.raises(ValidationError, match="campo di superficie"):
        Config.load(percorso, project_root=RADICE)


def test_config_quota_aggiunge_i_cinque_campi_in_coda() -> None:
    base = Config.load(RADICE / "configs" / "h_6h_5g_sat40.yaml", project_root=RADICE)
    quota = Config.load(RADICE / "configs" / "h_6h_5g_sat_quota40.yaml", project_root=RADICE)
    nuovi = list(costruisci.CAMPI_QUOTA)
    assert quota.variables.dynamic_short_names == base.variables.dynamic_short_names + nuovi
    assert quota.variables.pressure_by_level()[850] == (
        "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity"
    )
    assert quota.zarr_path.name == "era5_slots_g_6h_quota.zarr"
    assert quota.paths.models_subdir == "h_6h_5g_sat_quota40"
    assert quota.paths.artifacts_subdir == "artifacts_h_6h_5g_sat_quota40"
    # Stessa config salvo variabili e cartelle: nient'altro deve cambiare fra le due prove.
    dati_base, dati_quota = base.model_dump(mode="json"), quota.model_dump(mode="json")
    for dati in (dati_base, dati_quota):
        dati.pop("variables")
        dati.pop("paths")
    assert dati_base == dati_quota
    strato_base, strato_quota = InputLayout.from_config(base), InputLayout.from_config(quota)
    per_variabile = quota.windows.input_slots + len(quota.features.tendency_lags)
    assert strato_quota.n_channels == strato_base.n_channels + len(nuovi) * per_variabile
    nomi_base = [canale.name for canale in strato_base.channels]
    nomi_quota = [canale.name for canale in strato_quota.channels]
    aggiunti = [nome for nome in nomi_quota if nome not in set(nomi_base)]
    assert [nome for nome in nomi_quota if nome in set(nomi_base)] == nomi_base
    assert len(aggiunti) == len(nuovi) * per_variabile
    assert {nome.split("_")[0] for nome in aggiunti} == set(nuovi)


@pytest.mark.parametrize(
    ("nome", "impronta"),
    [
        ("h_6h_prova_base40.yaml", "7241af5f3755"),
        ("h_6h_5g_base40.yaml", "f157b2110b90"),
        ("h_6h_5g_sat40.yaml", "d688e0d33f57"),
        ("h_6h_finale.yaml", "844c0805f6f3"),
    ],
)
def test_le_impronte_delle_config_esistenti_non_cambiano(nome: str, impronta: str) -> None:
    """Misurate prima di aggiungere u e v al registro (03/11): il registro non entra."""
    config = Config.load(RADICE / "configs" / nome, project_root=RADICE)
    assert impronta_configurazione(config)[:12] == impronta


# --------------------------------------------------------------------------- #
# Dati sintetici: GRIB per mese e store storico piccolo
# --------------------------------------------------------------------------- #


def istanti() -> np.ndarray:
    return INIZIO_ASSE + np.arange(N_SLOT) * np.timedelta64(6, "h")


def campi_finti(seme: int = 0) -> dict[str, np.ndarray]:
    generatore = np.random.default_rng(seme)
    forma = (N_SLOT, len(LATITUDINI), len(LONGITUDINI))
    campi = {
        nome: generatore.normal(0.0, 15.0, forma).astype(np.float32)
        for nome in ("u850", "v850", "u700", "v700")
    }
    for nome in ("q850", "q700"):
        campi[nome] = generatore.uniform(0.001, 0.012, forma).astype(np.float32)
    return campi


def scrivi_grib(percorso: Path, campi: dict[str, np.ndarray], slot: range) -> None:
    """Un messaggio GRIB2 per campo e slot, sulla griglia piccola da nord a sud."""
    import eccodes

    with percorso.open("wb") as file:
        for nome, (short_name, livello) in scarica.CAMPI_GRIB.items():
            for indice in slot:
                momento = istanti()[indice].astype("datetime64[m]").item()
                gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
                try:
                    for chiave, valore in (
                        ("Ni", len(LONGITUDINI)), ("Nj", len(LATITUDINI)),
                        ("latitudeOfFirstGridPointInDegrees", float(LATITUDINI[0])),
                        ("longitudeOfFirstGridPointInDegrees", float(LONGITUDINI[0])),
                        ("latitudeOfLastGridPointInDegrees", float(LATITUDINI[-1])),
                        ("longitudeOfLastGridPointInDegrees", float(LONGITUDINI[-1])),
                        ("iDirectionIncrementInDegrees", 0.25),
                        ("jDirectionIncrementInDegrees", 0.25),
                        ("jScansPositively", 0), ("iScansNegatively", 0),
                        ("paramId", PARAMETRI_GRIB[short_name]),
                        ("typeOfLevel", "isobaricInhPa"), ("level", livello),
                        ("dataDate", int(f"{momento:%Y%m%d}")), ("dataTime", momento.hour * 100),
                        ("bitsPerValue", 16),
                    ):
                        eccodes.codes_set(gid, chiave, valore)
                    eccodes.codes_set_values(gid, campi[nome][indice].astype(np.float64).ravel())
                    file.write(eccodes.codes_get_message(gid))
                finally:
                    eccodes.codes_release(gid)


def decodifica_q700(percorsi: list[Path]) -> dict[int, np.ndarray]:
    """q700 come lo restituisce eccodes, per minuto valido: e' cio' che lo store conterrebbe."""
    import eccodes

    valori: dict[int, np.ndarray] = {}
    for percorso in percorsi:
        with percorso.open("rb") as file:
            while (gid := eccodes.codes_grib_new_from_file(file)) is not None:
                try:
                    campo = (eccodes.codes_get(gid, "shortName"), eccodes.codes_get(gid, "level"))
                    if campo == ("q", 700):
                        data = str(eccodes.codes_get(gid, "validityDate"))
                        ora = int(eccodes.codes_get(gid, "validityTime")) // 100
                        istante = np.datetime64(f"{data[:4]}-{data[4:6]}-{data[6:]}T{ora:02d}", "m")
                        valori[int(istante.astype(np.int64))] = np.asarray(
                            eccodes.codes_get_values(gid), np.float32
                        ).reshape(len(LATITUDINI), len(LONGITUDINI))
                finally:
                    eccodes.codes_release(gid)
    return valori


def crea_store_storico(percorso: Path, q700: np.ndarray) -> None:
    generatore = np.random.default_rng(1)
    forma = (N_SLOT, len(LATITUDINI), len(LONGITUDINI))
    dimensioni = ("slot", "latitude", "longitude")
    dataset = xr.Dataset(
        {
            "t2m": (dimensioni, generatore.normal(280, 5, forma).astype(np.float32)),
            "q700": (dimensioni, q700),
        },
        coords={
            "slot": np.arange(N_SLOT, dtype=np.int32),
            "valid_time": ("slot", istanti()),
            "latitude": LATITUDINI,
            "longitude": LONGITUDINI,
        },
    )
    codifica = {nome: {"chunks": (SLOT_PER_CHUNK, len(LATITUDINI), len(LONGITUDINI))}
                for nome in ("t2m", "q700")}
    dataset.to_zarr(percorso, mode="w", consolidated=True, zarr_format=2, encoding=codifica)


def impronte_file(radice: Path) -> dict[str, tuple[str, int, int]]:
    return {
        p.relative_to(radice).as_posix(): (
            hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns, p.stat().st_ino,
        )
        for p in radice.rglob("*") if p.is_file()
    }


@pytest.fixture
def ambiente(tmp_path: Path) -> dict[str, object]:
    """GRIB di gennaio e febbraio, store storico con il q700 dei GRIB, store nuovo clonato."""
    campi = campi_finti()
    cartella = tmp_path / "grib_sorgente"
    cartella.mkdir()
    gennaio, febbraio = cartella / "quota_2002-01.grib", cartella / "quota_2002-02.grib"
    scrivi_grib(gennaio, campi, range(0, 8))
    scrivi_grib(febbraio, campi, range(8, N_SLOT))
    per_minuto = decodifica_q700([gennaio, febbraio])
    q700 = np.stack([per_minuto[int(m)] for m in scarica.minuti_da_epoca(istanti())])
    vecchio, nuovo = tmp_path / "storico.zarr", tmp_path / "quota.zarr"
    crea_store_storico(vecchio, q700)
    return {"campi": campi, "grib": {"2002-01": gennaio, "2002-02": febbraio},
            "vecchio": vecchio, "nuovo": nuovo, "tmp": tmp_path}


def clona_e_aggiungi(ambiente: dict[str, object], keepbits: int = 9) -> tuple[Path, Path]:
    vecchio, nuovo = Path(ambiente["vecchio"]), Path(ambiente["nuovo"])
    assert costruisci.esegui_clona(vecchio, nuovo) == 0
    assert costruisci.esegui_aggiungi(nuovo, keepbits, 5) == 0
    return vecchio, nuovo


# --------------------------------------------------------------------------- #
# Store con hardlink
# --------------------------------------------------------------------------- #


def test_clone_collega_i_chunk_e_copia_i_metadati(ambiente: dict[str, object]) -> None:
    vecchio, nuovo = Path(ambiente["vecchio"]), Path(ambiente["nuovo"])
    prima = impronte_file(vecchio)
    conteggi = costruisci.clona_con_hardlink(vecchio, nuovo)
    assert conteggi["hardlink"] > 0 and conteggi["metadati_copiati"] > 0
    for relativo in prima:
        origine, arrivo = vecchio / relativo, nuovo / relativo
        if origine.name in costruisci.FILE_METADATI:
            assert not os.path.samefile(origine, arrivo)
            assert arrivo.read_bytes() == origine.read_bytes()
        else:
            assert os.path.samefile(origine, arrivo)
    assert costruisci.clona_con_hardlink(vecchio, nuovo)["gia_collegati"] == conteggi["hardlink"]
    assert impronte_file(vecchio) == prima


def test_un_metadato_collegato_per_errore_viene_staccato_senza_toccare_lo_storico(
    ambiente: dict[str, object],
) -> None:
    vecchio, nuovo = Path(ambiente["vecchio"]), Path(ambiente["nuovo"])
    nuovo.mkdir()
    os.link(vecchio / ".zmetadata", nuovo / ".zmetadata")
    prima = impronte_file(vecchio)
    costruisci.clona_con_hardlink(vecchio, nuovo)
    assert not os.path.samefile(vecchio / ".zmetadata", nuovo / ".zmetadata")
    assert impronte_file(vecchio) == prima


def test_store_esteso_si_apre_con_venti_variabili_e_lo_storico_resta_identico(
    ambiente: dict[str, object],
) -> None:
    vecchio = Path(ambiente["vecchio"])
    prima = impronte_file(vecchio)
    _, nuovo = clona_e_aggiungi(ambiente, keepbits=9)
    assert impronte_file(vecchio) == prima
    dataset = xr.open_zarr(nuovo, consolidated=True, chunks=None)
    assert set(dataset.data_vars) == {"t2m", "q700", *costruisci.CAMPI_QUOTA}
    assert np.isnan(dataset["u850"].values).all()
    assert dataset["u850"].dtype == np.float32
    meta = json.loads((nuovo / ".zmetadata").read_text(encoding="utf-8"))["metadata"]
    assert meta["v700/.zarray"]["filters"] == [{"id": "bitround", "keepbits": 9}]
    assert meta["v700/.zarray"]["compressor"]["cname"] == "zstd"
    assert meta["v700/.zarray"]["chunks"] == meta["q700/.zarray"]["chunks"]
    storico = xr.open_zarr(vecchio, consolidated=True, chunks=None)
    assert np.array_equal(storico["t2m"].values, dataset["t2m"].values)
    assert costruisci.esegui_verifica(vecchio, nuovo) == 0
    with pytest.raises(RuntimeError, match="gia' esteso"):
        costruisci.clona_con_hardlink(vecchio, nuovo)


# --------------------------------------------------------------------------- #
# Asse, richieste, GRIB
# --------------------------------------------------------------------------- #


def test_mesi_e_richieste_seguono_l_asse_dello_store() -> None:
    tempi = np.arange(
        np.datetime64("2002-01-01T00", "ns"), np.datetime64("2002-04-11T00", "ns"),
        np.timedelta64(6, "h"),
    )
    mesi = scarica.mesi_dello_store(tempi)
    assert [mese.chiave for mese in mesi] == ["2002-01", "2002-02", "2002-03", "2002-04"]
    assert [mese.completo for mese in mesi] == [True, True, True, False]
    assert (mesi[1].inizio, mesi[1].fine) == (124, 236)
    assert [r.nome for r in scarica.raggruppa_richieste(mesi, 12)] == ["2002-01_2002-03", "2002-04"]
    assert [r.nome for r in scarica.raggruppa_richieste(mesi, 1)] == [m.chiave for m in mesi]
    griglia = scarica.Griglia(LATITUDINI.astype(float), LONGITUDINI.astype(float))
    trimestre = scarica.richiesta_cds(scarica.raggruppa_richieste(mesi, 12)[0], griglia)
    assert trimestre["month"] == ["01", "02", "03"] and len(trimestre["day"]) == 31
    aprile = scarica.richiesta_cds(scarica.raggruppa_richieste(mesi, 12)[1], griglia)
    assert aprile["day"] == [f"{giorno:02d}" for giorno in range(1, 11)]
    assert aprile["pressure_level"] == ["700", "850"]
    assert aprile["variable"] == [
        "specific_humidity", "u_component_of_wind", "v_component_of_wind"
    ]
    assert aprile["time"] == ["00:00", "06:00", "12:00", "18:00"]
    assert aprile["area"] == [75.0, -40.0, 74.5, -39.25]


def test_gli_anni_interi_si_uniscono_entro_il_limite_del_cds() -> None:
    tempi = np.arange(
        np.datetime64("2002-01-01T00", "ns"), np.datetime64("2007-04-01T00", "ns"),
        np.timedelta64(6, "h"),
    )
    mesi = scarica.mesi_dello_store(tempi)
    richieste = scarica.raggruppa_richieste(mesi, 12, 2)
    assert [r.nome for r in richieste] == [
        "2002-01_2003-12", "2004-01_2005-12", "2006-01_2006-12", "2007-01_2007-03",
    ]
    assert [r.nome for r in scarica.raggruppa_richieste(mesi, 12)] == [
        f"{anno}-01_{anno}-12" for anno in range(2002, 2007)
    ] + ["2007-01_2007-03"]
    # A mesi non si forma nessun anno intero: niente da unire.
    assert len(scarica.raggruppa_richieste(mesi, 6, 4)) == 11
    griglia = scarica.Griglia(LATITUDINI.astype(float), LONGITUDINI.astype(float))
    biennio = scarica.richiesta_cds(richieste[0], griglia)
    assert biennio["year"] == ["2002", "2003"]
    assert biennio["month"] == [f"{mese:02d}" for mese in range(1, 13)]
    assert len(biennio["day"]) == 31
    assert scarica.richiesta_cds(richieste[-1], griglia)["year"] == ["2007"]
    # Il primo trimestre del 2007 non e' un anno intero e resta da solo, anche a 6 anni.
    assert [r.nome for r in scarica.raggruppa_richieste(mesi, 12, 6)] == [
        "2002-01_2006-12", "2007-01_2007-03",
    ]
    assert [r.nome for r in scarica.prima_dal(richieste, "2006-01")] == [
        "2006-01_2006-12", "2007-01_2007-03", "2002-01_2003-12", "2004-01_2005-12",
    ]
    assert scarica.prima_dal(richieste, None) == richieste
    sette_anni = scarica.mesi_dello_store(np.arange(
        np.datetime64("2002-01-01T00", "ns"), np.datetime64("2009-01-01T00", "ns"),
        np.timedelta64(6, "h"),
    ))
    with pytest.raises(ValueError, match="limite CDS"):
        scarica.raggruppa_richieste(sette_anni, 12, 7)


def test_una_richiesta_gia_in_coda_tiene_i_suoi_mesi_e_passa_davanti(tmp_path: Path) -> None:
    tempi = np.arange(
        np.datetime64("2002-01-01T00", "ns"), np.datetime64("2007-01-01T00", "ns"),
        np.timedelta64(6, "h"),
    )
    mesi = scarica.mesi_dello_store(tempi)
    manifest = scarica.Manifest(tmp_path / "manifest.json")
    for mese in mesi:
        if mese.anno == 2005:
            manifest.aggiorna(mese.chiave, stato="richiesto", richiesta_in_corso="vecchia",
                              grib_in_corso="quota_2005-01_2005-12.grib")
    richieste = scarica.richieste_da_fare(mesi, manifest, tmp_path, 12, 4)
    assert [r.nome for r in richieste] == [
        "2002-01_2004-12", "2005-01_2005-12", "2006-01_2006-12",
    ]
    ordinate = scarica.avviate_davanti(scarica.prima_dal(richieste, "2006-01"), manifest, tmp_path)
    assert [r.nome for r in ordinate] == [
        "2005-01_2005-12", "2006-01_2006-12", "2002-01_2004-12",
    ]
    # Scaricata (nessuna richiesta in corso, GRIB cancellato): i mesi si raggruppano di nuovo.
    for mese in mesi:
        if mese.anno == 2005:
            manifest.aggiorna(mese.chiave, richiesta_in_corso=None)
    assert [r.nome for r in scarica.richieste_da_fare(mesi, manifest, tmp_path, 12, 4)] == [
        "2002-01_2005-12", "2006-01_2006-12",
    ]


def test_argomenti_delle_richieste_di_piu_anni() -> None:
    assert scarica.leggi_argomenti([]).anni_per_richiesta == scarica.ANNI_PER_RICHIESTA
    assert scarica.leggi_argomenti(["--prima-dal", "2021-01"]).prima_dal == "2021-01"
    for sbagliati in (["--anni-per-richiesta", "7"], ["--anni-per-richiesta", "0"],
                      ["--prima-dal", "2021-13"], ["--prima-dal", "2021-1"]):
        with pytest.raises(SystemExit):
            scarica.leggi_argomenti(sbagliati)


def test_alla_ripresa_un_grib_sul_disco_resta_la_sua_richiesta(tmp_path: Path) -> None:
    tempi = np.arange(
        np.datetime64("2002-01-01T00", "ns"), np.datetime64("2002-06-01T00", "ns"),
        np.timedelta64(6, "h"),
    )
    mesi = scarica.mesi_dello_store(tempi)
    manifest = scarica.Manifest(tmp_path / "manifest.json")
    trimestre = "quota_2002-01_2002-03.grib"
    for chiave, stato in (("2002-01", "verificato"), ("2002-02", "controllato"),
                          ("2002-03", "scaricato")):
        manifest.aggiorna(chiave, stato=stato, grib=trimestre)
    manifest.aggiorna("2002-04", stato="verificato", grib="quota_2002-04.grib")
    (tmp_path / trimestre).write_bytes(b"GRIB")

    def nomi(per_richiesta: int) -> list[str]:
        richieste = scarica.richieste_da_fare(mesi, manifest, tmp_path, per_richiesta)
        return [richiesta.nome for richiesta in richieste]

    # Il trimestre sul disco si riprende intero (gennaio lo salta l'ingestione), anche a mesi.
    assert nomi(12) == ["2002-01_2002-03", "2002-05"]
    assert nomi(1) == ["2002-01_2002-03", "2002-05"]
    (tmp_path / trimestre).unlink()
    assert nomi(12) == ["2002-02_2002-03", "2002-05"]
    assert nomi(1) == ["2002-02", "2002-03", "2002-05"]


def test_ingestione_per_mese_scrive_solo_la_sua_regione(ambiente: dict[str, object]) -> None:
    vecchio, nuovo = clona_e_aggiungi(ambiente, keepbits=9)
    prima = impronte_file(vecchio)
    mesi, griglia = scarica.apri_asse(nuovo)
    assert [(m.chiave, m.inizio, m.fine) for m in mesi] == [("2002-01", 0, 8), ("2002-02", 8, 20)]
    filtro, _ = costruisci.codec_quota(9)
    # Febbraio prima di gennaio: il chunk 1 (slot 6-11) e' condiviso e va riletto e fuso.
    for mese in (mesi[1], mesi[0]):
        grib = Path(ambiente["grib"][mese.chiave])
        indice = scarica.indicizza_grib(grib, griglia)
        scarica.controlla_copertura(indice, scarica.Richiesta((mese,)))
        controlli = scarica.controlla_mese(nuovo, grib, indice, mese, griglia)
        assert controlli["q700"]["scarto_massimo"] == 0.0
        errori = scarica.scrivi_mese(nuovo, grib, indice, mese, griglia, 9)
        assert all(voce["max_relativo"] <= 2.0**-10 for voce in errori.values())
        if mese.chiave == "2002-02":
            solo_febbraio = xr.open_zarr(nuovo, consolidated=True, chunks=None)["u850"].values
            assert np.isnan(solo_febbraio[:8]).all() and np.isfinite(solo_febbraio[8:]).all()
    dataset = xr.open_zarr(nuovo, consolidated=True, chunks=None)
    for nome in costruisci.CAMPI_QUOTA:
        letto = dataset[nome].values
        for mese in mesi:
            grib = Path(ambiente["grib"][mese.chiave])
            indice = scarica.indicizza_grib(grib, griglia)
            atteso = scarica.decodifica(
                grib, scarica.messaggi_del_mese(indice, mese)[nome], mese, griglia.forma
            )
            arrotondato = np.asarray(filtro.encode(atteso)).view(np.float32)
            assert np.array_equal(letto[mese.inizio:mese.fine], arrotondato)
            assert np.allclose(atteso, ambiente["campi"][nome][mese.inizio:mese.fine],
                               rtol=0, atol=2e-3)
    assert impronte_file(vecchio) == prima


def test_q700_sfasato_di_uno_slot_ferma_il_mese(
    ambiente: dict[str, object], tmp_path: Path
) -> None:
    vecchio = Path(ambiente["vecchio"])
    q700 = xr.open_zarr(vecchio, consolidated=True, chunks=None)["q700"].values
    sfasato = tmp_path / "sfasato.zarr"
    crea_store_storico(sfasato, np.roll(q700, 1, axis=0))
    nuovo = tmp_path / "quota_sfasata.zarr"
    costruisci.esegui_clona(sfasato, nuovo)
    mesi, griglia = scarica.apri_asse(nuovo)
    grib = Path(ambiente["grib"]["2002-02"])
    indice = scarica.indicizza_grib(grib, griglia)
    with pytest.raises(scarica.ErroreDati, match="q700 non allineato"):
        scarica.controlla_mese(nuovo, grib, indice, mesi[1], griglia)


def test_grib_capovolto_o_incompleto_viene_rifiutato(ambiente: dict[str, object]) -> None:
    import eccodes

    _, nuovo = clona_e_aggiungi(ambiente)
    mesi, griglia = scarica.apri_asse(nuovo)
    grib = Path(ambiente["grib"]["2002-02"])
    capovolto = grib.with_name("capovolto.grib")
    with grib.open("rb") as sorgente, capovolto.open("wb") as uscita:
        while (gid := eccodes.codes_grib_new_from_file(sorgente)) is not None:
            try:
                eccodes.codes_set(gid, "jScansPositively", 1)
                uscita.write(eccodes.codes_get_message(gid))
            finally:
                eccodes.codes_release(gid)
    with pytest.raises(scarica.ErroreDati, match="jScansPositively"):
        scarica.indicizza_grib(capovolto, griglia)
    indice = scarica.indicizza_grib(grib, griglia)
    with pytest.raises(scarica.ErroreDati, match="attesi"):
        scarica.controlla_copertura(indice[:-1], scarica.Richiesta((mesi[1],)))
    v700 = [m for m in indice if (m.nome, m.livello) == ("v", 700)]
    with pytest.raises(scarica.ErroreDati, match="v700"):
        scarica.messaggi_del_mese([m for m in indice if m is not v700[0]], mesi[1])
    with pytest.raises(scarica.ErroreDati, match="v700"):
        scarica.messaggi_del_mese([*indice, v700[0]], mesi[1])


def test_posizioni_sbagliate_nell_indice_o_byte_estranei_vengono_rifiutati(
    ambiente: dict[str, object],
) -> None:
    """Oltre 2 GiB eccodes su Windows dava offset 0: si leggeva il primo messaggio in silenzio."""
    import dataclasses
    from itertools import pairwise

    _, nuovo = clona_e_aggiungi(ambiente)
    mesi, griglia = scarica.apri_asse(nuovo)
    grib = Path(ambiente["grib"]["2002-02"])
    indice = scarica.indicizza_grib(grib, griglia)
    assert indice[0].posizione == 0
    assert all(dopo.posizione == prima.posizione + prima.lunghezza
               for prima, dopo in pairwise(indice))
    u850 = scarica.messaggi_del_mese(indice, mesi[1])["u850"]
    spostato = [dataclasses.replace(u850[0], posizione=u850[1].posizione), *u850[1:]]
    with pytest.raises(scarica.ErroreDati, match="atteso"):
        scarica.decodifica(grib, spostato, mesi[1], griglia.forma)
    sporco = grib.with_name("sporco.grib")
    sporco.write_bytes(grib.read_bytes() + b"\0" * 8)
    with pytest.raises(scarica.ErroreDati, match="dopo l'ultimo messaggio"):
        scarica.indicizza_grib(sporco, griglia)


def test_valori_non_plausibili_vengono_rifiutati() -> None:
    with pytest.raises(scarica.ErroreDati, match="vento fuori scala"):
        scarica.controlla_valori("u850", np.array([[[0.0, 130.0]]], np.float32))
    with pytest.raises(scarica.ErroreDati, match="umidita'"):
        scarica.controlla_valori("q850", np.array([[[-1e-5, 0.01]]], np.float32))
    with pytest.raises(scarica.ErroreDati, match="non finiti"):
        scarica.controlla_valori("v700", np.array([[[np.nan, 1.0]]], np.float32))


# --------------------------------------------------------------------------- #
# Lavoro completo con un client CDS finto
# --------------------------------------------------------------------------- #


# Indirizzo finto -> contenuto: il download passa da `scarica_con_ripresa`, sostituita nei test.
_FILE_FINTI: dict[str, bytes] = {}


class _Risultati:
    def __init__(self, dati: bytes) -> None:
        self.location = f"finto://{hashlib.sha256(dati).hexdigest()}"
        self.content_length = len(dati)
        _FILE_FINTI[self.location] = dati


@pytest.fixture(autouse=True)
def _download_finto(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    scaricati: list[str] = []

    def scarica_finto(url: str, dimensione: int, parziale: Path, **_: object) -> None:
        dati = _FILE_FINTI[url]
        assert len(dati) == dimensione
        scaricati.append(url)
        parziale.write_bytes(dati)

    monkeypatch.setattr(scarica, "scarica_con_ripresa", scarica_finto)
    return scaricati


class _Remoto:
    def __init__(self, dati: bytes, identificativo: str, stato: str = "successful") -> None:
        self.request_id = identificativo
        self.status = stato
        self._dati = dati

    def get_results(self) -> _Risultati:
        return _Risultati(self._dati)


class _ClienteFinto:
    def __init__(self, per_mese: dict[str, bytes]) -> None:
        self.per_mese = per_mese
        self.richieste: list[dict[str, object]] = []
        self.remoti: dict[str, _Remoto] = {}

    def submit(self, dataset: str, richiesta: dict[str, object]) -> _Remoto:
        assert dataset == "reanalysis-era5-pressure-levels"
        self.richieste.append(richiesta)
        chiave = f"{richiesta['year'][0]}-{richiesta['month'][0]}"
        remoto = _Remoto(self.per_mese[chiave], f"finto-{len(self.richieste)}")
        self.remoti[remoto.request_id] = remoto
        return remoto

    def get_remote(self, identificativo: str) -> _Remoto:
        return self.remoti[identificativo]


def lavoro_per(
    nuovo: Path, cartella: Path, richieste: list[scarica.Richiesta] | None = None,
    **opzioni: object,
) -> scarica.Lavoro:
    mesi, griglia = scarica.apri_asse(nuovo)
    return scarica.Lavoro(
        store=nuovo, cartella=cartella,
        manifest=scarica.Manifest(nuovo.with_name(nuovo.stem + "_manifest.json")),
        griglia=griglia, richieste=richieste or scarica.raggruppa_richieste(mesi, 1),
        solo_scaricamento=False, soglia_memoria=99.0, disco_minimo_gb=0.0,
        budget_gb=1.0, env_file=cartella / ".env", keepbits=9, **{"anticipo": 1, **opzioni},
    )


def test_lavoro_scarica_una_richiesta_alla_volta_ingerisce_e_cancella_i_grib(
    ambiente: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    vecchio, nuovo = clona_e_aggiungi(ambiente)
    prima = impronte_file(vecchio)
    cliente = _ClienteFinto({k: Path(v).read_bytes() for k, v in ambiente["grib"].items()})
    cartella = Path(ambiente["tmp"]) / "grib_lavoro"
    cartella.mkdir()
    lavoro = lavoro_per(nuovo, cartella)
    monkeypatch.setattr(scarica.Lavoro, "_cliente", lambda self: cliente)
    monkeypatch.setattr(scarica, "memoria_impegnata", lambda: 10.0)
    thread = threading.Thread(target=lavoro.scaricatore, daemon=True)
    thread.start()
    lavoro.ingestore()
    thread.join(timeout=60)
    assert not thread.is_alive() and lavoro.motivo_fermata is None
    assert [r["month"] for r in cliente.richieste] == [["01"], ["02"]]
    stati = {chiave: voce["stato"] for chiave, voce in lavoro.manifest.dati["mesi"].items()}
    assert stati == {"2002-01": "verificato", "2002-02": "verificato"}
    assert lavoro.manifest.mese("2002-01")["sha256"] == hashlib.sha256(
        Path(ambiente["grib"]["2002-01"]).read_bytes()
    ).hexdigest()
    assert list(cartella.iterdir()) == []
    dataset = xr.open_zarr(nuovo, consolidated=True, chunks=None)
    assert all(np.isfinite(dataset[nome].values).all() for nome in costruisci.CAMPI_QUOTA)
    assert impronte_file(vecchio) == prima
    finale = scarica.verifica_finale(nuovo, 99.0)
    assert finale["corretto"] and finale["u850"]["chunk"] == -(-N_SLOT // SLOT_PER_CHUNK)


def test_una_richiesta_di_due_mesi_li_ingerisce_entrambi_e_cancella_il_grib(
    ambiente: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, nuovo = clona_e_aggiungi(ambiente)
    grib = ambiente["grib"]
    insieme = Path(grib["2002-01"]).read_bytes() + Path(grib["2002-02"]).read_bytes()
    cliente = _ClienteFinto({"2002-01": insieme})
    cartella = Path(ambiente["tmp"]) / "grib_due_mesi"
    cartella.mkdir()
    # I due mesi dello store piccolo sono parziali e `raggruppa_richieste` non li unirebbe: la
    # richiesta si costruisce a mano. Anticipo di un mese: parte comunque, a disco vuoto.
    mesi, _ = scarica.apri_asse(nuovo)
    lavoro = lavoro_per(nuovo, cartella, richieste=[scarica.Richiesta(tuple(mesi))])
    monkeypatch.setattr(scarica.Lavoro, "_cliente", lambda self: cliente)
    monkeypatch.setattr(scarica, "memoria_impegnata", lambda: 10.0)
    thread = threading.Thread(target=lavoro.scaricatore, daemon=True)
    thread.start()
    lavoro.ingestore()
    thread.join(timeout=60)
    assert not thread.is_alive() and lavoro.motivo_fermata is None
    assert [r["month"] for r in cliente.richieste] == [["01", "02"]]
    voci = lavoro.manifest.dati["mesi"]
    assert {chiave: voce["stato"] for chiave, voce in voci.items()} == {
        "2002-01": "verificato", "2002-02": "verificato",
    }
    assert {voce["grib"] for voce in voci.values()} == {"quota_2002-01_2002-02.grib"}
    assert list(cartella.iterdir()) == [] and lavoro.mesi_in_disco == 0
    assert scarica.verifica_finale(nuovo, 99.0)["corretto"]


def test_alla_ripartenza_la_richiesta_ancora_in_coda_si_riprende(
    ambiente: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, nuovo = clona_e_aggiungi(ambiente)
    grib = {chiave: Path(percorso).read_bytes() for chiave, percorso in ambiente["grib"].items()}
    cliente = _ClienteFinto(grib)
    # Inviate da un processo interrotto: gennaio e' ancora in coda, febbraio e' fallita sul CDS.
    cliente.remoti = {
        "vecchia-1": _Remoto(grib["2002-01"], "vecchia-1", "accepted"),
        "vecchia-2": _Remoto(b"", "vecchia-2", "failed"),
    }
    cartella = Path(ambiente["tmp"]) / "grib_in_coda"
    cartella.mkdir()
    lavoro = lavoro_per(nuovo, cartella)
    for chiave, identificativo in (("2002-01", "vecchia-1"), ("2002-02", "vecchia-2")):
        lavoro.manifest.aggiorna(chiave, stato="richiesto", richiesta_in_corso=identificativo,
                                 grib_in_corso=f"quota_{chiave}.grib")
    monkeypatch.setattr(scarica.Lavoro, "_cliente", lambda self: cliente)
    monkeypatch.setattr(scarica, "memoria_impegnata", lambda: 10.0)
    thread = threading.Thread(target=lavoro.scaricatore, daemon=True)
    thread.start()
    lavoro.ingestore()
    thread.join(timeout=60)
    assert not thread.is_alive() and lavoro.motivo_fermata is None
    assert [r["month"] for r in cliente.richieste] == [["02"]]
    voci = lavoro.manifest.dati["mesi"]
    assert [voci[chiave]["richiesta_id"] for chiave in ("2002-01", "2002-02")] == [
        "vecchia-1", "finto-1",
    ]
    assert all(voce["stato"] == "verificato" and voce["richiesta_in_corso"] is None
               for voce in voci.values())


def test_la_successiva_va_in_coda_mentre_si_scarica_la_prima_senza_doppioni(
    ambiente: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, nuovo = clona_e_aggiungi(ambiente)
    grib = {chiave: Path(percorso).read_bytes() for chiave, percorso in ambiente["grib"].items()}
    eventi: list[str] = []

    class _ClienteAnnotato(_ClienteFinto):
        def submit(self, dataset: str, richiesta: dict[str, object]) -> _Remoto:
            eventi.append(f"invio {richiesta['month'][0]}")
            return super().submit(dataset, richiesta)

    def scarica_annotato(url: str, dimensione: int, parziale: Path, **_: object) -> None:
        eventi.append(f"download {parziale.name}")
        parziale.write_bytes(_FILE_FINTI[url])

    cliente = _ClienteAnnotato(grib)
    cartella = Path(ambiente["tmp"]) / "grib_anticipo"
    cartella.mkdir()
    lavoro = lavoro_per(nuovo, cartella, anticipo=2)
    monkeypatch.setattr(scarica, "scarica_con_ripresa", scarica_annotato)
    monkeypatch.setattr(scarica.Lavoro, "_cliente", lambda self: cliente)
    monkeypatch.setattr(scarica, "memoria_impegnata", lambda: 10.0)
    thread = threading.Thread(target=lavoro.scaricatore, daemon=True)
    thread.start()
    lavoro.ingestore()
    thread.join(timeout=60)
    assert not thread.is_alive() and lavoro.motivo_fermata is None
    assert eventi == [
        "invio 01", "invio 02", "download quota_2002-01.grib.partial",
        "download quota_2002-02.grib.partial",
    ]
    voci = lavoro.manifest.dati["mesi"]
    assert [voci[chiave]["richiesta_id"] for chiave in ("2002-01", "2002-02")] == [
        "finto-1", "finto-2",
    ]
    assert all(voce["stato"] == "verificato" for voce in voci.values())


def test_la_ripresa_raggruppa_solo_i_mesi_non_verificati(
    ambiente: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, nuovo = clona_e_aggiungi(ambiente)
    grib = {chiave: Path(percorso).read_bytes() for chiave, percorso in ambiente["grib"].items()}
    cliente = _ClienteFinto(grib)
    cartella = Path(ambiente["tmp"]) / "grib_ripresa"
    raggruppati: list[list[str]] = []
    raggruppa = scarica.raggruppa_richieste

    def raggruppa_e_annota(
        mesi: list[scarica.Mese], per_richiesta: int, anni_per_richiesta: int = 1,
    ) -> list[scarica.Richiesta]:
        raggruppati.append([mese.chiave for mese in mesi])
        return raggruppa(mesi, per_richiesta, anni_per_richiesta)

    monkeypatch.setattr(scarica, "raggruppa_richieste", raggruppa_e_annota)
    monkeypatch.setattr(scarica.Lavoro, "_cliente", lambda self: cliente)
    monkeypatch.setattr(scarica, "memoria_impegnata", lambda: 10.0)
    monkeypatch.setattr(scarica, "priorita_bassa", lambda: None)
    comuni = ["--store", str(nuovo), "--cartella-grib", str(cartella), "--disco-minimo-gb", "0"]
    assert scarica.esegui(scarica.leggi_argomenti(
        [*comuni, "--mesi", "2002-01", "--mesi-per-richiesta", "1"]
    )) == 0
    (cartella / "quota_avanzo.grib").write_bytes(b"GRIB di un raggruppamento precedente")
    # Il parziale di febbraio, ancora da fare, si riprende; quello di un gruppo vecchio no.
    (cartella / "quota_2002-02.grib.partial").write_bytes(b"GR")
    (cartella / "quota_2002-02.grib.partial.json").write_text("{}", encoding="utf-8")
    (cartella / "quota_avanzo.grib.partial").write_bytes(b"GR")
    trovati: list[bool] = []

    def scarica_e_guarda(url: str, dimensione: int, parziale: Path, **_: object) -> None:
        trovati.append(parziale.exists() and parziale.with_name(parziale.name + ".json").exists()
                       and not (cartella / "quota_avanzo.grib.partial").exists())
        parziale.with_name(parziale.name + ".json").unlink(missing_ok=True)
        parziale.write_bytes(_FILE_FINTI[url])

    monkeypatch.setattr(scarica, "scarica_con_ripresa", scarica_e_guarda)
    # Ora a richieste annuali: gennaio e' gia' verificato, non entra nei gruppi ne' si riscarica.
    assert scarica.esegui(scarica.leggi_argomenti([*comuni, "--mesi-per-richiesta", "12"])) == 0
    assert trovati == [True]
    assert raggruppati[-1] == ["2002-02"]
    assert [r["month"] for r in cliente.richieste] == [["01"], ["02"]]
    assert list(cartella.iterdir()) == []
    manifest = scarica.Manifest(nuovo.with_name(nuovo.stem + "_manifest.json"))
    assert manifest.dati["completo"] and manifest.dati["verifica_finale"]["corretto"]
    assert manifest.mese("2002-01")["grib"] == "quota_2002-01.grib"


def test_un_rifiuto_del_cds_ferma_tutto_senza_ripetere_la_richiesta(
    ambiente: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    _, nuovo = clona_e_aggiungi(ambiente)
    chiamate: list[int] = []

    class _ClienteRifiutato:
        def submit(self, dataset: str, richiesta: dict[str, object]) -> None:
            chiamate.append(1)
            risposta = requests.Response()
            risposta.status_code = 403
            raise requests.HTTPError("403 Client Error: User is disabled", response=risposta)

    cartella = Path(ambiente["tmp"]) / "grib_rifiuto"
    cartella.mkdir()
    lavoro = lavoro_per(nuovo, cartella)
    monkeypatch.setattr(scarica.Lavoro, "_cliente", lambda self: _ClienteRifiutato())
    lavoro.scaricatore()
    assert chiamate == [1]
    assert "rifiutato" in str(lavoro.motivo_fermata)
    with pytest.raises(scarica.Fermata):
        lavoro.ingestore()


def test_il_file_ferma_blocca_prima_di_ogni_richiesta(
    ambiente: dict[str, object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, nuovo = clona_e_aggiungi(ambiente)
    cliente = _ClienteFinto({})
    cartella = Path(ambiente["tmp"]) / "grib_ferma"
    cartella.mkdir()
    lavoro = lavoro_per(nuovo, cartella)
    lavoro.file_ferma.write_text("stop", encoding="utf-8")
    monkeypatch.setattr(scarica.Lavoro, "_cliente", lambda self: cliente)
    lavoro.scaricatore()
    assert cliente.richieste == []
    with pytest.raises(scarica.Fermata, match="ferma"):
        lavoro.ingestore()
