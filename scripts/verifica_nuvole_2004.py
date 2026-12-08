"""Verifiche delle nuvole Meteosat 2004-2008: prodotti di prova e store riempito.

`prodotti`: per ogni zip CLM dato, formato (membri, prefisso prima di `GRIB`, edizione), chiavi di
geometria e satellite; conversione con `ConvertitoreStorico` e con la mappa storica; posizione
sulle coste (quota di sereno su terra contro `lsm` di ERA5 nelle celle costiere, a livello di
pixel come `verifica_geolocalizzazione_clm.py`, scandendo la longitudine di +-4 gradi e la
latitudine di +-1: il massimo deve cadere a spostamento nullo); correlazione della frazione
nuvolosa con `tcc` di ERA5 nello slot come `verifica_maschere.py`; per uno slot gia' osservato
nello store storico, uguaglianza delle frazioni e dello zip.

`store`: per anno, quota di slot osservati e satelliti, posizione sulle coste (scansione di
+-16 celle in longitudine e +-4 in latitudine) e correlazione con `tcc` su un campione di slot;
scrive la tabella fra i marcatori di `--rapporto`.

Uso (dalla radice del progetto; con `OPENBLAS_NUM_THREADS=1`, altrimenti il solo `import numpy`
impegna ~0,7 GB su questa macchina):
    python scripts/verifica_nuvole_2004.py prodotti --zip a.zip b.zip --json esito.json
    python scripts/verifica_nuvole_2004.py store
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import verifica_geolocalizzazione_clm as geolocalizzazione
from aggiorna_nuvole_meteosat import ARCHIVIO_RIFERIMENTO, INDICE_STORICO, STORE_STORICO
from costruisci_nuvole_2004 import (
    DESTINAZIONE,
    SOGLIA_MEMORIA,
    apri,
    aspetta_memoria,
    asse,
    impronta_memoria,
    leggi_righe,
    priorita_bassa,
)
from scarica_nuvole_2004 import CARTELLA_ARCHIVI, INIZIO

from dwf.data.nuvole_operative import (
    ConvertitoreStorico,
    chiavi_geometria,
    costruttore_storico,
    firma_geometria,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ERA5 = PROJECT_ROOT / "datasets" / "era5_slots_g_4slot.zarr"
STATICO = PROJECT_ROOT / "datasets" / "era5_static.zarr"
RAPPORTO = PROJECT_ROOT / "agent" / "research" / "2026-11-03_nuvole_2004_2008.md"
MARCA_INIZIO = "<!-- verifica-store: inizio -->"
MARCA_FINE = "<!-- verifica-store: fine -->"
CHIAVI_IN_PIU = (
    "editionNumber", "centre", "gridDefinitionTemplateNumber", "productDefinitionTemplateNumber",
    "latitudeOfSubSatellitePointInDegrees", "orientationOfTheGridInDegrees", "Xo", "Yo",
    "dataDate", "dataTime", "satelliteSeries", "satelliteNumber", "instrumentType",
)
SPOSTAMENTI_LON = tuple(passo * 0.2 for passo in range(-20, 21))
SPOSTAMENTI_LAT = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
# Celle di spostamento nello store: 16 in longitudine sono 4 gradi, piu' dei 3,4 di Meteosat-8.
CELLE_LON = 16
CELLE_LAT = 4
CLASSE_ACQUA, CLASSE_TERRA, CLASSE_NUVOLA, CLASSE_SENZA_DATO = 0, 1, 2, 3
PIXEL_MINIMI_TCC = 10
SERENO_MINIMO = 2 * 255
CELLE_COSTIERE_MINIME = 200
# Un errore di scala della navigazione sposterebbe soprattutto il nord, lontano dal nadir.
BANDE = (("nord", 55.0, 90.0), ("centro", 40.0, 55.0), ("sud", -90.0, 40.0))


# --------------------------------------------------------------------------- #
# Misure comuni
# --------------------------------------------------------------------------- #


def correlazione(primo: np.ndarray, secondo: np.ndarray) -> float:
    if primo.size < 2 or primo.std() == 0 or secondo.std() == 0:
        return float("nan")
    return float(np.corrcoef(primo, secondo)[0, 1])


def coppie_tcc(
    frazioni: np.ndarray, tcc: np.ndarray, pixel_per_cella: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Nuvola e `tcc` nelle celle osservate per almeno meta' e con 10 pixel, come
    `verifica_maschere.py` (frazione della classe nuvola sul totale dei pixel)."""
    quote = frazioni.astype(np.float32) / 255.0
    utile = (
        (quote[CLASSE_SENZA_DATO] < 0.5) & (pixel_per_cella >= PIXEL_MINIMI_TCC) & np.isfinite(tcc)
    )
    return quote[CLASSE_NUVOLA][utile], tcc[utile]


def correlazione_costa(
    terra: np.ndarray, sereno: np.ndarray, lsm: np.ndarray, costa: np.ndarray, dy: int, dx: int
) -> tuple[float, int]:
    """Quota di sereno su terra contro `lsm` spostata di (`dy`, `dx`) celle, sulle coste."""
    altezza, larghezza = lsm.shape
    margine_y, margine_x = CELLE_LAT, CELLE_LON
    satellite = (slice(margine_y, altezza - margine_y), slice(margine_x, larghezza - margine_x))
    riferimento = (
        slice(margine_y + dy, altezza - margine_y + dy),
        slice(margine_x + dx, larghezza - margine_x + dx),
    )
    usabili = costa[riferimento] & (sereno[satellite] >= SERENO_MINIMO)
    celle = int(usabili.sum())
    if celle < CELLE_COSTIERE_MINIME:
        return float("nan"), celle
    quota = terra[satellite][usabili] / sereno[satellite][usabili]
    return correlazione(quota, lsm[riferimento][usabili]), celle


def scansione_costa(
    terra: np.ndarray, sereno: np.ndarray, lsm: np.ndarray, costa: np.ndarray
) -> dict[str, Any]:
    """Correlazione a spostamento nullo e spostamento migliore, per asse."""
    esito: dict[str, Any] = {}
    esito["r"], esito["celle"] = correlazione_costa(terra, sereno, lsm, costa, 0, 0)
    for asse_nome, spostamenti in (
        ("dx", range(-CELLE_LON, CELLE_LON + 1)), ("dy", range(-CELLE_LAT, CELLE_LAT + 1))
    ):
        valori = {
            passo: correlazione_costa(
                terra, sereno, lsm, costa,
                passo if asse_nome == "dy" else 0, passo if asse_nome == "dx" else 0,
            )[0]
            for passo in spostamenti
        }
        finiti = {passo: valore for passo, valore in valori.items() if np.isfinite(valore)}
        esito[f"migliore_{asse_nome}"] = max(finiti, key=finiti.get) if finiti else None
    return esito


def leggi_tcc(era5: Path, slot: int) -> np.ndarray:
    return np.asarray(apri(era5, "tcc", "r")[slot], dtype=np.float32)


def leggi_lsm(statico: Path) -> tuple[np.ndarray, np.ndarray]:
    lsm = geolocalizzazione.carica_lsm(statico)
    return lsm, geolocalizzazione.maschera_costiera(lsm)


def slot_di(tempi: np.ndarray, chiave: str) -> int | None:
    """Indice dello slot `AAAAMMGGTHHMMZ` sull'asse, o None se non c'e'."""
    momento = np.datetime64(
        f"{chiave[:4]}-{chiave[4:6]}-{chiave[6:8]}T{chiave[9:11]}:{chiave[11:13]}", "ns"
    )
    trovati = np.flatnonzero(tempi == momento)
    return int(trovati[0]) if trovati.size else None


# --------------------------------------------------------------------------- #
# Prodotti di prova
# --------------------------------------------------------------------------- #


def formato_zip(archivio: Path) -> dict[str, Any]:
    """Membri dello zip, prefisso prima di `GRIB`, edizione e lunghezza dichiarata del messaggio."""
    with zipfile.ZipFile(archivio) as contenuto:
        membri = {voce.filename: voce.file_size for voce in contenuto.infolist()}
        grib = [nome for nome in membri if nome.endswith(".grb")]
        dati = contenuto.read(grib[0]) if len(grib) == 1 else b""
    inizio = dati.find(b"GRIB")
    edizione = dati[inizio + 7] if inizio >= 0 and len(dati) > inizio + 16 else None
    if edizione == 2:
        lunghezza = int.from_bytes(dati[inizio + 8 : inizio + 16], "big")
    elif edizione == 1:
        lunghezza = int.from_bytes(dati[inizio + 4 : inizio + 7], "big")
    else:
        lunghezza = None
    return {
        "membri": membri, "prefisso_byte": inizio, "edizione_grib": edizione,
        "lunghezza_messaggio": lunghezza, "byte_dopo_il_messaggio": (
            None if lunghezza is None else len(dati) - inizio - lunghezza
        ),
    }


def chiavi_complete(archivio: Path) -> dict[str, Any]:
    import eccodes

    from dwf.fusione_satellite.cloudmask import _grib_bytes

    chiavi = chiavi_geometria(archivio)
    messaggio = eccodes.codes_new_from_message(_grib_bytes(archivio))
    try:
        for nome in CHIAVI_IN_PIU:
            if eccodes.codes_is_defined(messaggio, nome):
                chiavi[nome] = eccodes.codes_get(messaggio, nome)
    finally:
        eccodes.codes_release(messaggio)
    return {nome: (valore.item() if hasattr(valore, "item") else valore)
            for nome, valore in chiavi.items()}


def coordinate_pixel(
    chiavi: dict[str, Any], passo: str, cache: dict[tuple, tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """Posizioni nel disco e (lat, lon) dei pixel che possono cadere nel dominio, per geometria."""
    from dwf.fusione_satellite.geostationary import geometry_from_grib

    chiave = (firma_geometria(chiavi), passo, chiavi["dx"] if passo == "grib" else None,
              chiavi["dy"] if passo == "grib" else None)
    if chiave not in cache:
        latitudine, longitudine, valido = geolocalizzazione.lonlat_completi(
            geometry_from_grib(chiavi, step_source=passo)
        )
        # Solo i pixel che possono cadere nel dominio anche spostati: dimezza il calcolo.
        scelti = (
            valido & (latitudine > 5) & (latitudine < 80) & (longitudine > -50)
            & (longitudine < 70)
        )
        cache[chiave] = (
            np.flatnonzero(scelti), np.stack([latitudine[scelti], longitudine[scelti]])
        )
    return cache[chiave]


def posizione_pixel(
    classi: np.ndarray, chiavi: dict[str, Any], lsm: np.ndarray, costa: np.ndarray,
    cache: dict[tuple, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Coste a livello di pixel con la geometria del file, scandendo longitudine e latitudine.

    Confronta anche il passo angolare nominale con quello ricavato da `dx`/`dy` del file.
    """
    lsm_piatto, costa_piatta = lsm.reshape(-1), costa.reshape(-1)

    def punteggio(dlat: float, dlon: float, passo: str = "nominal") -> tuple[float, int]:
        posizioni, coordinate = coordinate_pixel(chiavi, passo, cache)
        indice, dentro = geolocalizzazione.indice_celle(
            coordinate[0], coordinate[1], np.ones(posizioni.size, dtype=bool), dlat, dlon
        )
        conta = geolocalizzazione.conteggi([classi.reshape(-1)[posizioni]], indice, dentro)
        return geolocalizzazione.punteggio(conta, lsm_piatto, costa_piatta)

    longitudini = {passo: punteggio(0.0, passo)[0] for passo in SPOSTAMENTI_LON}
    latitudini = {passo: punteggio(passo, 0.0)[0] for passo in SPOSTAMENTI_LAT}
    finiti_lon = {p: v for p, v in longitudini.items() if np.isfinite(v)}
    finiti_lat = {p: v for p, v in latitudini.items() if np.isfinite(v)}
    zero, celle = punteggio(0.0, 0.0)
    sub_lon = float(chiavi["longitudeOfSubSatellitePointInDegrees"])
    return {
        "r": zero, "celle": celle,
        "migliore_dlon": max(finiti_lon, key=finiti_lon.get) if finiti_lon else None,
        "r_migliore_dlon": max(finiti_lon.values()) if finiti_lon else None,
        "migliore_dlat": max(finiti_lat, key=finiti_lat.get) if finiti_lat else None,
        # Con la longitudine sub-satellite dello storico (0 gradi) al posto di quella del file.
        "r_con_sub_lon_0": punteggio(0.0, -sub_lon)[0] if sub_lon else zero,
        "r_passo_grib": punteggio(0.0, 0.0, "grib")[0],
    }


def esegui_prodotti(argomenti: argparse.Namespace) -> int:
    aspetta_memoria(argomenti.soglia_memoria, "prodotti")
    costruttore = costruttore_storico()
    convertitore = ConvertitoreStorico(
        argomenti.riferimento, argomenti.indice, argomenti.cartella_indici
    )
    storico_indice = np.load(argomenti.indice)
    indice_storico, dentro_storico = storico_indice["indice"], storico_indice["dentro"]
    pixel_storici = storico_indice["pixel_per_cella"]
    lsm, costa = leggi_lsm(argomenti.statico)
    tempi = asse(argomenti.storico)
    osservato_storico = np.asarray(apri(argomenti.storico, "osservato", "r")[:])
    cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    esiti = []
    for archivio in argomenti.zip:
        aspetta_memoria(argomenti.soglia_memoria, archivio.name)
        chiave = archivio.stem.removeprefix("clm_full_")
        esito: dict[str, Any] = {"zip": archivio.name, "sha256": hashlib.sha256(
            archivio.read_bytes()).hexdigest(), "formato": formato_zip(archivio)}
        chiavi = chiavi_complete(archivio)
        esito["chiavi"] = chiavi
        esito["firma"] = firma_geometria(chiavi)
        frazioni, geometria = convertitore.frazioni(archivio)
        indice, dentro, _ = convertitore.mappa(archivio)
        pixel = np.bincount(
            indice[dentro].astype(np.int64), minlength=lsm.size
        ).reshape(lsm.shape)
        esito["geometria"] = geometria
        esito["celle_con_pixel"] = int((pixel > 0).sum())
        storiche = costruttore.frazioni_slot(archivio, indice_storico, dentro_storico)
        esito["uguale_a_mappa_storica"] = bool(np.array_equal(frazioni, storiche))
        classi, _ = costruttore.read_cloud_mask(archivio)
        esito["classi_pixel"] = {
            str(classe): int(conta) for classe, conta in enumerate(np.bincount(
                classi.reshape(-1), minlength=4))
        }
        esito["coste_pixel"] = posizione_pixel(classi, chiavi, lsm, costa, cache)
        del classi
        slot = slot_di(tempi, chiave)
        esito["slot"] = slot
        if slot is not None:
            tcc = leggi_tcc(argomenti.era5, slot)
            nuvola, riferimento = coppie_tcc(frazioni, tcc, pixel)
            esito["tcc_r"], esito["tcc_celle"] = correlazione(nuvola, riferimento), nuvola.size
            nuvola, riferimento = coppie_tcc(storiche, tcc, pixel_storici)
            esito["tcc_r_mappa_storica"] = correlazione(nuvola, riferimento)
            if osservato_storico[slot]:
                nello_store = np.asarray(apri(argomenti.storico, "frazioni", "r")[slot])
                esito["uguale_allo_store_storico"] = bool(np.array_equal(frazioni, nello_store))
                grezzo = (
                    argomenti.raw / chiave[:4] / chiave[4:6] / archivio.name
                )
                if grezzo.is_file():
                    esito["zip_uguale_al_grezzo_storico"] = (
                        hashlib.sha256(grezzo.read_bytes()).hexdigest() == esito["sha256"]
                    )
        esiti.append(esito)
        coste = esito["coste_pixel"]
        print(
            f"{archivio.name}: GRIB{esito['formato']['edizione_grib']} prefisso "
            f"{esito['formato']['prefisso_byte']} B, sub-lon "
            f"{chiavi.get('longitudeOfSubSatellitePointInDegrees')}, dy {chiavi.get('dy')}, "
            f"geometria {geometria}; coste r {coste['r']:.3f} (celle {coste['celle']}, "
            f"migliore dlon {coste['migliore_dlon']}, dlat {coste['migliore_dlat']}, "
            f"con sub-lon 0: {coste['r_con_sub_lon_0']:.3f}, passo da dx/dy "
            f"{coste['r_passo_grib']:.3f}); "
            f"tcc r {esito.get('tcc_r', float('nan')):.3f} "
            f"(mappa storica {esito.get('tcc_r_mappa_storica', float('nan')):.3f}); "
            f"store storico uguale: {esito.get('uguale_allo_store_storico', '-')}",
            flush=True,
        )
    if argomenti.json:
        argomenti.json.write_text(
            json.dumps(esiti, indent=1, default=str) + "\n", encoding="utf-8"
        )
    print(impronta_memoria(), flush=True)
    return 0


# --------------------------------------------------------------------------- #
# Store riempito, per anno
# --------------------------------------------------------------------------- #


def satelliti_per_slot(manifest_store: Path, manifest_grezzi: Path) -> dict[str, str]:
    """Satellite (MSG1, MSG2, ...) per chiave di slot: dal 2009 dal manifest dei grezzi."""
    satelliti: dict[str, str] = {}
    for voce in leggi_righe(manifest_grezzi):
        if voce.get("status") == "downloaded" and voce.get("target_utc"):
            satelliti[voce["target_utc"]] = str(voce.get("product_id", "")).split("-")[0]
    for voce in leggi_righe(manifest_store):
        if voce.get("stato") == "osservato":
            satelliti[voce["target_utc"]] = voce.get("satellite", "?")
    return satelliti


def chiave_slot(momento: np.datetime64) -> str:
    return str(np.datetime_as_string(momento, unit="m")).replace("-", "").replace(":", "") + "Z"


def tabella_anni(argomenti: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, int]]:
    store = argomenti.store
    tempi = asse(store)
    osservato = np.asarray(apri(store, "osservato", "r")[:]) > 0
    eta = np.asarray(apri(store, "eta_minuti", "r")[:])
    frazioni = apri(store, "frazioni", "r")
    pixel = np.asarray(apri(store, "pixel_per_cella", "r")[:])
    latitudini = np.asarray(apri(store, "latitude", "r")[:])
    lsm, costa = leggi_lsm(argomenti.statico)
    manifest_store = store.with_name(store.stem + "_manifest.jsonl")
    satelliti = satelliti_per_slot(manifest_store, argomenti.raw / "manifest.jsonl")
    geometrie = Counter(
        voce.get("geometria", "?") for voce in leggi_righe(manifest_store)
        if voce.get("stato") == "osservato"
    )
    anni = tempi.astype("datetime64[Y]").astype(int) + 1970
    generatore = np.random.default_rng(argomenti.seme)
    righe = []
    for anno in np.unique(anni):
        aspetta_memoria(argomenti.soglia_memoria, f"anno {anno}")
        nell_anno = np.flatnonzero(anni == anno)
        visti = nell_anno[osservato[nell_anno]]
        riga: dict[str, Any] = {
            "anno": int(anno), "slot": int(nell_anno.size), "osservati": int(visti.size),
            "riempiti_in_avanti": int((eta[visti] > 45).sum()),
            "satelliti": dict(Counter(satelliti.get(chiave_slot(tempi[s]), "?") for s in visti)),
        }
        if anno == INIZIO.year:
            dal_primo = nell_anno[tempi[nell_anno] >= np.datetime64(INIZIO, "ns")]
            riga["slot_dal_primo_giorno"] = int(dal_primo.size)
        campione = np.sort(generatore.choice(
            visti, size=min(argomenti.campioni_per_anno, visti.size), replace=False
        ))
        terra = np.zeros(lsm.shape)
        sereno = np.zeros(lsm.shape)
        nuvole, coperture = [], []
        for slot in campione:
            quote = np.asarray(frazioni[int(slot)])
            terra += quote[CLASSE_TERRA]
            sereno += quote[CLASSE_TERRA].astype(np.float64) + quote[CLASSE_ACQUA]
            nuvola, copertura = coppie_tcc(quote, leggi_tcc(argomenti.era5, int(slot)), pixel)
            nuvole.append(nuvola)
            coperture.append(copertura)
        riga["campione"] = int(campione.size)
        if campione.size:
            riga["costa"] = scansione_costa(terra, sereno, lsm, costa)
            riga["costa_bande"] = {
                nome: scansione_costa(
                    terra, sereno, lsm,
                    costa & ((latitudini >= basso) & (latitudini < alto))[:, np.newaxis],
                )
                for nome, basso, alto in BANDE
            }
            nuvola, copertura = np.concatenate(nuvole), np.concatenate(coperture)
            riga["tcc_r"], riga["tcc_celle"] = correlazione(nuvola, copertura), int(nuvola.size)
        righe.append(riga)
        print(json.dumps(riga, default=str), flush=True)
    return righe, dict(geometrie)


def numero(valore: Any, cifre: int = 3) -> str:
    if valore is None or (isinstance(valore, float) and not np.isfinite(valore)):
        return "-"
    return f"{valore:.{cifre}f}"


def markdown_anni(righe: list[dict[str, Any]], geometrie: dict[str, int], store: Path) -> str:
    testa = [
        MARCA_INIZIO,
        f"Verifica dello store `{store.name}` (scritta da `scripts/verifica_nuvole_2004.py "
        "store`): per anno slot osservati, satelliti, slot riempiti con un prodotto di oltre 45 "
        "minuti prima, correlazione sulle coste (quota di sereno su terra contro `lsm`, celle "
        "costiere, spostamento migliore in celle) e con `tcc` di ERA5 su un campione di slot.",
        "",
        f"Geometrie degli slot riempiti (manifest): {geometrie or 'nessuna'}.",
        "",
        "| anno | slot | osservati | quota | satelliti | >45 min | campione | costa r | "
        "spost. migliore (dx, dy) | tcc r |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for riga in righe:
        costa = riga.get("costa") or {}
        base = riga.get("slot_dal_primo_giorno", riga["slot"])
        quota = 100.0 * riga["osservati"] / base if base else 0.0
        satelliti = ", ".join(
            f"{nome} {conta}" for nome, conta in sorted(riga["satelliti"].items())
        )
        nota = " (dal 29/01)" if "slot_dal_primo_giorno" in riga else ""
        testa.append(
            f"| {riga['anno']} | {riga['slot']} | {riga['osservati']} | {quota:.1f}%{nota} | "
            f"{satelliti or '-'} | {riga['riempiti_in_avanti']} | {riga['campione']} | "
            f"{numero(costa.get('r'))} | ({costa.get('migliore_dx', '-')}, "
            f"{costa.get('migliore_dy', '-')}) | {numero(riga.get('tcc_r'))} |"
        )
    testa += [
        "",
        "Coste per fascia di latitudine (nord oltre 55 N, centro 40-55 N, sud sotto 40 N): "
        "r e spostamento migliore (dx, dy) in celle.",
        "",
        "| anno | " + " | ".join(nome for nome, _, _ in BANDE) + " |",
        "|---|" + "---|" * len(BANDE),
    ]
    for riga in righe:
        bande = riga.get("costa_bande") or {}
        celle = [
            f"{numero(bande[nome].get('r'))} ({bande[nome].get('migliore_dx')}, "
            f"{bande[nome].get('migliore_dy')})" if nome in bande else "-"
            for nome, _, _ in BANDE
        ]
        testa.append(f"| {riga['anno']} | " + " | ".join(celle) + " |")
    testa.append(MARCA_FINE)
    return "\n".join(testa)


def scrivi_sezione(rapporto: Path, sezione: str) -> None:
    """Sostituisce la sezione fra i marcatori; senza marcatori la aggiunge in fondo."""
    testo = rapporto.read_text(encoding="utf-8") if rapporto.exists() else (
        "# Nuvole Meteosat 2004-2008\n"
    )
    if MARCA_INIZIO in testo and MARCA_FINE in testo:
        prima = testo.split(MARCA_INIZIO, 1)[0]
        dopo = testo.split(MARCA_FINE, 1)[1]
        testo = prima + sezione + dopo
    else:
        testo = testo.rstrip("\n") + "\n\n" + sezione + "\n"
    rapporto.parent.mkdir(parents=True, exist_ok=True)
    rapporto.write_text(testo, encoding="utf-8")


def esegui_store(argomenti: argparse.Namespace) -> int:
    aspetta_memoria(argomenti.soglia_memoria, "store")
    righe, geometrie = tabella_anni(argomenti)
    scrivi_sezione(argomenti.rapporto, markdown_anni(righe, geometrie, argomenti.store))
    print(f"tabella scritta in {argomenti.rapporto}; {impronta_memoria()}", flush=True)
    return 0


def leggi_argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sotto = parser.add_subparsers(dest="comando", required=True)
    for nome in ("prodotti", "store"):
        comando = sotto.add_parser(nome)
        comando.add_argument("--storico", type=Path, default=STORE_STORICO)
        comando.add_argument("--era5", type=Path, default=ERA5)
        comando.add_argument("--statico", type=Path, default=STATICO)
        comando.add_argument("--raw", type=Path, default=CARTELLA_ARCHIVI)
        comando.add_argument("--soglia-memoria", type=float, default=SOGLIA_MEMORIA)
    prodotti = sotto.choices["prodotti"]
    prodotti.add_argument("--zip", type=Path, nargs="+", required=True)
    prodotti.add_argument("--json", type=Path)
    prodotti.add_argument("--riferimento", type=Path, default=ARCHIVIO_RIFERIMENTO)
    prodotti.add_argument("--indice", type=Path, default=INDICE_STORICO)
    prodotti.add_argument("--cartella-indici", type=Path, required=True)
    store = sotto.choices["store"]
    store.add_argument("--store", type=Path, default=DESTINAZIONE)
    store.add_argument("--campioni-per-anno", type=int, default=24)
    store.add_argument("--seme", type=int, default=0)
    store.add_argument("--rapporto", type=Path, default=RAPPORTO)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argomenti = leggi_argomenti(argv)
    priorita_bassa()
    with registra_esecuzione(f"verifica_nuvole_2004_{argomenti.comando}"):
        if argomenti.comando == "prodotti":
            return esegui_prodotti(argomenti)
        return esegui_store(argomenti)


if __name__ == "__main__":
    raise SystemExit(main())
