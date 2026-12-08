"""Allunga lo store recente delle stazioni d'ingresso fino all'ultimo slot gia' passato.

Scarica dai servizi in tempo reale gli ultimi `--giorni` giorni delle stazioni scritte nello store
storico (`features.stazioni_store` della `--config`, altrimenti `--storico`;
`scripts/costruisci_stazioni_ingresso.py`), con le stesse fonti e convenzioni dello storico:
- GeoSphere: `klima-v2-1h` dall'API, lo stesso dataset dello storico (~1 h di ritardo);
- Provincia di Bolzano: `timeseries` di temperatura (`LT`) e pioggia (`N`) a 10/5 minuti, che
  l'API da' dalla riga piu' recente e qui si rimettono in ordine di tempo;
- MeteoSvizzera: i file orari `_h_recent` e `_h_now` di ogni stazione (STAC);
- DWD: orari `recent` (aggiornati una volta al giorno) completati dai 10 minuti `now` e, per
  la pioggia dell'ora 23-00 dell'ultima notte che manca in entrambi, dai 10 minuti `recent`;
- ARPAV: API dei dati in diretta (~2,5 giorni a 10/5 minuti, ~20 min di ritardo), unita
  all'archivio del tempo reale che ogni giro allunga (`dwf.data.arpav_tempo_reale`).
Ricalcola temperatura e pioggia a 6 ore per cella (`dwf.data.stazioni_ingresso`) e riscrive lo
store recente (`store_recente`): un valore nuovo sostituisce il vecchio, un buco nuovo non
cancella un valore gia' scritto. Una richiesta fallita (timeout, errore HTTP o di connessione)
toglie solo la sua stazione, contata ed elencata nel riepilogo della rete; per Bolzano,
MeteoSvizzera e DWD, se l'errore di solito passa (connessione caduta, HTTP 429 o 5xx), si ripete
prima una volta. Dopo `FALLITE_DI_FILA` fallite di fila le richieste non ancora partite non si
tentano. Le stazioni GeoSphere con serie non allineate agli istanti si scartano e contano fra le
fallite. L'esito per rete (stazioni con dati, fallite, non tentate, valori negli ultimi slot e,
per variabile, gli intervalli dello store senza nessun valore della rete: `buchi`, anche quelli
prima degli slot ricalcolati `finestra_utc`, che non si riscaricano) va nell'attributo
`copertura` dello store, che `previsione_operativa.py` riporta nella provenienza.
Esce con 1 se una rete non risponde del tutto o da' risposte che non si interpretano, con 3 se
mancano solo alcune stazioni (lo store si scrive lo stesso).

Uso:
    python -u scripts/aggiorna_stazioni_ingresso.py --config configs/h_6h_5g_finale.yaml
    python -u scripts/aggiorna_stazioni_ingresso.py [--storico datasets/...] [--giorni 6]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import certifi
import numpy as np
import pandas as pd
import requests
import xarray as xr

from dwf.config import Config
from dwf.data.arpav_tempo_reale import aggiorna_archivio
from dwf.data.stazioni_ingresso import (
    PASSO_SLOT,
    TIPO_PUNTI,
    StazioneCella,
    celle_dello_store,
    scrivi_store,
    scrivi_store_punti,
    store_recente,
    valori_alle_celle,
    valori_alle_stazioni,
)
from dwf.osservazioni import (
    _tempo_bolzano,
    serie_bolzano,
    serie_geosphere,
    serie_zip_dwd,
    tabella_meteoswiss,
    unisci_serie,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_STORICO = PROJECT_ROOT / "datasets" / "stazioni_ingresso_una_6h.zarr"
GEOSPHERE = "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v2-1h"
BOLZANO = "https://geoservices.buergernetz.bz.it/services/meteo/v1/timeseries"
METEOSWISS = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn/items/{id}"
DWD = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/"
ARCHIVIO_ARPAV = PROJECT_ROOT / "datasets" / "stazioni" / "arpav"
TIMEOUT_S = 120
PAUSA_S = 0.2
# Con tutte le reti (~1.500 stazioni) una stazione alla volta supera i 20 minuti di giornata_p.
PARALLELI = 6
# Richieste fallite di fila, in ordine di stazione, dopo cui la rete si considera ferma: le
# restanti non si tentano, altrimenti un servizio bloccato costerebbe TIMEOUT_S a stazione.
FALLITE_DI_FILA = 2 * PARALLELI
# Errori di rete che di solito passano (`_transitorio`): la richiesta si ripete una volta dopo la
# pausa. I timeout no: costano gia' TIMEOUT_S e giornata_p ferma l'aggiornamento dopo 20 minuti.
TENTATIVI_PER_STAZIONE = 2
PAUSA_RITENTATIVO_S = 5.0
STATI_HTTP_TRANSITORI = frozenset({429, 500, 502, 503, 504})
# Slot finali dello store (un giorno) di cui l'attributo `copertura` conta i valori per rete.
SLOT_COPERTURA = 4
# Uscita quando mancano alcune stazioni ma ogni rete ha risposto (2 e' degli errori di argparse).
USCITA_PARZIALE = 3
_PER_THREAD = threading.local()


def _sessione_del_thread() -> requests.Session:
    if not hasattr(_PER_THREAD, "sessione"):
        _PER_THREAD.sessione = requests.Session()
    return _PER_THREAD.sessione


class EsitoRete(NamedTuple):
    """Le stazioni di una rete: tabelle di quelle che hanno risposto, per codice, e codici delle
    fallite (richiesta fallita o, per GeoSphere, serie non allineata agli istanti) e di quelle
    non tentate (rete giudicata ferma)."""

    tabelle: dict[str, pd.DataFrame]
    fallite: list[str]
    non_tentate: list[str]


def _transitorio(errore: requests.RequestException) -> bool:
    """Vero per gli errori di rete che di solito passano: connessione caduta o rifiutata, risposta
    interrotta, HTTP 429 e 5xx. Timeout e certificati no."""
    if isinstance(errore, (requests.Timeout, requests.exceptions.SSLError)):
        return False
    if isinstance(errore, requests.HTTPError):
        return errore.response is not None and errore.response.status_code in STATI_HTTP_TRANSITORI
    return isinstance(errore, (requests.ConnectionError, requests.exceptions.ChunkedEncodingError))


def _per_stazione(ids: list[str], scarica_una) -> EsitoRete:
    """`scarica_una(sessione, codice)` per ogni stazione su `PARALLELI` thread, una sessione
    ciascuno; le stazioni senza dati (None) restano fuori. Una richiesta fallita per un errore
    transitorio (`_transitorio`) si ripete una volta; poi, o subito per timeout e altri errori
    HTTP, la stazione e' fallita. Dopo `FALLITE_DI_FILA` fallite di fila le richieste non ancora
    partite si annullano (non tentate); quelle partite o gia' finite contano col loro esito. Se
    nessuna risponde, o se una risposta non si interpreta, l'errore ferma la rete."""

    def scarica(codice: str) -> pd.DataFrame | requests.RequestException | None:
        tentativo = 1
        while True:
            try:
                return scarica_una(_sessione_del_thread(), codice)
            except requests.RequestException as errore:
                # JSON o indirizzo malformati sono anche ValueError: errori di schema, non di rete.
                if isinstance(errore, ValueError):
                    raise
                if tentativo == TENTATIVI_PER_STAZIONE or not _transitorio(errore):
                    return errore
            tentativo += 1
            time.sleep(PAUSA_RITENTATIVO_S)

    tabelle: dict[str, pd.DataFrame] = {}
    fallite: list[str] = []
    non_tentate: list[str] = []
    primo_errore: requests.RequestException | None = None
    di_fila = 0
    with ThreadPoolExecutor(max_workers=PARALLELI) as esecutore:
        futuri = [esecutore.submit(scarica, codice) for codice in ids]
        try:
            for codice, futuro in zip(ids, futuri, strict=True):
                if futuro.cancelled():
                    non_tentate.append(codice)
                    continue
                esito = futuro.result()
                if not isinstance(esito, requests.RequestException):
                    di_fila = 0
                    if esito is not None:
                        tabelle[codice] = esito
                    continue
                fallite.append(codice)
                primo_errore = primo_errore or esito
                di_fila += 1
                if di_fila == FALLITE_DI_FILA:
                    # Si annullano solo le richieste non ancora partite: quelle partite o gia'
                    # finite (scaricate) contano col loro esito.
                    for restante in futuri:
                        restante.cancel()
        finally:
            # Anche quando una risposta non si interpreta: le richieste in coda non partono.
            for restante in futuri:
                restante.cancel()
    if primo_errore is not None and len(fallite) + len(non_tentate) == len(ids):
        raise primo_errore
    return EsitoRete(tabelle, fallite, non_tentate)


def ultimo_slot(adesso: datetime) -> datetime:
    """L'ultimo slot a 6 ore non successivo ad `adesso` (UTC, senza fuso)."""
    adesso = adesso.astimezone(UTC).replace(tzinfo=None)
    return adesso.replace(hour=adesso.hour - adesso.hour % 6, minute=0, second=0, microsecond=0)


def slot_tra(primo: datetime, ultimo: datetime) -> list[datetime]:
    istanti, istante = [], primo
    while istante <= ultimo:
        istanti.append(istante)
        istante += PASSO_SLOT
    return istanti


def scarica_geosphere(
    sessione: requests.Session, ids: list[str], da: datetime, a: datetime
) -> EsitoRete:
    risposta = sessione.get(
        GEOSPHERE,
        params={
            "parameters": "tl,rr",
            "station_ids": ",".join(ids),
            "start": f"{da:%Y-%m-%dT%H:%M}",
            "end": f"{a:%Y-%m-%dT%H:%M}",
        },
        timeout=TIMEOUT_S,
    )
    risposta.raise_for_status()
    dati = risposta.json()
    tempo = pd.Series(dati["timestamps"])
    serie = {}
    scartate = []
    for elemento in dati["features"]:
        proprieta = elemento["properties"]
        parametri = proprieta["parameters"]
        tl, rr = parametri["tl"]["data"], parametri["rr"]["data"]
        # Dal 26/11/2026 l'API da' a qualche stazione piu' valori che istanti: senza un
        # allineamento certo si scarta la stazione, non l'intera rete.
        if len(tl) != len(tempo) or len(rr) != len(tempo):
            scartate.append(str(proprieta["station"]))
            continue
        serie[str(proprieta["station"])] = serie_geosphere(tempo, pd.Series(tl), pd.Series(rr))
    if scartate:
        print(
            f"geosphere: scartate {len(scartate)} stazioni con serie lunghe diversamente dai "
            f"{len(tempo)} istanti: {', '.join(scartate)}",
            flush=True,
        )
        if not serie:
            raise ValueError(
                f"geosphere: nessuna delle {len(scartate)} serie allineata agli istanti"
            )
    # Le scartate contano fra le fallite: copertura "parziale", uscita 3 e avviso nella previsione.
    return EsitoRete(serie, scartate, [])


def scarica_bolzano(
    sessione: requests.Session, ids: list[str], da: datetime, a: datetime
) -> EsitoRete:
    def una(sessione: requests.Session, codice: str) -> pd.DataFrame | None:
        parti = {}
        for sensore in ("LT", "N"):
            risposta = sessione.get(
                BOLZANO,
                params={
                    "station_code": codice,
                    "sensor_code": sensore,
                    "output_format": "JSON",
                    "date_from": f"{da - timedelta(days=1):%Y%m%d}0000",
                    "date_to": f"{a + timedelta(days=1):%Y%m%d}2359",
                },
                timeout=TIMEOUT_S,
            )
            risposta.raise_for_status()
            valori = risposta.json()
            parti[sensore] = None
            if valori:
                tabella = pd.DataFrame(valori, columns=["DATE", "VALUE"])
                # serie_bolzano ricava il passo dalle righe: in ordine inverso risulta negativo.
                parti[sensore] = tabella.iloc[_tempo_bolzano(tabella["DATE"]).argsort()]
            time.sleep(PAUSA_S)
        return serie_bolzano(parti["LT"], parti["N"])

    return _per_stazione(ids, una)


def scarica_meteoswiss(
    sessione: requests.Session, ids: list[str], da: datetime, a: datetime
) -> EsitoRete:
    def una(sessione: requests.Session, codice: str) -> pd.DataFrame | None:
        risposta = sessione.get(METEOSWISS.format(id=codice), timeout=TIMEOUT_S)
        risposta.raise_for_status()
        risorse = risposta.json().get("assets", {})
        parti = []
        for suffisso in ("_h_recent.csv", "_h_now.csv"):
            nome = next((chiave for chiave in risorse if chiave.endswith(suffisso)), None)
            if nome is None:
                continue
            file = sessione.get(risorse[nome]["href"], timeout=TIMEOUT_S)
            file.raise_for_status()
            parti.append(tabella_meteoswiss(file.content))
            time.sleep(PAUSA_S)
        return unisci_serie(parti) if parti else None

    return _per_stazione(ids, una)


def _ore_da_dieci_minuti(temperatura: pd.Series | None, pioggia: pd.Series | None) -> pd.DataFrame:
    """Ore dai 10 minuti DWD: temperatura all'ora piena, pioggia in (h-1, h] se completa."""
    colonne = {}
    if temperatura is not None:
        colonne["t2m_c"] = temperatura[temperatura.index.minute == 0]
    if pioggia is not None:
        raggruppati = pioggia.groupby(pioggia.index.ceil("h"))
        colonne["tp_mm"] = raggruppati.sum()[raggruppati.count() == 6]
    return pd.DataFrame(colonne)


def _zip_dwd_da(contenuto: bytes, da: datetime) -> bytes:
    """Lo zip DWD con le sole righe da `da`: i 10 minuti `recent` coprono ~18 mesi."""
    with zipfile.ZipFile(io.BytesIO(contenuto)) as archivio:
        nome = next(n for n in archivio.namelist() if n.startswith("produkt"))
        intestazione, *righe = archivio.read(nome).decode("latin-1").splitlines(keepends=True)
    soglia = f"{da:%Y%m%d%H%M}"
    tenute = [
        riga for riga in righe if ";" in riga and riga.split(";", 2)[1].strip() >= soglia
    ]
    uscita = io.BytesIO()
    with zipfile.ZipFile(uscita, "w") as archivio:
        archivio.writestr(nome, "".join([intestazione, *tenute]).encode("latin-1"))
    return uscita.getvalue()


def scarica_dwd(sessione: requests.Session, ids: list[str], da: datetime, a: datetime) -> EsitoRete:
    def zip_o_none(sessione: requests.Session, percorso: str) -> bytes | None:
        risposta = sessione.get(DWD + percorso, timeout=TIMEOUT_S, verify=certifi.where())
        if risposta.status_code == 404:
            return None
        risposta.raise_for_status()
        time.sleep(PAUSA_S)
        return risposta.content

    def una(sessione: requests.Session, codice: str) -> pd.DataFrame | None:
        numero = str(int(codice)).zfill(5)
        orari = {}
        for nome, percorso, colonna in (
            ("t2m_c", f"hourly/air_temperature/recent/stundenwerte_TU_{numero}_akt.zip", "TT_TU"),
            ("tp_mm", f"hourly/precipitation/recent/stundenwerte_RR_{numero}_akt.zip", "R1"),
        ):
            contenuto = zip_o_none(sessione, percorso)
            if contenuto is not None:
                orari[nome] = serie_zip_dwd(contenuto, colonna)
        dieci = {}
        for nome, percorso, colonna in (
            ("t", f"10_minutes/air_temperature/now/10minutenwerte_TU_{numero}_now.zip", "TT_10"),
            ("p", f"10_minutes/precipitation/now/10minutenwerte_nieder_{numero}_now.zip", "RWS_10"),
        ):
            contenuto = zip_o_none(sessione, percorso)
            if contenuto is not None:
                dieci[nome] = serie_zip_dwd(contenuto, colonna, formato="%Y%m%d%H%M")
        contenuto = zip_o_none(
            sessione, f"10_minutes/precipitation/recent/10minutenwerte_nieder_{numero}_akt.zip"
        )
        if contenuto is not None:
            recenti = serie_zip_dwd(_zip_dwd_da(contenuto, da), "RWS_10", formato="%Y%m%d%H%M")
            pioggia = pd.concat([recenti, dieci.get("p")])
            dieci["p"] = pioggia[~pioggia.index.duplicated(keep="last")].sort_index()
        blocchi = [_ore_da_dieci_minuti(dieci.get("t"), dieci.get("p"))]
        if orari:
            # Gli orari pubblicati prevalgono sulle ore ricostruite dai 10 minuti.
            blocchi.append(pd.DataFrame(orari))
        pieni = [blocco for blocco in blocchi if not blocco.empty]
        tabella = unisci_serie(pieni or [pd.DataFrame()])
        return None if tabella.dropna(how="all").empty else tabella

    return _per_stazione(ids, una)


def scarica_arpav(
    sessione: requests.Session, ids: list[str], da: datetime, a: datetime
) -> EsitoRete:
    # L'API tiene ~2,5 giorni: le ore prima vengono dall'archivio che ogni giro allunga. Le
    # stazioni con la richiesta fallita restano con le ore dell'archivio, se ci sono. Non si
    # ritentano: `aggiorna_archivio` non dice se l'errore era un timeout, e le richieste sono una
    # dopo l'altra (anche il supervisore allunga l'archivio ogni 6 ore).
    tabelle, fallite = aggiorna_archivio(sessione, ARCHIVIO_ARPAV, ids)
    return EsitoRete(tabelle, fallite, [])


SCARICATORI = {
    "geosphere": scarica_geosphere,
    "bolzano": scarica_bolzano,
    "meteoswiss": scarica_meteoswiss,
    "dwd": scarica_dwd,
    "arpav": scarica_arpav,
}


def leggi_recente(
    percorso: Path, quante: int, dimensione: str
) -> tuple[list[datetime], dict[str, np.ndarray]] | None:
    if not percorso.exists():
        return None
    with xr.open_zarr(percorso, consolidated=True, chunks=None) as dati:
        if dati.sizes[dimensione] != quante:
            raise SystemExit(
                f"{percorso}: {dati.sizes[dimensione]} {dimensione}, lo storico ne ha {quante}"
            )
        istanti = list(pd.to_datetime(dati["valid_time"].values).to_pydatetime())
        valori = {nome: np.asarray(dati[nome].values, dtype=np.float32) for nome in ("t2m", "tp6")}
    return istanti, valori


def _elenco(codici: list[str], massimo: int = 20) -> str:
    """I primi `massimo` codici e quanti altri."""
    testo = ", ".join(codici[:massimo])
    return testo + (f" e altre {len(codici) - massimo}" if len(codici) > massimo else "")


def _intervalli(istanti: list[datetime], vuoti: np.ndarray) -> list[list[str]]:
    """Gli `istanti` con `vuoti` vero, uniti in intervalli di slot consecutivi [primo, ultimo]."""
    uniti: list[list[str]] = []
    for indice in np.flatnonzero(vuoti):
        testo = f"{istanti[indice]:%Y-%m-%dT%H:%MZ}"
        if indice > 0 and vuoti[indice - 1]:
            uniti[-1][1] = testo
        else:
            uniti.append([testo, testo])
    return uniti


def valori_per_rete(
    celle: list[StazioneCella],
    valori: dict[str, np.ndarray],
    punti: bool,
    istanti: list[datetime] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per rete e variabile, le colonne dello store che la rete riempie (le sue stazioni, o le
    celle a cui da' la variabile) e quante hanno un valore in ciascuno degli ultimi
    `SLOT_COPERTURA` slot. Con `istanti` (uno per riga di `valori`) anche i `buchi`: gli
    intervalli [primo, ultimo] di slot in cui nessuna colonna della rete ha un valore."""
    colonne: dict[str, dict[str, set[int]]] = {}
    for posizione, voce in enumerate(celle):
        colonna = posizione if punti else voce.cella
        for nome in voce.variabili:
            colonne.setdefault(voce.fonte, {}).setdefault(nome, set()).add(colonna)
    conteggi: dict[str, dict[str, dict[str, Any]]] = {}
    for rete, per_nome in colonne.items():
        conteggi[rete] = {"colonne": {}, "con_valore": {}}
        for nome, indici in per_nome.items():
            finiti = np.isfinite(valori[nome][-SLOT_COPERTURA:, sorted(indici)])
            conteggi[rete]["colonne"][nome] = len(indici)
            conteggi[rete]["con_valore"][nome] = finiti.sum(axis=1).tolist()
            if istanti is not None:
                vuoti = ~np.isfinite(valori[nome][:, sorted(indici)]).any(axis=1)
                conteggi[rete].setdefault("buchi", {})[nome] = _intervalli(istanti, vuoti)
    return conteggi


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--giorni", type=float, default=6.0,
        help="giorni da ricalcolare (default: la finestra d'ingresso di 5 giorni piu' uno)",
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="config con le stazioni accese: il suo store delle stazioni vale come --storico",
    )
    parser.add_argument("--storico", type=Path, default=STORE_STORICO)
    args = parser.parse_args()
    os.environ.setdefault(
        "REQUESTS_CA_BUNDLE", str(Path(os.environ["TEMP"]) / "dwf_bench" / "windows_roots.pem")
    )
    storico = args.storico
    if args.config is not None:
        config = Config.load(args.config, project_root=PROJECT_ROOT)
        storico = (
            config.stazioni_punti_path
            if config.features.include_stazioni_puntuali
            else config.stazioni_path
        )
    recente = store_recente(storico)

    celle: list[StazioneCella] = celle_dello_store(storico)
    with xr.open_zarr(storico, consolidated=True, chunks=None) as dati_storici:
        n_storico = dati_storici.sizes["slot"]
        fine_storico = pd.Timestamp(dati_storici["valid_time"].values[-1]).to_pydatetime()
        punti = dati_storici.attrs.get("tipo") == TIPO_PUNTI
    # Per stazione (stazioni puntuali) o per cella: stesso aggiornamento, altro asse.
    dimensione = "stazione" if punti else "cella"
    n_celle = len(celle) if punti else len({voce.cella for voce in celle})
    letto = leggi_recente(recente, n_celle, dimensione)
    ultimo = ultimo_slot(datetime.now(UTC))
    istanti = slot_tra(fine_storico + PASSO_SLOT, ultimo)
    vecchi = {
        nome: np.full((len(istanti), n_celle), np.nan, dtype=np.float32)
        for nome in ("t2m", "tp6")
    }
    if letto is not None:
        posizione = {istante: indice for indice, istante in enumerate(istanti)}
        for indice, istante in enumerate(letto[0]):
            if istante in posizione:
                for nome in vecchi:
                    vecchi[nome][posizione[istante]] = letto[1][nome][indice]

    primo = max(fine_storico + PASSO_SLOT, ultimo - timedelta(days=args.giorni))
    da_ricalcolare = slot_tra(primo, ultimo)

    def scarica_rete(rete: str) -> tuple[list[str], EsitoRete | Exception]:
        ids = sorted({voce.id for voce in celle if voce.fonte == rete})
        if not ids:
            return ids, EsitoRete({}, [], [])
        try:
            return ids, SCARICATORI[rete](
                requests.Session(), ids, primo - timedelta(hours=7), ultimo + timedelta(hours=1)
            )
        except (requests.RequestException, ValueError, KeyError) as errore:
            return ids, errore

    # Le reti in parallelo: con tutte le stazioni una dopo l'altra non stanno nei tempi di P.
    with ThreadPoolExecutor(max_workers=len(SCARICATORI)) as esecutore:
        esiti = dict(zip(SCARICATORI, esecutore.map(scarica_rete, SCARICATORI), strict=True))
    serie: dict[tuple[str, str], pd.DataFrame] = {}
    reti: dict[str, dict[str, Any]] = {}
    for rete, (ids, esito) in esiti.items():
        if not ids:
            continue
        if isinstance(esito, Exception):
            errore = f"{type(esito).__name__}: {str(esito)[:200]}"
            reti[rete] = {"stazioni": len(ids), "con_dati": 0, "errore": errore}
            print(f"{rete}: ERRORE {errore}", flush=True)
            continue
        serie.update({(rete, codice): tabella for codice, tabella in esito.tabelle.items()})
        reti[rete] = {
            "stazioni": len(ids),
            "con_dati": len(esito.tabelle),
            "fallite": esito.fallite,
            "non_tentate": esito.non_tentate,
        }
        riepilogo = f"{rete}: {len(esito.tabelle)} stazioni su {len(ids)}"
        if esito.fallite:
            riepilogo += f", richieste fallite per {len(esito.fallite)}: {_elenco(esito.fallite)}"
        if esito.non_tentate:
            riepilogo += (
                f", non tentate {len(esito.non_tentate)} dopo {FALLITE_DI_FILA} fallite di fila: "
                f"{_elenco(esito.non_tentate)}"
            )
        print(riepilogo, flush=True)

    nuovi = (valori_alle_stazioni if punti else valori_alle_celle)(serie, celle, da_ricalcolare)
    inizio = istanti.index(da_ricalcolare[0])
    for nome in vecchi:
        tratto = vecchi[nome][inizio : inizio + len(da_ricalcolare)]
        vecchi[nome][inizio : inizio + len(da_ricalcolare)] = np.where(
            np.isfinite(nuovi[nome]), nuovi[nome], tratto
        )
    aggiornato = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    ferme = [rete for rete, voce in reti.items() if "errore" in voce]
    parziali = [
        rete for rete, voce in reti.items() if voce.get("fallite") or voce.get("non_tentate")
    ]
    esito_aggiornamento = "reti ferme" if ferme else "parziale" if parziali else "completo"
    conteggi = valori_per_rete(celle, vecchi, punti, istanti)
    finestra = [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in (da_ricalcolare[0], da_ricalcolare[-1])]
    for rete in reti:
        for nome, buchi in conteggi.get(rete, {}).get("buchi", {}).items():
            if not buchi:
                continue
            permanenti = sum(ultimo_vuoto < finestra[0] for _, ultimo_vuoto in buchi)
            elenco = ", ".join(
                f"{primo_vuoto}..{ultimo_vuoto}" for primo_vuoto, ultimo_vuoto in buchi[:4]
            )
            altri = f" e altri {len(buchi) - 4}" if len(buchi) > 4 else ""
            print(
                f"{rete}: {nome} senza valori in {elenco}{altri} ({permanenti} su {len(buchi)} "
                "prima degli slot ricalcolati, che non si riscaricano)",
                flush=True,
            )
    # Con lo store, nella stessa scrittura: la previsione la riporta nella provenienza.
    copertura = {
        "aggiornato_utc": aggiornato,
        "esito": esito_aggiornamento,
        "asse": dimensione,
        "slot_utc": [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in istanti[-SLOT_COPERTURA:]],
        # Slot ricalcolati da questo aggiornamento: i `buchi` prima di questi non si riscaricano.
        "finestra_utc": finestra,
        "reti": {rete: {**voce, **conteggi.get(rete, {})} for rete, voce in reti.items()},
    }
    (scrivi_store_punti if punti else scrivi_store)(
        recente, istanti, vecchi, celle, primo_slot=n_storico,
        attributi={"aggiornato": aggiornato, "copertura": json.dumps(copertura)},
    )
    for istante, t2m, tp6 in zip(
        istanti[-4:], vecchi["t2m"][-4:], vecchi["tp6"][-4:], strict=True
    ):
        print(
            f"{istante:%d/%m %H} UTC: temperatura in "
            f"{int(np.isfinite(t2m).sum())}/{n_celle} {dimensione}, "
            f"pioggia in {int(np.isfinite(tp6).sum())}/{n_celle}",
            flush=True,
        )
    print(f"esito: {esito_aggiornamento}", flush=True)
    if ferme:
        return 1
    return USCITA_PARZIALE if parziali else 0


if __name__ == "__main__":
    with registra_esecuzione("aggiorna_stazioni_ingresso"):
        esito = main()
    raise SystemExit(esito)
