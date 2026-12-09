"""Ricostruisce le ore MeteoSvizzera prima del 2018 nello store storico delle stazioni puntuali.

Prima del 2018 l'ora h di MeteoSvizzera copre l'intervallo SYNOP (h-20', h+40'], dal 2018
(h-1 h, h]. Dal `58bc263` `dwf.osservazioni.serie_meteoswiss` riporta le ore di prima su
(h-1 h, h] (2/3 dell'ora prima e 1/3 dell'ora), ma `datasets/stazioni_punti_6h.zarr` ha ancora i
valori di prima. Lo script ricalcola dai CSV orari gli slot fino al 2018-01-01 00 UTC delle
stazioni MeteoSvizzera e lascia il resto com'e': elenco delle stazioni (attributo `stazioni`, che
`congela_p.py` e i lettori confrontano con lo store recente), altre reti, slot dal 2018, store
recente.

Senza `--scrivi` e' una prova a secco: stampa i conteggi e non scrive nulla. Con `--scrivi` non
scrive se il ricalcolo degli slot 2018-2025 non riproduce lo store bit per bit o se l'elenco delle
stazioni riscritto non e' identico; scrive accanto allo store e lo sostituisce rinominando
(`scrivi_store_punti`: se la scrittura fallisce resta lo store di prima), poi rilegge stazioni e
valori.

Quando: dopo il test unico di D41 (`datasets/valutazioni_corse_ifs/esito_test.json`), fuori dalla
giornata di P (09:00-10:30 UTC) e mentre nessun processo legge lo store delle stazioni (giornata di
P, avvio di addestramenti o valutazioni). Circa 4 minuti e 1,5 GB di memoria (prova a secco del
06/12/2026: 216 s, picco 1,5 GB).

Effetto misurato contro le ore esatte ricavate dai dati a 10 minuti (33 stazioni-mese di 7
stazioni, revisione avversaria del 05/12/2026): MAE agli slot da 0,528 a 0,115 K per t2m e da
0,181 a 0,060 mm per la pioggia a 6 h.

Uso (prova a secco, poi scrittura):
    python -u scripts/ricostruisci_meteoswiss_storici.py
    python -u scripts/ricostruisci_meteoswiss_storici.py --scrivi
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.data.stazioni_ingresso import TIPO_PUNTI, celle_dello_store, scrivi_store_punti
from dwf.osservazioni import INIZIO_ORE_METEOSWISS, serie_meteoswiss, valori_agli_slot

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_PUNTI = PROJECT_ROOT / "datasets" / "stazioni_punti_6h.zarr"
CARTELLA_METEOSWISS = PROJECT_ROOT / "datasets" / "stazioni" / "meteoswiss" / "ogd-smn"
# Gli slot prima di questo istante hanno ore prima del 2018: t2m all'etichetta, tp6 da t-5 h a t.
FINE_SLOT_TOCCATI = INIZIO_ORE_METEOSWISS + pd.Timedelta(hours=6)
# Slot ricalcolati solo per controllo: devono uscire identici a quelli dello store.
CONTROLLO = (pd.Timestamp("2018-01-01 06:00"), pd.Timestamp("2025-12-31 18:00"))
# Attributi che `scrivi_store_punti` scrive da se'.
ATTRIBUTI_DEL_TIPO = ("tipo", "stazioni", "unita")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=STORE_PUNTI)
    parser.add_argument("--meteoswiss", type=Path, default=CARTELLA_METEOSWISS)
    parser.add_argument(
        "--solo", default="", help="id MeteoSvizzera separati da virgole (solo prova a secco)"
    )
    parser.add_argument(
        "--scrivi", action="store_true", help="scrive lo store (senza: prova a secco)"
    )
    args = parser.parse_args()
    inizio = time.monotonic()
    with xr.open_zarr(args.store, consolidated=True, chunks=None) as dati:
        attributi = dict(dati.attrs)
        tempi = pd.DatetimeIndex(pd.to_datetime(dati["valid_time"].values))
        primo_slot = int(dati["slot"].values[0])
        valori = {nome: np.array(dati[nome].values, dtype=np.float32) for nome in ("t2m", "tp6")}
    if attributi.get("tipo") != TIPO_PUNTI:
        raise SystemExit(
            f"{args.store}: non e' uno store per stazione (tipo {attributi.get('tipo')})"
        )
    stazioni = celle_dello_store(args.store)
    solo = {voce for voce in args.solo.split(",") if voce}
    scelte = [
        (posizione, voce)
        for posizione, voce in enumerate(stazioni)
        if voce.fonte == "meteoswiss" and (not solo or voce.id in solo)
    ]
    toccati = np.flatnonzero(tempi < FINE_SLOT_TOCCATI)
    controllo = np.flatnonzero((tempi >= CONTROLLO[0]) & (tempi <= CONTROLLO[1]))
    dal = tempi[0] - pd.Timedelta(days=1)
    print(
        f"{args.store.name}: {len(stazioni)} stazioni, {len(scelte)} MeteoSvizzera; slot toccati "
        f"{len(toccati)} ({tempi[toccati[0]]:%Y-%m-%d %H} - {tempi[toccati[-1]]:%Y-%m-%d %H}), "
        f"controllo {len(controllo)}; lettura {time.monotonic() - inizio:.0f} s",
        flush=True,
    )
    nuovi = {nome: valori[nome].copy() for nome in valori}
    diversi_nel_controllo = 0
    # Per variabile: valori cambiati, nuovi NaN, massimo |differenza|.
    conteggi = {"t2m": [0, 0, 0.0], "tp6": [0, 0, 0.0]}
    for numero, (posizione, voce) in enumerate(scelte, 1):
        orari = sorted((args.meteoswiss / voce.id).glob(f"ogd-smn_{voce.id}_h_*.csv"))
        if not orari:
            print(f"{voce.id}: nessun file orario, lasciata com'e'", flush=True)
            continue
        tabella = serie_meteoswiss([percorso.read_bytes() for percorso in orari])
        tabella = tabella.loc[dal:].astype(np.float32)
        for indici, verifica in ((controllo, True), (toccati, False)):
            t2m, tp6 = valori_agli_slot(tabella, list(tempi[indici].to_pydatetime()))
            for nome, ricalcolati in (("t2m", t2m), ("tp6", tp6)):
                calcolati = ricalcolati.astype(np.float32)
                salvati = valori[nome][indici, posizione]
                uguali = (calcolati == salvati) | (np.isnan(calcolati) & np.isnan(salvati))
                if verifica:
                    diversi_nel_controllo += int((~uguali).sum())
                    continue
                conteggi[nome][0] += int((~uguali).sum())
                conteggi[nome][1] += int((np.isnan(calcolati) & ~np.isnan(salvati)).sum())
                delta = np.abs(calcolati - salvati)
                if np.isfinite(delta).any():
                    conteggi[nome][2] = max(conteggi[nome][2], float(np.nanmax(delta)))
                nuovi[nome][indici, posizione] = calcolati
        if numero % 25 == 0 or numero == len(scelte):
            print(f"{numero}/{len(scelte)} stazioni, {time.monotonic() - inizio:.0f} s", flush=True)
    for nome, (cambiati, nan_nuovi, massimo) in conteggi.items():
        print(
            f"{nome}: {cambiati} valori cambiati, {nan_nuovi} nuovi NaN, max |delta| {massimo:.3f}"
        )
    print(f"controllo 2018-2025: {diversi_nel_controllo} valori diversi dallo store", flush=True)
    elenco = json.dumps([asdict(voce) for voce in stazioni], ensure_ascii=False)
    stessi = elenco == attributi["stazioni"]
    print(f"elenco delle stazioni riscritto identico: {stessi}", flush=True)
    if not args.scrivi:
        print(f"prova a secco: nulla scritto ({time.monotonic() - inizio:.0f} s)")
        return 0
    motivi = []
    if diversi_nel_controllo:
        motivi.append(f"{diversi_nel_controllo} valori 2018-2025 diversi dallo store")
    if not stessi:
        motivi.append("elenco delle stazioni riscritto diverso da quello dello store")
    if solo:
        motivi.append("con --solo si fa solo la prova a secco")
    if motivi:
        raise SystemExit("non scrivo: " + "; ".join(motivi))
    altri = {nome: valore for nome, valore in attributi.items() if nome not in ATTRIBUTI_DEL_TIPO}
    altri["meteoswiss_ore_synop"] = (
        "ore MeteoSvizzera prima del 2018 riportate su (h-1 h, h] da "
        "scripts/ricostruisci_meteoswiss_storici.py, "
        + datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    )
    scrivi_store_punti(
        args.store,
        list(tempi.to_pydatetime()),
        nuovi,
        stazioni,
        primo_slot=primo_slot,
        attributi=altri,
    )
    with xr.open_zarr(args.store, consolidated=True, chunks=None) as dati:
        rilette = dati.attrs["stazioni"] == attributi["stazioni"]
        uguali = all(
            np.array_equal(np.asarray(dati[nome].values), nuovi[nome], equal_nan=True)
            for nome in nuovi
        )
    print(
        f"scritto {args.store}: stazioni identiche {rilette}, valori riletti {uguali} "
        f"({time.monotonic() - inizio:.0f} s)"
    )
    return 0 if rilette and uguali else 1


if __name__ == "__main__":
    raise SystemExit(main())
