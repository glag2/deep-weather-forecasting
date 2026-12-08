"""Verifica un periodo gia' ingerito e, solo se integro, cancella i GRIB corrispondenti.

La prova si appoggia a ``slot_stats.parquet``, la tabella canonica prodotta dalla
finalizzazione rileggendo l'intero store: per ogni slot e ogni variabile deve risultare
nessun valore mancante e la griglia piena. Non serve riscansionare lo Zarr, perche' quella
tabella e' gia' il risultato di una scansione completa.

Attenzione a cosa questa verifica dimostra e cosa no. Dimostra che i campi sono presenti e
finiti sulla griglia attesa. Non dimostra che ogni metadato del GRIB originale sia stato
conservato. I GRIB restano comunque riscaricabili dal CDS.

Senza ``--cancella`` non tocca nulla: mostra soltanto cosa verrebbe rimosso.

Uso:
    python scripts/verifica_e_cancella_grib.py --start 2002-01 --end 2011-12
    python scripts/verifica_e_cancella_grib.py --start 2002-01 --end 2011-12 --cancella
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
CELLE_ATTESE = 261 * 401


def mesi_del_periodo(inizio: str, fine: str) -> list[str]:
    anno_i, mese_i = (int(p) for p in inizio.split("-"))
    anno_f, mese_f = (int(p) for p in fine.split("-"))
    mesi = []
    anno, mese = anno_i, mese_i
    while (anno, mese) <= (anno_f, mese_f):
        mesi.append(f"{anno:04d}-{mese:02d}")
        mese += 1
        if mese == 13:
            anno, mese = anno + 1, 1
    return mesi


def slot_del_periodo(store: Path, mesi: set[str]) -> np.ndarray:
    tempi = xr.open_zarr(store, consolidated=True)["valid_time"].values
    etichette = np.datetime_as_string(tempi, unit="M")
    return np.nonzero(np.isin(etichette, list(mesi)))[0]


def variabili_dinamiche(store: Path) -> list[str]:
    """Solo i campi con dimensione temporale.

    ``variables.parquet`` elenca anche le statiche, che non compaiono nelle statistiche
    per slot: contarne le righe darebbe un'attesa sbagliata.
    """
    dataset = xr.open_zarr(store, consolidated=True)
    return sorted(nome for nome, campo in dataset.data_vars.items() if "slot" in campo.dims)


def verifica(statistiche: Path, slot: np.ndarray, variabili: list[str]) -> tuple[bool, str]:
    tabella = pl.read_parquet(statistiche).filter(pl.col("slot_index").is_in(slot.tolist()))

    mancanti = set(variabili) - set(tabella["variable"].unique().to_list())
    if mancanti:
        return False, f"variabili assenti dalle statistiche: {sorted(mancanti)}"

    attese = len(slot) * len(variabili)
    if tabella.height != attese:
        return False, f"righe {tabella.height}, attese {attese}"

    con_nan = tabella.filter(pl.col("n_nan") > 0).height
    incomplete = tabella.filter(pl.col("n_valid") != CELLE_ATTESE).height
    if con_nan or incomplete:
        return False, f"slot con valori mancanti {con_nan}, griglie incomplete {incomplete}"

    return True, f"{len(slot)} slot x {len(variabili)} variabili integri"


def raccogli_liste(cartella: Path, mesi: list[str]) -> list[Path]:
    """File elencati nelle liste di trasferimento prodotte dalle tranche del periodo."""
    inizio, fine = mesi[0], mesi[-1]
    percorsi: list[Path] = []
    for lista in sorted(cartella.glob("move_raw_after_*.txt")):
        nome = lista.stem.replace("move_raw_after_", "")
        if "_" not in nome:
            continue
        da, a = nome.split("_", 1)
        if da < inizio or a > fine:
            continue
        for riga in lista.read_text(encoding="utf-8").splitlines():
            riga = riga.strip()
            if riga:
                percorsi.append(Path(riga))
    return percorsi


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", default="datasets/era5_slots_g_4slot.zarr")
    parser.add_argument("--tabelle", default="datasets/tables_g_4slot")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--cancella", action="store_true")
    argomenti = parser.parse_args()

    store = ROOT / argomenti.store
    tabelle = ROOT / argomenti.tabelle
    mesi = mesi_del_periodo(argomenti.start, argomenti.end)
    print(f"Periodo: {argomenti.start} .. {argomenti.end} ({len(mesi)} mesi)")

    variabili = variabili_dinamiche(store)
    print(f"Variabili dinamiche attese ({len(variabili)}): {', '.join(variabili)}")

    slot = slot_del_periodo(store, set(mesi))
    print(f"Slot nel periodo: {len(slot)}")
    if len(slot) == 0:
        raise SystemExit("nessuno slot nel periodo richiesto")

    integro, dettaglio = verifica(tabelle / "slot_stats.parquet", slot, variabili)
    print(f"Verifica: {'OK' if integro else 'FALLITA'} - {dettaglio}")
    if not integro:
        raise SystemExit("verifica fallita, nessun file cancellato")

    percorsi = raccogli_liste(tabelle, mesi)
    esistenti = [p for p in percorsi if p.exists()]
    spazio = sum(p.stat().st_size for p in esistenti)
    print(f"File elencati: {len(percorsi)} | presenti su disco: {len(esistenti)}")
    print(f"Spazio recuperabile: {spazio / 1024 ** 3:.2f} GB")
    for p in esistenti[:3]:
        print(f"  esempio: {p}")

    if not argomenti.cancella:
        print("Prova a vuoto: nessun file cancellato. Usa --cancella per procedere.")
        return 0

    cancellati = 0
    for percorso in esistenti:
        percorso.unlink()
        cancellati += 1
    print(f"CANCELLATI {cancellati}")
    print(f"LIBERATI_GB {spazio / 1024 ** 3:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
