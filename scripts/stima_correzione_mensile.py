"""Correzione IFS -> ERA5 per variabile, mese, ora UTC e cella, dalle differenze (todo A26).

Dallo store di `costruisci_differenze_complete.py`, che gia' esclude la validazione del fold, per
ogni variabile e ora UTC lo scarto medio IFS - ERA5 di un mese e' la media delle differenze dei tre
mesi centrati su di esso (circolari), su tutti gli anni. Se in quei tre mesi la variabile ha meno
di `--minimo` istanti a quell'ora (tcc e sd ci sono solo dal 20/11/2025) vale lo scarto di tutto
l'anno a quell'ora, e il ripiego si registra. In ingresso la rete riceve -scarto, interpolato fra
i centri dei mesi (`CorrezioneMensileIfs`).

Con `--escludi` restano fuori i giorni indicati, e la stima va in un file a parte (`--uscita`):
serve agli ingressi del test, perche' le differenze arrivano oltre la sua fine (come in D41).

Uso:
    python scripts/stima_correzione_mensile.py --config configs/h_6h_5g_grezzi.yaml
    python scripts/stima_correzione_mensile.py --config configs/h_6h_5g_globale_crps.yaml
        --escludi 2026-04-10 2026-07-08
        --uscita datasets/correzione_ifs_era5_mensile_senza_test.npz
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.ingressi_ifs import MESI, PASSO_ORE, VARIABILE_SCRITTO, CorrezioneMensileIfs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORE = tuple(range(0, 24, PASSO_ORE))
# Cella del modello piu' vicina a PDI di Fassa (46,42 N, 11,67 E), solo per il riassunto.
CELLA_PDI = (114, 207)


def stima(
    store: Path,
    variabili: Sequence[str],
    minimo: int,
    blocco: int = 64,
    escluso: tuple[date, date] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scarto medio IFS - ERA5 `(variabili, mesi, ore, H, W)`, istanti usati e ripiego
    `(variabili, mesi, ore)`. Un istante conta per una variabile solo se il suo campo e' finito
    ovunque e non cade nei giorni di `escluso`, estremi compresi."""
    with xr.open_zarr(store, consolidated=True, chunks=None) as differenze:
        segno = np.asarray(differenze[VARIABILE_SCRITTO].values)
        if not segno.size or not (segno == 1).all():
            raise SystemExit(f"Store delle differenze incompleto: {store}")
        tempi = pd.DatetimeIndex(pd.to_datetime(differenze.valid_time.values))
        mesi = tempi.month.to_numpy() - 1
        ore = tempi.hour.to_numpy() // PASSO_ORE
        fuori = np.zeros(len(tempi), dtype=bool)
        if escluso is not None:
            giorni = tempi.normalize()
            fuori = (giorni >= pd.Timestamp(escluso[0])) & (giorni <= pd.Timestamp(escluso[1]))
        altezza, larghezza = differenze.sizes["latitude"], differenze.sizes["longitude"]
        forma = (len(variabili), MESI, len(ORE))
        scarto = np.empty((*forma, altezza, larghezza), dtype=np.float32)
        conteggi = np.zeros(forma, dtype=np.int64)
        ripiego = np.zeros(forma, dtype=bool)
        for indice, nome in enumerate(variabili):
            somme = np.zeros((MESI, len(ORE), altezza, larghezza))
            quanti = np.zeros((MESI, len(ORE)), dtype=np.int64)
            for inizio in range(0, len(tempi), blocco):
                fetta = slice(inizio, inizio + blocco)
                valori = np.asarray(differenze[nome].isel(istante=fetta).values, dtype=np.float64)
                for passo, campo in enumerate(valori):
                    if not fuori[inizio + passo] and np.isfinite(campo).all():
                        somme[mesi[inizio + passo], ore[inizio + passo]] += campo
                        quanti[mesi[inizio + passo], ore[inizio + passo]] += 1
            totale = quanti.sum(axis=0)
            if not totale.all():
                vuote = [ORE[ora] for ora in np.flatnonzero(totale == 0)]
                raise SystemExit(f"{nome}: nessuna differenza alle {vuote} UTC")
            anno = somme.sum(axis=0) / totale[:, None, None]
            for mese in range(MESI):
                vicini = [(mese - 1) % MESI, mese, (mese + 1) % MESI]
                tre, n_tre = somme[vicini].sum(axis=0), quanti[vicini].sum(axis=0)
                for ora in range(len(ORE)):
                    conteggi[indice, mese, ora] = n_tre[ora]
                    if n_tre[ora] >= minimo:
                        scarto[indice, mese, ora] = tre[ora] / n_tre[ora]
                    else:
                        scarto[indice, mese, ora] = anno[ora]
                        ripiego[indice, mese, ora] = True
            print(
                f"  {nome:5s} istanti per ora {dict(zip(ORE, totale.tolist(), strict=True))}, "
                f"mesi-ora col ripiego annuale {int(ripiego[indice].sum())}/{MESI * len(ORE)}",
                flush=True,
            )
    return scarto, conteggi, ripiego


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--minimo", type=int, default=60, help="istanti per mese e ora")
    parser.add_argument(
        "--escludi",
        type=date.fromisoformat,
        nargs=2,
        metavar=("DA", "FINO"),
        help="giorni da lasciare fuori, estremi compresi",
    )
    parser.add_argument("--uscita", type=Path, help="file da scrivere al posto di quello di config")
    parser.add_argument("--progetto", type=Path, default=PROJECT_ROOT, help="contiene datasets")
    args = parser.parse_args()

    config = Config.load(args.config, project_root=args.progetto)
    variabili = tuple(config.training.differenze_ifs_variabili)
    store = config.differenze_ifs_path
    destinazione = args.uscita or config.correzione_ifs_mensile_path
    if args.escludi and destinazione.resolve() == config.correzione_ifs_mensile_path.resolve():
        parser.error("--escludi vuole un'altra --uscita: il file di config lo usa l'addestramento")
    escludi = tuple(args.escludi) if args.escludi else None
    scarto, conteggi, ripiego = stima(store, variabili, args.minimo, escluso=escludi)
    if escludi is not None:
        escluso = np.array([giorno.isoformat() for giorno in escludi])
    else:
        with xr.open_zarr(store, consolidated=True, chunks=None) as differenze:
            escluso = np.array(str(differenze.attrs.get("escluso", "")))
    temporanea = destinazione.with_name(destinazione.stem + ".parziale.npz")
    np.savez_compressed(
        temporanea,
        variabili=np.array(variabili),
        ore=np.array(ORE, dtype=np.int64),
        mesi=np.arange(1, MESI + 1, dtype=np.int64),
        scarto=scarto,
        conteggi=conteggi,
        ripiego=ripiego,
        minimo=np.int64(args.minimo),
        store=np.array(store.name),
        escluso=escluso,
        creato=np.array(date.today().isoformat()),
    )
    temporanea.replace(destinazione)
    correzione = CorrezioneMensileIfs(destinazione, variabili, scarto.shape[-2:])
    riga, colonna = CELLA_PDI
    t2m = variabili.index("t2m")
    print(f"{destinazione}: {destinazione.stat().st_size / 2**20:.0f} MiB")
    print("t2m, scarto IFS - ERA5 alle 06 UTC per mese, media del dominio / cella di PDI:")
    for mese in range(MESI):
        campo = scarto[t2m, mese, ORE.index(6)]
        print(f"  {mese + 1:2d}: {campo.mean():+.3f} / {campo[riga, colonna]:+.3f} C")
    pdi = correzione.correzione("t2m", datetime(2026, 2, 15, 6))[0, riga, colonna]
    print(f"correzione da sommare a t2m il 15/02 alle 06 UTC a PDI: {pdi:+.2f} C")


if __name__ == "__main__":
    main()
