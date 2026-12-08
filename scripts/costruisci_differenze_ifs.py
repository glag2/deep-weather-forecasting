"""Salva le differenze IFS - ERA5 di t2m, u10, v10 per l'aumento dei dati della prova B.

Per ogni istante con analisi IFS e campo ERA5, fuori dal blocco di validazione del fold con
`split.gap_slots` slot di distacco per parte (come gli ingressi IFS di F0), salva l'analisi
IFS corretta con lo scarto medio A1, letta come in valutazione (`LettoreIngressiIfs`), meno
ERA5. Tiene solo gli istanti con valori finiti ovunque e ricrea lo store da zero; il segno
`VARIABILE_SCRITTO` si scrive per ultimo, cosi' `LettoreDifferenzeIfs` rifiuta uno store
rimasto a meta'.

Uso:
    python scripts/costruisci_differenze_ifs.py --config configs/h_6h_prova_sat_aum40.yaml
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.dataset import ZarrWindowReader, holdout_mask, split_bounds, usable_mask
from dwf.data.ingressi_ifs import (
    PASSO_ORE,
    VARIABILE_SCRITTO,
    VARIABILI_DIFFERENZE,
    IngressiIfsError,
    LettoreDifferenzeIfs,
    LettoreIngressiIfs,
)
from dwf.persistence import rimuovi_cartella

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIMENSIONI = ("istante", "latitude", "longitude")
# Passo di ~0,01 oltre 8 K o 8 m/s, ben sotto gli errori da simulare, e meta' dello spazio.
TIPO = np.float16


def slot_candidati(
    config: Config, fold: int, base: ZarrWindowReader
) -> tuple[list[int], tuple[datetime, datetime]]:
    """Slot ERA5 utilizzabili con un'analisi IFS fuori dal periodo escluso, e quel periodo."""
    confini = split_bounds(config, fold, "val")
    if confini is None:
        raise SystemExit(f"Il fold {fold} non ha un blocco di validazione")
    distacco = config.split.gap_slots
    primo = max(confini[0] - distacco, 0)
    ultimo = min(confini[1] + distacco, base.n_slots) - 1
    utilizzabili = usable_mask(config)
    riservati = holdout_mask(config)
    if utilizzabili.size != base.n_slots:
        raise SystemExit(f"Catalogo di {utilizzabili.size} slot, store ERA5 di {base.n_slots}")
    with xr.open_zarr(config.ifs_store_path, consolidated=True, chunks=None) as ifs:
        tempi_ifs = pd.to_datetime(ifs.valid_time.values).to_pydatetime()
    posizioni = {base.valid_time(slot): slot for slot in range(base.n_slots)}
    candidati = []
    for istante in tempi_ifs:
        slot = posizioni.get(istante)
        if slot is None or not utilizzabili[slot] or primo <= slot <= ultimo:
            continue
        if riservati is None or not riservati[slot]:
            candidati.append(slot)
    return sorted(candidati), (base.valid_time(primo), base.valid_time(ultimo))


def differenze(
    lettore: LettoreIngressiIfs, base: ZarrWindowReader, slot: int
) -> dict[str, np.ndarray] | None:
    """IFS corretta meno ERA5 allo slot, o None se un campo non e' finito ovunque."""
    try:
        con_ifs = lettore.read_window(slot, 1)
    except IngressiIfsError:
        return None
    era5 = base.read_window(slot, 1)
    valori = {nome: con_ifs[nome][0] - era5[nome][0] for nome in VARIABILI_DIFFERENZE}
    return valori if all(np.isfinite(campo).all() for campo in valori.values()) else None


def periodi(tempi: list[datetime]) -> list[tuple[datetime, datetime, int]]:
    """Tratti di istanti consecutivi: primo, ultimo e quanti."""
    passo = timedelta(hours=PASSO_ORE)
    tratti: list[tuple[datetime, datetime, int]] = []
    for tempo in tempi:
        if tratti and tempo - tratti[-1][1] == passo:
            primo, _, quanti = tratti[-1]
            tratti[-1] = (primo, tempo, quanti + 1)
        else:
            tratti.append((tempo, tempo, 1))
    return tratti


def inizializza_store(
    destinazione: Path,
    config: Config,
    base: ZarrWindowReader,
    tenuti: list[int],
    escluso: str,
) -> None:
    """Store vuoto con l'asse definitivo; i chunk non scritti restano assenti dal disco."""
    if destinazione.exists():
        rimuovi_cartella(destinazione)
    altezza, larghezza = base.shape
    vuoto = da.zeros((len(tenuti), altezza, larghezza), dtype=TIPO, chunks=(1, altezza, larghezza))
    correzione = config.ifs_correction_path
    xr.Dataset(
        {
            **{nome: (DIMENSIONI, vuoto) for nome in VARIABILI_DIFFERENZE},
            VARIABILE_SCRITTO: (("istante",), da.zeros(len(tenuti), dtype=np.uint8)),
        },
        coords={
            "valid_time": (
                "istante", np.array([base.valid_time(slot) for slot in tenuti], "datetime64[ns]")
            ),
            "slot": ("istante", np.array(tenuti, dtype=np.int32)),
            "latitude": base.latitudes,
            "longitude": base.longitudes,
        },
        attrs={
            "descrizione": "analisi IFS corretta - ERA5 (K, m/s) per l'aumento della prova B",
            "store_ifs": config.ifs_store_path.name,
            "store_era5": config.zarr_path.name,
            "correzione": "nessuna" if correzione is None else correzione.name,
            "escluso": escluso,
            "creato": date.today().isoformat(),
        },
    ).to_zarr(
        destinazione,
        mode="w",
        consolidated=True,
        zarr_format=2,
        write_empty_chunks=False,
        compute=False,
    )
    # Il segno non scritto deve leggersi come assente, altrimenti non protegge da nulla.
    with xr.open_zarr(destinazione, consolidated=True, chunks=None) as appena_creato:
        if (np.asarray(appena_creato[VARIABILE_SCRITTO].values) == 1).any():
            raise SystemExit("Il segno di fine costruzione risulta scritto in uno store vuoto")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--blocco", type=int, default=32, help="istanti per scrittura")
    args = parser.parse_args()

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    destinazione = config.differenze_ifs_path
    base = ZarrWindowReader(config.zarr_path, VARIABILI_DIFFERENZE)
    lettore = LettoreIngressiIfs(
        base,
        config.ifs_store_path,
        VARIABILI_DIFFERENZE,
        ingressi=1,
        correzione=config.ifs_correction_path,
    )
    candidati, (escluso_da, escluso_a) = slot_candidati(config, args.fold, base)
    # Un primo giro solo per sapere quali istanti restano: l'asse dello store nasce definitivo.
    tenuti = [slot for slot in candidati if differenze(lettore, base, slot) is not None]
    escluso = (
        f"{escluso_da:%Y-%m-%d %H} - {escluso_a:%Y-%m-%d %H} UTC, validazione del fold "
        f"{args.fold} con {config.split.gap_slots} slot di distacco"
    )
    print(
        f"istanti IFS con ERA5 fuori da {escluso}: {len(candidati)}, "
        f"con valori finiti ovunque {len(tenuti)}",
        flush=True,
    )
    for primo, ultimo, quanti in periodi([base.valid_time(slot) for slot in tenuti]):
        print(f"  {primo:%d/%m/%Y %H} -> {ultimo:%d/%m/%Y %H} UTC: {quanti} istanti")
    if not tenuti:
        raise SystemExit("Nessun istante utilizzabile")

    inizializza_store(destinazione, config, base, tenuti, escluso)
    altezza, larghezza = base.shape
    n_ore = 24 // PASSO_ORE
    somme = np.zeros((len(VARIABILI_DIFFERENZE), n_ore))
    quadrati = np.zeros_like(somme)
    istanti_per_ora = np.zeros(n_ore, dtype=np.int64)
    for inizio in range(0, len(tenuti), args.blocco):
        pezzo = tenuti[inizio : inizio + args.blocco]
        campi = {
            nome: np.empty((len(pezzo), altezza, larghezza), dtype=TIPO)
            for nome in VARIABILI_DIFFERENZE
        }
        for posizione, slot in enumerate(pezzo):
            valori = differenze(lettore, base, slot)
            if valori is None:
                raise SystemExit(f"Lo slot {slot} non ha piu' valori finiti al secondo giro")
            ora = base.valid_time(slot).hour // PASSO_ORE
            istanti_per_ora[ora] += 1
            for indice, nome in enumerate(VARIABILI_DIFFERENZE):
                campi[nome][posizione] = valori[nome]
                salvato = campi[nome][posizione].astype(np.float64)
                somme[indice, ora] += salvato.sum()
                quadrati[indice, ora] += np.square(salvato).sum()
        xr.Dataset({nome: (DIMENSIONI, valori) for nome, valori in campi.items()}).to_zarr(
            destinazione,
            mode="r+",
            region={"istante": slice(inizio, inizio + len(pezzo))},
            consolidated=False,
        )
        print(f"  scritti {inizio + len(pezzo)} istanti di {len(tenuti)}", flush=True)
    xr.Dataset({VARIABILE_SCRITTO: (("istante",), np.ones(len(tenuti), dtype=np.uint8))}).to_zarr(
        destinazione, mode="r+", region={"istante": slice(0, len(tenuti))}, consolidated=False
    )

    print("media / deviazione standard sulle celle, per variabile e ora UTC:")
    celle = altezza * larghezza
    for indice, nome in enumerate(VARIABILI_DIFFERENZE):
        parti = []
        for ora in range(n_ore):
            valori_ora = istanti_per_ora[ora] * celle
            media = somme[indice, ora] / valori_ora
            deviazione = np.sqrt(max(quadrati[indice, ora] / valori_ora - media**2, 0.0))
            parti.append(f"{ora * PASSO_ORE:02d} {media:+.3f} / {deviazione:.3f}")
        print(f"  {nome:4s} " + "; ".join(parti))
    print(
        "istanti per ora UTC: "
        + ", ".join(f"{ora * PASSO_ORE:02d} {int(n)}" for ora, n in enumerate(istanti_per_ora))
    )
    # Riaperto come in addestramento: se manca una sequenza a qualche ora lo si sa ora.
    verifica = LettoreDifferenzeIfs(
        destinazione,
        lunghezza=config.windows.input_slots,
        forma=base.shape,
        ore=config.time.slot_hours,
    )
    print(
        f"store {destinazione}: {len(tenuti)} istanti; sequenze da {verifica.lunghezza} per "
        f"ora UTC {verifica.sequenze_per_ora}"
    )


if __name__ == "__main__":
    main()
