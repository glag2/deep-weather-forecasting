"""Stima il raccordo INCA v2 -> v1 sui mesi in cui GeoSphere pubblica entrambe le versioni.

Candidati per variabile, oltre a nessun raccordo: uno scarto medio v1 - v2 per cella e ora del
giorno (temperature e vento) e un fattore per cella e ora (pioggia e radiazione: rapporto delle
somme lisciate nello spazio e tirato verso 1 dove i totali sono piccoli, la pioggia con le
quattro ore insieme; vento: minimi quadrati per l'origine). Validazione incrociata a settimane
alterne: si stima sulle settimane pari e si misura sulle dispari, poi il contrario. Vince il
candidato con l'errore assoluto medio piu' basso sulle settimane tenute fuori, se migliora
quello senza raccordo di almeno il 2%; si ristima su tutto il periodo e si salva, con la tabella
della validazione, in `datasets/raccordo_inca_v2_v1.npz` (`dwf.data.inca`).

Il periodo comune copre solo autunno e inizio inverno: un raccordo che dipende dalla stagione
(per esempio dalle inversioni) non si puo' verificare su altri mesi.

Uso:
    python scripts/stima_raccordo_inca.py
    python scripts/stima_raccordo_inca.py --v1 <store v1> --a 2026-12-15 --uscita <prova>.npz
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter

from dwf.data.inca import (
    ORE_RACCORDO,
    VARIABILI_INCA,
    RaccordoInca,
    applica_metodo,
    salva_raccordo,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_V1 = PROJECT_ROOT / "datasets" / "inca_vigo_6h.zarr"
STORE_V2 = PROJECT_ROOT / "datasets" / "inca_v2_vigo_6h.zarr"
USCITA = PROJECT_ROOT / "datasets" / "raccordo_inca_v2_v1.npz"
INIZIO_V2 = "2026-10-01"
CANDIDATI = {
    "t2m": ("scarto",),
    "td2m": ("scarto",),
    "u10": ("scarto", "fattore"),
    "v10": ("scarto", "fattore"),
    "tp6": ("fattore",),
    "gl": ("fattore",),
}
# Le differenze di pioggia fra versioni vengono da radar e pluviometri, non dall'ora del giorno:
# stimarle per ora toglierebbe tre quarti dei casi a ogni fattore.
ORE_INSIEME = {"tp6"}
# Componenti del vento, con segno: il fattore e' quello dei minimi quadrati per l'origine.
CON_SEGNO = {"u10", "v10"}
MIGLIORAMENTO_MINIMO = 0.02
SIGMA_CELLE = 3.0
# Frazione del totale medio del riquadro sommata a numeratore e denominatore del fattore.
PESO_A_PRIORI = 0.1
VIGO_Y_X = (289_000, 334_000)


def carica_coppie(
    store_v1: Path, store_v2: Path, da: str, a: str | None
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Istanti comuni e, per variabile, i campi v1 e v2 negli slot pieni in entrambe."""
    with (
        xr.open_zarr(store_v1, consolidated=True) as v1,
        xr.open_zarr(store_v2, consolidated=True) as v2,
    ):
        if not (
            np.array_equal(v1["y"].values, v2["y"].values)
            and np.array_equal(v1["x"].values, v2["x"].values)
        ):
            raise SystemExit("I due store INCA hanno riquadri diversi")
        tempi = v1["valid_time"].values
        dentro = tempi >= np.datetime64(da)
        if a is not None:
            dentro &= tempi <= np.datetime64(a)
        slot = v1["slot"].values[dentro]
        slot = slot[slot < v2.sizes["slot"]]
        tempi = v1["valid_time"].sel(slot=slot).values
        coppie = {}
        pieni = np.ones(len(slot), dtype=bool)
        for nome in VARIABILI_INCA:
            a1 = v1[nome].sel(slot=slot).values.astype(np.float64)
            a2 = v2[nome].sel(slot=slot).values.astype(np.float64)
            pieni &= np.isfinite(a1).all(axis=(1, 2)) & np.isfinite(a2).all(axis=(1, 2))
            coppie[nome] = (a1, a2)
        y, x = v1["y"].values, v1["x"].values
    if not pieni.any():
        raise SystemExit(f"Nessuno slot pieno in entrambi gli store dal {da}")
    return tempi[pieni], {n: (a1[pieni], a2[pieni]) for n, (a1, a2) in coppie.items()}, y, x


def ore_di(tempi: np.ndarray) -> np.ndarray:
    return tempi.astype("datetime64[h]").astype(np.int64) % 24


def settimane_alterne(tempi: np.ndarray) -> np.ndarray:
    """0 o 1 per slot, alternando ogni 7 giorni dal primo giorno."""
    giorni = (tempi.astype("datetime64[D]") - tempi.astype("datetime64[D]").min()).astype(int)
    return (giorni // 7) % 2


def stima_scarto(v1: np.ndarray, v2: np.ndarray, ore: np.ndarray) -> np.ndarray:
    # Non lisciato: gli scarti fra versioni seguono il terreno cella per cella (lisciarli a 3 km
    # peggiorava t2m e u10 sulle settimane tenute fuori).
    return np.stack([(v1[ore == ora] - v2[ore == ora]).mean(axis=0) for ora in ORE_RACCORDO])


def stima_fattore(
    v1: np.ndarray, v2: np.ndarray, ore: np.ndarray, *, ore_insieme: bool, con_segno: bool = False
) -> np.ndarray:
    """Fattore v1/v2 per cella e ora, tirato verso 1 dove i totali sono piccoli.

    Per variabili non negative e' il rapporto delle somme lisciate nello spazio; per quelle con
    segno (vento) somma(v1 v2) / somma(v2^2), non lisciato come lo scarto.
    """
    gruppi = [ORE_RACCORDO] if ore_insieme else [(ora,) for ora in ORE_RACCORDO]
    fattori = np.ones((len(ORE_RACCORDO), *v1.shape[1:]))
    for gruppo in gruppi:
        scelti = np.isin(ore, gruppo)
        if con_segno:
            somma1 = (v1[scelti] * v2[scelti]).sum(axis=0)
            somma2 = (v2[scelti] ** 2).sum(axis=0)
        else:
            somma1 = gaussian_filter(v1[scelti].sum(axis=0), SIGMA_CELLE, mode="nearest")
            somma2 = gaussian_filter(v2[scelti].sum(axis=0), SIGMA_CELLE, mode="nearest")
        a_priori = PESO_A_PRIORI * somma2.mean()
        if a_priori <= 0.0:
            continue
        for ora in gruppo:
            fattori[ORE_RACCORDO.index(ora)] = np.clip(
                (somma1 + a_priori) / (somma2 + a_priori), 0.0, None
            )
    return fattori


def stima(metodo: str, nome: str, v1: np.ndarray, v2: np.ndarray, ore: np.ndarray) -> np.ndarray:
    if metodo == "scarto":
        return stima_scarto(v1, v2, ore)
    return stima_fattore(v1, v2, ore, ore_insieme=nome in ORE_INSIEME, con_segno=nome in CON_SEGNO)


def misure(stimato: np.ndarray, v1: np.ndarray, vigo: tuple[int, int]) -> dict[str, float]:
    errore = stimato - v1
    valori = {
        "mae": float(np.abs(errore).mean()),
        "bias": float(errore.mean()),
        "rmse": float(np.sqrt((errore**2).mean())),
        "mae_vigo": float(np.abs(errore[:, vigo[0], vigo[1]]).mean()),
    }
    if (v1 >= 0).all() and v1.mean() > 0:
        valori["rapporto_medie"] = float(stimato.mean() / v1.mean())
    return valori


def valida(
    nome: str,
    v1: np.ndarray,
    v2: np.ndarray,
    ore: np.ndarray,
    pieghe: np.ndarray,
    vigo: tuple[int, int],
) -> dict[str, dict[str, float]]:
    """Misure sulle settimane tenute fuori, per nessun raccordo e per ogni candidato."""
    risultati = {"nessuno": misure(v2, v1, vigo)}
    for metodo in CANDIDATI[nome]:
        stimati = np.empty_like(v2)
        for piega in (0, 1):
            dentro, fuori = pieghe != piega, pieghe == piega
            parametri = stima(metodo, nome, v1[dentro], v2[dentro], ore[dentro])
            stimati[fuori] = applica_metodo(metodo, parametri, v2[fuori], ore[fuori].tolist())
        risultati[metodo] = misure(stimati, v1, vigo)
    return risultati


def scegli(risultati: dict[str, dict[str, float]]) -> str:
    """Il candidato con l'errore piu' basso, se batte di almeno il 2% nessun raccordo."""
    candidato = min(
        (metodo for metodo in risultati if metodo != "nessuno"),
        key=lambda metodo: risultati[metodo]["mae"],
    )
    soglia = (1.0 - MIGLIORAMENTO_MINIMO) * risultati["nessuno"]["mae"]
    return candidato if risultati[candidato]["mae"] <= soglia else "nessuno"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v1", type=Path, default=STORE_V1)
    parser.add_argument("--v2", type=Path, default=STORE_V2)
    parser.add_argument("--da", default=INIZIO_V2, help="primo istante, AAAA-MM-GG")
    parser.add_argument("--a", default=None, help="ultimo istante, AAAA-MM-GG[THH]")
    parser.add_argument("--uscita", type=Path, default=USCITA)
    args = parser.parse_args()

    tempi, coppie, y, x = carica_coppie(args.v1, args.v2, args.da, args.a)
    ore = ore_di(tempi)
    pieghe = settimane_alterne(tempi)
    vigo = (int(np.flatnonzero(y == VIGO_Y_X[0])[0]), int(np.flatnonzero(x == VIGO_Y_X[1])[0]))
    print(
        f"{len(tempi)} slot comuni pieni, {str(tempi[0])[:13]} -> {str(tempi[-1])[:13]}; "
        f"settimane {np.bincount(pieghe).tolist()} slot per piega"
    )
    metodi, parametri, validazione = {}, {}, {}
    for nome in VARIABILI_INCA:
        v1, v2 = coppie[nome]
        validazione[nome] = valida(nome, v1, v2, ore, pieghe, vigo)
        metodi[nome] = scegli(validazione[nome])
        if metodi[nome] != "nessuno":
            parametri[nome] = stima(metodi[nome], nome, v1, v2, ore).astype(np.float32)
        for metodo, valori in validazione[nome].items():
            rapporto = valori.get("rapporto_medie")
            print(
                f"{nome:5s} {metodo:8s} MAE {valori['mae']:.3f} (Vigo {valori['mae_vigo']:.3f}) "
                f"bias {valori['bias']:+.3f} RMSE {valori['rmse']:.3f}"
                f"{'' if rapporto is None else f' medie/v1 {rapporto:.3f}'}"
                f"{'  <- scelto' if metodo == metodi[nome] else ''}"
            )
    raccordo = RaccordoInca(
        metodi=metodi,
        parametri=parametri,
        y=y,
        x=x,
        descrizione={
            "stimato_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "periodo": [str(tempi[0])[:13], str(tempi[-1])[:13]],
            "slot": len(tempi),
            "store_v1": str(args.v1),
            "store_v2": str(args.v2),
            "regola": f"MAE a settimane alterne, miglioramento minimo {MIGLIORAMENTO_MINIMO:.0%}",
            "sigma_celle": SIGMA_CELLE,
            "peso_a_priori": PESO_A_PRIORI,
            "validazione": validazione,
        },
    )
    impronta = salva_raccordo(raccordo, args.uscita)
    print(f"raccordo in {args.uscita} (sha256 {impronta[:12]}): {metodi}")


if __name__ == "__main__":
    main()
