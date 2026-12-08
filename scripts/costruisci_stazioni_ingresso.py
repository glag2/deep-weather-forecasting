"""Costruisce gli store delle stazioni come ingresso di H, sull'asse degli slot ERA5.

Reti con storico locale e tempo reale verificato il 10/11/2026 (ritardo misurato sulle stazioni
piu' vicine a Vigo): GeoSphere `klima-v2-1h` (~1 h), Provincia di Bolzano (10 min, dal
30/06/2021), MeteoSvizzera SwissMetNet orario (file `_h_now`, ~0,2 h), DWD orario (10 min `now`,
~1 h). Dal 14/11 anche ARPAV: archivio orario pubblicato (~8 giorni di ritardo) piu' l'archivio
dell'API dei dati in diretta (~20 min, `dwf.data.arpav_tempo_reale`); per decisione dell'autore la
verifica al punto di P confronta la previsione con le osservazioni successive, che il modello non
ha visto. Meteotrentino resta solo per la verifica (storico delle stazioni non scaricabile senza
chiave).

Scrive `datasets/stazioni_ingresso_una_6h.zarr`, con l'asse `slot` dello store ERA5 della config,
e lo store recente con lo stesso nome e `_recente` (`store_recente`), dagli slot dopo la fine
dello store ERA5 all'ultimo dato locale, con le stesse celle (`dwf.data.stazioni_ingresso`). Ogni
variabile di una cella viene dalla stazione piu' vicina alla quota della cella fra quelle con un
dato negli ultimi `GIORNI_ATTIVITA` giorni della propria rete. Lo store recente lo allunga poi
`scripts/aggiorna_stazioni_ingresso.py`.

Uso:
    python -u scripts/costruisci_stazioni_ingresso.py --config configs/h_6h_5g_finale.yaml [--punti]
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.stazioni_ingresso import (
    PASSO_SLOT,
    assegna_celle,
    scrivi_store,
    scrivi_store_punti,
    store_recente,
    una_per_cella,
    valori_alle_celle,
    valori_alle_stazioni,
    variabili_attive,
)
from dwf.data.topography import quota_in_metri
from dwf.osservazioni import (
    leggi_arpav,
    leggi_bolzano,
    leggi_dwd,
    leggi_geosphere,
    leggi_meteoswiss,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RADICE_STAZIONI = PROJECT_ROOT / "datasets" / "stazioni"
STORE_STORICO = PROJECT_ROOT / "datasets" / "stazioni_ingresso_una_6h.zarr"
STORE_PUNTI = PROJECT_ROOT / "datasets" / "stazioni_punti_6h.zarr"
# Una stazione chiusa non arriva piu' in esercizio: sceglierla lascerebbe la cella vuota.
GIORNI_ATTIVITA = 30
# Decisione dell'autore (14/11): le stazioni DWD di sola pioggia (1.025) solo entro 400 km da Vigo.
DWD_SOLO_PIOGGIA_KM = 400.0
# Rete -> (lettore, sottocartella sotto datasets/stazioni).
RETI = {
    "geosphere": (leggi_geosphere, "geosphere"),
    "bolzano": (leggi_bolzano, "bolzano"),
    "meteoswiss": (leggi_meteoswiss, "meteoswiss/ogd-smn"),
    "dwd": (partial(leggi_dwd, solo_pioggia_entro_km=DWD_SOLO_PIOGGIA_KM), "dwd"),
    "arpav": (leggi_arpav, "arpav"),
}


def leggi_reti(radice: Path, dal: pd.Timestamp) -> dict:
    """(fonte, id) -> (stazione, tabella oraria dal `dal`) per le reti d'ingresso presenti."""
    serie = {}
    for rete, (lettore, sottocartella) in RETI.items():
        cartella = radice / sottocartella
        letti = lettore(cartella)
        # float32: con tutte le reti (~1.500 stazioni orarie dal 2002) in float64 sono ~6 GB.
        serie.update(
            {
                (stazione.fonte, stazione.id): (stazione, tabella.loc[dal:].astype(np.float32))
                for stazione, tabella in letti.items()
            }
        )
        print(f"{rete}: {len(letti)} stazioni lette da {cartella}", flush=True)
        del letti
    return serie


def slot_recenti(dopo: datetime, ultimo_dato: datetime) -> list[datetime]:
    """Slot a 6 ore dopo `dopo` fino all'ultimo slot non successivo a `ultimo_dato`."""
    istanti = []
    istante = dopo + PASSO_SLOT
    while istante <= ultimo_dato:
        istanti.append(istante)
        istante += PASSO_SLOT
    return istanti


def copertura(valori: np.ndarray, tempi: pd.DatetimeIndex) -> str:
    """Quota di slot con almeno una cella valida, per anno."""
    presenti = np.isfinite(valori).any(axis=1)
    anni = pd.Series(presenti, index=tempi).groupby(tempi.year).mean()
    return " ".join(f"{anno}:{quota:.0%}" for anno, quota in anni.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, required=True, help="config con lo store ERA5 e i campi statici"
    )
    parser.add_argument("--stazioni", type=Path, default=RADICE_STAZIONI)
    parser.add_argument(
        "--punti", action="store_true",
        help="store per stazione (stazioni puntuali): tutte le attive, valori alla loro quota",
    )
    parser.add_argument("--storico", type=Path, default=None)
    args = parser.parse_args()
    storico = args.storico or (STORE_PUNTI if args.punti else STORE_STORICO)
    recente = store_recente(storico)

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    with xr.open_zarr(config.zarr_path, consolidated=True, chunks=None) as era5:
        tempi = pd.DatetimeIndex(pd.to_datetime(era5["valid_time"].values))
        latitudini = np.asarray(era5["latitude"].values)
        longitudini = np.asarray(era5["longitude"].values)
    with xr.open_zarr(config.static_path, consolidated=True, chunks=None) as statici:
        quota = quota_in_metri(np.asarray(statici["z"].values))

    serie = leggi_reti(args.stazioni, tempi[0] - pd.Timedelta(days=1))
    tabelle = {chiave: tabella for chiave, (_, tabella) in serie.items()}
    attive = variabili_attive(tabelle, GIORNI_ATTIVITA)
    stazioni = [stazione for chiave, (stazione, _) in serie.items() if chiave in attive]
    nel_dominio = assegna_celle(stazioni, latitudini, longitudini, quota)
    celle = nel_dominio if args.punti else una_per_cella(nel_dominio, attive)
    per_rete = pd.Series([voce.fonte for voce in celle]).value_counts().to_dict()
    print(
        f"{len(serie) - len(stazioni)} stazioni senza dati negli ultimi {GIORNI_ATTIVITA} giorni "
        f"della rete; {len(nel_dominio)} attive nel dominio in "
        f"{len({voce.cella for voce in nel_dominio})} celle, tenute {len(celle)} "
        f"({'tutte, per stazione' if args.punti else 'una per cella e variabile'}); "
        f"per rete {per_rete}",
        flush=True,
    )
    attributi = {
        "costruito": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "reti": ", ".join(RETI),
        "store_era5": config.paths.zarr_name,
        "selezione": (
            f"tutte le stazioni con un dato negli ultimi {GIORNI_ATTIVITA} giorni della rete"
            if args.punti
            else f"per cella e variabile la stazione piu' vicina alla quota della cella fra "
            f"quelle con un dato negli ultimi {GIORNI_ATTIVITA} giorni della rete"
        ),
    }
    calcola = valori_alle_stazioni if args.punti else valori_alle_celle
    scrivi = scrivi_store_punti if args.punti else scrivi_store

    istanti = list(tempi.to_pydatetime())
    valori = calcola(tabelle, celle, istanti)
    scrivi(storico, istanti, valori, celle, primo_slot=0, attributi=attributi)
    print(f"storico {storico}: {len(tempi)} slot fino a {tempi[-1]:%Y-%m-%d %H}", flush=True)
    print(f"  copertura t2m per anno: {copertura(valori['t2m'], tempi)}", flush=True)

    ultimo_dato = max(
        tabella.dropna(how="all").index.max() for tabella in tabelle.values() if not tabella.empty
    )
    recenti = slot_recenti(tempi[-1].to_pydatetime(), ultimo_dato.to_pydatetime())
    valori_recenti = calcola(tabelle, celle, recenti)
    scrivi(recente, recenti, valori_recenti, celle, primo_slot=len(tempi), attributi=attributi)
    print(
        f"recente {recente}: {len(recenti)} slot "
        f"({recenti[0]:%Y-%m-%d %H} - {recenti[-1]:%Y-%m-%d %H}), ultimo dato locale {ultimo_dato}",
        flush=True,
    )


if __name__ == "__main__":
    with registra_esecuzione("costruisci_stazioni_ingresso"):
        main()
