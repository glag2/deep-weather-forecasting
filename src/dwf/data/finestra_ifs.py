"""Finestra di ingresso operativa dalle analisi IFS archiviate (step 0), letta in memoria.

Unisce i manifest dell'archivio storico e di quello operativo, trova l'ultima sequenza
completa di analisi a 6 ore e le decodifica sul reticolo di H. `LettoreFinestra` espone la
stessa interfaccia del lettore Zarr usata da `dwf.predict.predict_window`.

Uso:
    analisi = analisi_disponibili([archivio_storico, archivio_operativo])
    istanti = ultima_finestra(analisi, 21)
    lettore = LettoreFinestra.da_analisi(analisi, istanti, variabili, statici, lat, lon)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from dwf.data.archivio_ifs import decodifica_analisi, grib_archiviato
from dwf.data.features import to_working_units

ORE_PER_SLOT = 6


class FinestraIncompleta(RuntimeError):
    """Mancano analisi o campi per costruire la finestra di ingresso."""


def analisi_disponibili(
    archivi: Sequence[Path], campi: Sequence[str] = ()
) -> dict[datetime, Path]:
    """GRIB di analisi (step 0, campi completi) per istante; gli archivi dopo hanno priorita'.

    Con `campi` (es. quelli in quota) solo le voci che li hanno tutti fra i `selected_fields`.
    """
    disponibili: dict[datetime, Path] = {}
    for archivio in archivi:
        manifest = archivio / "manifest.json"
        if not manifest.exists():
            continue
        voci = json.loads(manifest.read_text(encoding="utf-8"))
        for voce in voci.values():
            if int(voce.get("step_hours", -1)) != 0 or voce.get("analysis_fields_missing"):
                continue
            if not set(campi) <= set(voce.get("selected_fields", ())):
                continue
            istante = datetime.fromisoformat(str(voce["date"])) + timedelta(hours=int(voce["hour"]))
            percorso = grib_archiviato(archivio, str(voce["grib"]))
            if percorso.is_file():
                disponibili[istante] = percorso
    return dict(sorted(disponibili.items()))


def ultima_finestra(disponibili: dict[datetime, Path], n_slot: int) -> list[datetime]:
    """Gli `n_slot` istanti consecutivi a 6 ore che finiscono all'analisi piu' recente possibile."""
    for ultimo in sorted(disponibili, reverse=True):
        istanti = [ultimo - timedelta(hours=ORE_PER_SLOT * passo) for passo in range(n_slot)]
        if all(istante in disponibili for istante in istanti):
            return istanti[::-1]
    raise FinestraIncompleta(f"Nessuna sequenza di {n_slot} analisi consecutive a 6 ore")


class LettoreFinestra:
    """Finestra unica in memoria con l'interfaccia di `ZarrWindowReader` usata in previsione."""

    def __init__(
        self,
        campi: dict[str, np.ndarray],
        istanti: list[datetime],
        statici: dict[str, np.ndarray],
        latitudini: np.ndarray,
        longitudini: np.ndarray,
    ) -> None:
        self._campi = campi
        self._istanti = istanti
        self.static = statici
        self.latitudes = latitudini
        self.longitudes = longitudini
        self.n_slots = len(istanti)

    @classmethod
    def da_analisi(
        cls,
        disponibili: dict[datetime, Path],
        istanti: list[datetime],
        variabili: Sequence[str],
        statici: dict[str, np.ndarray],
        latitudini: np.ndarray,
        longitudini: np.ndarray,
        escluse_dagli_ingressi: Sequence[str] = (),
        aggiunti: dict[str, np.ndarray] | None = None,
    ) -> LettoreFinestra:
        """Le variabili escluse dagli ingressi (es. `tp`/`sf`, assenti nelle analisi) valgono 0:
        il lettore deve fornirle, ma nessun canale le usa. `aggiunti` porta campi gia' pronti
        sugli stessi istanti, come la pioggia IMERG."""
        pile: dict[str, list[np.ndarray]] = {nome: [] for nome in variabili}
        for istante in istanti:
            campi = decodifica_analisi(
                disponibili[istante], latitudini, longitudini, np.datetime64(istante, "ns")
            )
            for nome in escluse_dagli_ingressi:
                campi.setdefault(nome, np.zeros((latitudini.size, longitudini.size)))
            mancanti = [nome for nome in variabili if nome not in campi]
            if mancanti:
                raise FinestraIncompleta(f"{istante:%Y-%m-%d %H} UTC: mancano {mancanti}")
            for nome in variabili:
                # Come il lettore Zarr: le temperature passano da kelvin a gradi Celsius.
                pile[nome].append(to_working_units(nome, np.asarray(campi[nome], dtype=np.float32)))
        campi = {nome: np.stack(valori) for nome, valori in pile.items()}
        campi.update(aggiunti or {})
        return cls(
            campi,
            istanti,
            statici,
            latitudini,
            longitudini,
        )

    def valid_time(self, indice: int) -> datetime:
        return self._istanti[indice]

    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        if start < 0 or start + length > self.n_slots:
            raise FinestraIncompleta(f"Finestra {start}+{length} fuori dai {self.n_slots} slot")
        return {nome: valori[start : start + length] for nome, valori in self._campi.items()}


class LettoreCorretto:
    """Avvolge un lettore e sottrae lo scarto medio IFS - ERA5 per variabile, ora UTC e cella.

    Lo scarto viene da `scripts/stima_correzione_ifs.py`; le variabili senza scarto restano
    invariate. Gli altri attributi passano al lettore avvolto.
    """

    def __init__(self, lettore, archivio: Path) -> None:
        self._lettore = lettore
        dati = np.load(archivio)
        self._ore = [int(ora) for ora in dati["ore"]]
        self._scarti = {
            str(nome): dati["scarto"][posizione] for posizione, nome in enumerate(dati["variabili"])
        }

    def __getattr__(self, nome: str):
        return getattr(self._lettore, nome)

    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        finestra = self._lettore.read_window(start, length)
        indici = [
            self._ore.index(self._lettore.valid_time(start + passo).hour) for passo in range(length)
        ]
        return {
            nome: (valori - self._scarti[nome][indici] if nome in self._scarti else valori)
            for nome, valori in finestra.items()
        }


def imerg_per_istanti(store: Path, istanti: Sequence[datetime]) -> np.ndarray:
    """`tp_imerg` agli istanti dati; NaN dove lo store non arriva o il dato manca."""
    import pandas as pd
    import xarray as xr

    with xr.open_zarr(store, consolidated=True, chunks=None) as dati:
        tempi = pd.to_datetime(dati.time.values).to_pydatetime()
        posizioni = {tempo: indice for indice, tempo in enumerate(tempi)}
        forma = (dati.sizes["latitude"], dati.sizes["longitude"])
        campi = [
            np.asarray(dati["tp_imerg"].isel(time=posizioni[istante]).values, dtype=np.float32)
            if istante in posizioni
            else np.full(forma, np.nan, dtype=np.float32)
            for istante in istanti
        ]
    return np.stack(campi)


__all__ = [
    "FinestraIncompleta",
    "LettoreCorretto",
    "LettoreFinestra",
    "analisi_disponibili",
    "imerg_per_istanti",
    "ultima_finestra",
]
