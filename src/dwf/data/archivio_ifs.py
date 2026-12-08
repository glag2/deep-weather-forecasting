"""Decodifica le analisi IFS archiviate nel layout spaziale ERA5/H.

Le analisi IFS sono globali a 0,25 gradi, mentre H usa la regione dichiarata in config.
Il modulo seleziona i 15 campi del contratto, converte `gh500` in geopotenziale `z500`,
riordina le longitudini e ritaglia la griglia esatta. `tp` e `sf` a step 0 sono
intenzionalmente assenti: non sono osservazioni e non devono diventare ingressi real-time.

Uso:
    campi = decodifica_analisi(path_grib, latitudini_h, longitudini_h)
"""

from __future__ import annotations

import warnings
from collections.abc import Collection
from pathlib import Path

import cfgrib
import numpy as np
import xarray as xr

from dwf.data.operational import ANALYSIS_FIELDS, EXTENSION_FIELDS, GRAVITY_M_S2

CAMPI_PRESSURE: dict[tuple[str, int], str] = {
    ("t", 500): "t500",
    ("t", 850): "t850",
    ("q", 700): "q700",
}
CAMPI_DIRETTI = {
    nome for nome in ANALYSIS_FIELDS
    if nome not in ("z500", "t500", "t850", "q700", "tp", "sf")
}
CAMPI_INGRESSO = tuple(ANALYSIS_FIELDS)
CAMPI_NON_OSSEVAZIONALI = ("tp", "sf")


class ConversioneIFSException(RuntimeError):
    """GRIB non decodificabile o incompatibile con la griglia H."""


def grib_archiviato(archivio: Path, registrato: str) -> Path:
    """Percorso di un file del manifest dentro `archivio` (layout `<data>/<ora>z/<file>`)."""
    # Il manifest puo' avere percorsi assoluti di prima di uno spostamento (C:\dev, 21/10).
    return archivio.joinpath(*Path(registrato).parts[-3:])


def _indici_griglia(
    lat_grib: np.ndarray,
    lon_grib: np.ndarray,
    lat_h: np.ndarray,
    lon_h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indici del reticolo H nel reticolo IFS e ordine delle longitudini normalizzate."""
    lat_grib = np.asarray(lat_grib, dtype=np.float64)
    lon_normalizzate = (np.asarray(lon_grib, dtype=np.float64) + 180.0) % 360.0 - 180.0
    ordine_lon = np.argsort(lon_normalizzate)
    lon_ordinate = lon_normalizzate[ordine_lon]
    lat_h = np.asarray(lat_h, dtype=np.float64)
    lon_h = np.asarray(lon_h, dtype=np.float64)
    indici_lat = np.array([int(np.argmin(np.abs(lat_grib - valore))) for valore in lat_h])
    indici_lon_ordinati = np.array(
        [int(np.argmin(np.abs(lon_ordinate - valore))) for valore in lon_h]
    )
    errore_lat = np.max(np.abs(lat_grib[indici_lat] - lat_h))
    errore_lon = np.max(np.abs(lon_ordinate[indici_lon_ordinati] - lon_h))
    if errore_lat > 1e-5 or errore_lon > 1e-5:
        raise ConversioneIFSException(
            f"Griglie non allineate ai nodi: errore lat={errore_lat}, lon={errore_lon}"
        )
    return indici_lat, ordine_lon, indici_lon_ordinati


def _ritaglia(
    campo: xr.DataArray,
    indici_lat: np.ndarray,
    ordine_lon: np.ndarray,
    indici_lon: np.ndarray,
    livello: int | None = None,
) -> np.ndarray:
    if livello is not None:
        if "isobaricInhPa" not in campo.coords:
            raise ConversioneIFSException(
                f"Coordinata del livello assente per {campo.name}, atteso {livello} hPa"
            )
        livelli = np.atleast_1d(np.asarray(campo.isobaricInhPa.values, dtype=float))
        if livello not in livelli:
            raise ConversioneIFSException(
                f"Livello {livello} hPa assente per {campo.name}: {livelli.tolist()}"
            )
        if "isobaricInhPa" in campo.dims:
            campo = campo.sel(isobaricInhPa=livello)
    campo = campo.squeeze(drop=True)
    if set(campo.dims) != {"latitude", "longitude"}:
        raise ConversioneIFSException(
            f"Dimensioni inattese per {campo.name}: {campo.dims}"
        )
    valori = np.asarray(campo.transpose("latitude", "longitude").values, dtype=np.float32)
    return valori[np.ix_(indici_lat, ordine_lon[indici_lon])]


def estrai_campi_gruppi(
    gruppi: list[xr.Dataset],
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    istante_atteso: np.datetime64 | None = None,
    *,
    facoltativi: Collection[str] = (),
) -> dict[str, np.ndarray]:
    """Mappa gli ipercubi cfgrib ai canali e verifica tempo, livello, griglia e finitezza.

    I campi in `facoltativi` possono mancare: Open Data non pubblicava `tcc` e `sd` prima del
    20/11/2025, ne' `2d` prima di fine 2024.
    """
    if not gruppi:
        raise ConversioneIFSException("GRIB senza gruppi decodificabili")
    campi: dict[str, np.ndarray] = {}
    for gruppo in gruppi:
        if "latitude" not in gruppo.coords or "longitude" not in gruppo.coords:
            raise ConversioneIFSException("Coordinate geografiche assenti nel GRIB")
        if istante_atteso is not None:
            if "valid_time" not in gruppo.coords or np.datetime64(
                gruppo.valid_time.values, "ns"
            ) != np.datetime64(istante_atteso, "ns"):
                raise ConversioneIFSException(
                    f"valid_time GRIB diverso da {istante_atteso}"
                )
            if (
                "step" not in gruppo.coords
                or gruppo.step.values != np.timedelta64(0, "ns")
            ):
                raise ConversioneIFSException(
                    f"Atteso step 0, trovato {gruppo.coords.get('step')}"
                )
        indici_lat, ordine_lon, indici_lon = _indici_griglia(
            gruppo.latitude.values,
            gruppo.longitude.values,
            latitudini,
            longitudini,
        )
        for nome in gruppo.data_vars:
            variabile = gruppo[nome]
            if nome in CAMPI_DIRETTI:
                campi[nome] = _ritaglia(
                    variabile, indici_lat, ordine_lon, indici_lon
                )
            elif nome in ("z", "gh"):
                valore = _ritaglia(
                    variabile, indici_lat, ordine_lon, indici_lon, livello=500
                )
                geopotenziale = valore * (GRAVITY_M_S2 if nome == "gh" else 1.0)
                if "z500" in campi and nome == "gh":
                    continue
                campi["z500"] = geopotenziale
            elif nome in ("t", "q"):
                for (parametro, livello), short_name in CAMPI_PRESSURE.items():
                    if parametro == nome:
                        livelli = np.atleast_1d(
                            np.asarray(variabile.coords.get("isobaricInhPa", []).values)
                        ) if "isobaricInhPa" in variabile.coords else np.array([])
                        if livello not in livelli:
                            continue
                        campi[short_name] = _ritaglia(
                            variabile,
                            indici_lat,
                            ordine_lon,
                            indici_lon,
                            livello=livello,
                        )

    mancanti = (
        set(ANALYSIS_FIELDS) - set(campi) - set(CAMPI_NON_OSSEVAZIONALI) - set(facoltativi)
    )
    if mancanti:
        raise ConversioneIFSException(
            f"Campi assenti dopo decodifica: {sorted(mancanti)}"
        )
    forma = (len(latitudini), len(longitudini))
    for nome, valori in campi.items():
        if valori.shape != forma:
            raise ConversioneIFSException(
                f"{nome} ha shape {valori.shape}, attesa {forma}"
            )
        if not np.isfinite(valori).all():
            raise ConversioneIFSException(f"{nome} contiene valori non finiti")
    return campi


def decodifica_analisi(
    percorso: Path,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    istante_atteso: np.datetime64 | None = None,
) -> dict[str, np.ndarray]:
    """Decodifica i campi IFS presenti a step 0, escludendo tp/sf non osservati."""
    if not percorso.is_file() or percorso.stat().st_size == 0:
        raise ConversioneIFSException(f"GRIB assente o vuoto: {percorso}")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib.xarray_store")
            gruppi = cfgrib.open_datasets(str(percorso), backend_kwargs={"indexpath": ""})
    except Exception as errore:
        raise ConversioneIFSException(
            f"Impossibile decodificare {percorso}: {type(errore).__name__}: {errore}"
        ) from errore

    try:
        return estrai_campi_gruppi(
            gruppi, latitudini, longitudini, istante_atteso=istante_atteso
        )
    finally:
        for gruppo in gruppi:
            gruppo.close()


# Campi in quota dell'estensione (`EXTENSION_FIELDS`), per nome cfgrib e livello in hPa.
CAMPI_QUOTA_GRIB: dict[tuple[str, int], str] = {
    (parametro, livello): nome
    for nome, (parametro, _, livello) in EXTENSION_FIELDS.items()
    if livello is not None
}


def _controlla_istante(gruppo: xr.Dataset, istante_atteso: np.datetime64 | None) -> None:
    if istante_atteso is None:
        return
    if "valid_time" not in gruppo.coords or np.datetime64(
        gruppo.valid_time.values, "ns"
    ) != np.datetime64(istante_atteso, "ns"):
        raise ConversioneIFSException(f"valid_time GRIB diverso da {istante_atteso}")
    if "step" not in gruppo.coords or gruppo.step.values != np.timedelta64(0, "ns"):
        raise ConversioneIFSException(f"Atteso step 0, trovato {gruppo.coords.get('step')}")


def estrai_campi_quota(
    gruppi: list[xr.Dataset],
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    istante_atteso: np.datetime64 | None = None,
) -> dict[str, np.ndarray]:
    """Come `estrai_campi_gruppi` per i 5 campi in quota, con gli stessi controlli."""
    if not gruppi:
        raise ConversioneIFSException("GRIB senza gruppi decodificabili")
    campi: dict[str, np.ndarray] = {}
    for gruppo in gruppi:
        if "latitude" not in gruppo.coords or "longitude" not in gruppo.coords:
            raise ConversioneIFSException("Coordinate geografiche assenti nel GRIB")
        _controlla_istante(gruppo, istante_atteso)
        indici_lat, ordine_lon, indici_lon = _indici_griglia(
            gruppo.latitude.values, gruppo.longitude.values, latitudini, longitudini
        )
        for nome in gruppo.data_vars:
            variabile = gruppo[nome]
            livelli = (
                np.atleast_1d(np.asarray(variabile.coords["isobaricInhPa"].values, dtype=float))
                if "isobaricInhPa" in variabile.coords
                else np.array([])
            )
            for (parametro, livello), canale in CAMPI_QUOTA_GRIB.items():
                if parametro != nome or livello not in livelli:
                    continue
                if canale in campi:
                    raise ConversioneIFSException(f"{canale} compare piu' volte nel GRIB")
                campi[canale] = _ritaglia(
                    variabile, indici_lat, ordine_lon, indici_lon, livello=livello
                )
    mancanti = sorted(set(EXTENSION_FIELDS) - set(campi))
    if mancanti:
        raise ConversioneIFSException(f"Campi in quota assenti dopo decodifica: {mancanti}")
    forma = (len(latitudini), len(longitudini))
    for nome, valori in campi.items():
        if valori.shape != forma:
            raise ConversioneIFSException(f"{nome} ha shape {valori.shape}, attesa {forma}")
        if not np.isfinite(valori).all():
            raise ConversioneIFSException(f"{nome} contiene valori non finiti")
    return campi


def decodifica_campi_quota(
    percorso: Path,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    istante_atteso: np.datetime64 | None = None,
) -> dict[str, np.ndarray]:
    """Decodifica un GRIB dell'archivio in quota (u/v 850-700, q850) sul reticolo di H."""
    if not percorso.is_file() or percorso.stat().st_size == 0:
        raise ConversioneIFSException(f"GRIB assente o vuoto: {percorso}")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib.xarray_store")
            gruppi = cfgrib.open_datasets(str(percorso), backend_kwargs={"indexpath": ""})
    except Exception as errore:
        raise ConversioneIFSException(
            f"Impossibile decodificare {percorso}: {type(errore).__name__}: {errore}"
        ) from errore
    try:
        return estrai_campi_quota(gruppi, latitudini, longitudini, istante_atteso=istante_atteso)
    finally:
        for gruppo in gruppi:
            gruppo.close()


__all__ = [
    "CAMPI_DIRETTI",
    "CAMPI_INGRESSO",
    "CAMPI_NON_OSSEVAZIONALI",
    "CAMPI_QUOTA_GRIB",
    "ConversioneIFSException",
    "decodifica_analisi",
    "decodifica_campi_quota",
    "estrai_campi_gruppi",
    "estrai_campi_quota",
]
