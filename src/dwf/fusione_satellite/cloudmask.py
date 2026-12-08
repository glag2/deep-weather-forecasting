"""Lettura delle maschere nuvole SEVIRI e aggregazione sulla griglia ERA5."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

# Classi del prodotto CLM: sereno su acqua, sereno su terra, nuvola, dato assente.
CLM_CLASSES = 4
CLM_NO_DATA = 3

GEOMETRY_KEYS = (
    "Nx",
    "Ny",
    "XpInGridLengths",
    "YpInGridLengths",
    "dx",
    "dy",
    "Nr",
    "longitudeOfSubSatellitePointInDegrees",
    "iScansNegatively",
    "jScansPositively",
    "jPointsAreConsecutive",
    "scaledValueOfEarthMajorAxis",
    "scaleFactorOfEarthMajorAxis",
    "scaledValueOfEarthMinorAxis",
    "scaleFactorOfEarthMinorAxis",
    "missingValue",
)


def _grib_bytes(archive: Path) -> bytes:
    with zipfile.ZipFile(archive) as bundle:
        names = [item.filename for item in bundle.infolist() if item.filename.endswith(".grb")]
        if len(names) != 1:
            raise ValueError(f"atteso un solo GRIB in {archive}, trovati {names}")
        payload = bundle.read(names[0])
        start = payload.find(b'GRIB')
        if start < 0:
            raise ValueError('nessun messaggio GRIB in ' + str(archive))
        return payload[start:]


def read_cloud_mask(archive: Path) -> tuple[np.ndarray, dict]:
    """Classi della maschera e chiavi di geometria, da un archivio zip del Data Store.

    Il valore mancante del GRIB viene ricondotto alla classe "dato assente", cosi' a valle
    esiste una sola rappresentazione dell'assenza di osservazione.
    """
    import eccodes

    message = _grib_bytes(archive)
    handle = eccodes.codes_new_from_message(message)
    try:
        keys = {}
        for name in GEOMETRY_KEYS:
            if eccodes.codes_is_defined(handle, name):
                keys[name] = eccodes.codes_get(handle, name)
        if int(keys.get("jPointsAreConsecutive", 0)):
            raise ValueError("atteso ordinamento per righe, jPointsAreConsecutive e' attivo")
        values = eccodes.codes_get_values(handle)
    finally:
        eccodes.codes_release(handle)

    missing = float(keys.get("missingValue", 9999))
    classes = np.where(np.isclose(values, missing), CLM_NO_DATA, values)
    classes = np.clip(np.rint(classes), 0, CLM_CLASSES - 1).astype(np.uint8)
    return classes.reshape(int(keys["Ny"]), int(keys["Nx"])), keys


def aggregate_fractions(
    classes: np.ndarray,
    cell_index: np.ndarray,
    inside: np.ndarray,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Frazione di ogni classe dentro ogni cella ERA5, piu' il numero di pixel contribuenti.

    Aggregare invece di campionare il pixel piu' vicino e' l'unica scelta sensata: una
    cella ERA5 a 0.25 gradi contiene decine di pixel SEVIRI, e la frazione nuvolosa e'
    esattamente cio' che si confronta con ``tcc``.
    """
    selected_cells = cell_index[inside].astype(np.int64)
    selected_classes = classes[inside].astype(np.int64)

    codes = selected_cells * CLM_CLASSES + selected_classes
    counts = np.bincount(codes, minlength=n_cells * CLM_CLASSES).reshape(n_cells, CLM_CLASSES)

    total = counts.sum(axis=1)
    fractions = np.zeros((n_cells, CLM_CLASSES), dtype=np.float32)
    nonempty = total > 0
    fractions[nonempty] = counts[nonempty] / total[nonempty, None]
    return fractions, total.astype(np.int32)


def observed_fraction(fractions: np.ndarray) -> np.ndarray:
    """Quota di pixel con osservazione utile, cioe' non classificati come dato assente."""
    return 1.0 - fractions[..., CLM_NO_DATA]
