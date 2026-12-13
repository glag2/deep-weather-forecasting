"""Navigazione della proiezione geostazionaria SEVIRI e mappatura verso la griglia ERA5.

Il prodotto CLM e' codificato come ``space_view`` 3712x3712. Qui si ricava per ogni pixel
del disco la cella ERA5 di destinazione. La geometria e' statica: la mappa di indici va
calcolata una volta e riusata per tutti gli istanti.

Il calcolo procede a blocchi di righe. Materializzare tutti gli intermedi in float64
costerebbe qualche gigabyte, e su questa macchina significa far fallire per esaurimento di
memoria gli altri processi in corso.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Passo angolare nominale SEVIRI, da CGMS: 3 km al nadir su una distanza di 35786 km.
SEVIRI_NOMINAL_STEP_RAD = 83.84e-6


@dataclass(frozen=True)
class SpaceViewGeometry:
    """Parametri della proiezione geostazionaria, in radianti e metri."""

    nx: int
    ny: int
    x_offset: float
    y_offset: float
    x_step: float
    y_step: float
    sub_lon_rad: float
    altitude: float
    semi_major: float
    semi_minor: float
    x_sign: float
    y_sign: float

    @property
    def flattening_ratio(self) -> float:
        return (self.semi_major / self.semi_minor) ** 2


@dataclass(frozen=True)
class RegularGrid:
    """Griglia regolare lat/lon con latitudine decrescente, come ERA5."""

    north: float
    west: float
    south: float
    east: float
    step: float

    @property
    def height(self) -> int:
        return round((self.north - self.south) / self.step) + 1

    @property
    def width(self) -> int:
        return round((self.east - self.west) / self.step) + 1

    @property
    def n_cells(self) -> int:
        return self.height * self.width


def _earth_axes(keys: dict) -> tuple[float, float]:
    major = keys["scaledValueOfEarthMajorAxis"] * 10.0 ** (-keys["scaleFactorOfEarthMajorAxis"])
    minor = keys["scaledValueOfEarthMinorAxis"] * 10.0 ** (-keys["scaleFactorOfEarthMinorAxis"])
    return float(major), float(minor)


def geometry_from_grib(keys: dict, step_source: str = "nominal") -> SpaceViewGeometry:
    """Costruisce la geometria dalle chiavi GRIB.

    ``step_source`` sceglie come determinare il passo angolare:

    ``nominal``  usa il passo SEVIRI documentato, uguale sui due assi;
    ``grib``     lo ricava da ``dx``/``dy``, che pero' nei file EUMETSAT non risultano
                 invertibili in modo coerente fra i due assi.

    Quale delle due sia corretta e' una questione empirica: va decisa confrontando la
    frazione di cielo sereno su terra con la maschera terra/mare di ERA5.
    """
    major, minor = _earth_axes(keys)
    altitude = float(keys["Nr"]) / 1.0e6 * major

    if step_source == "nominal":
        x_step = y_step = SEVIRI_NOMINAL_STEP_RAD
    elif step_source == "grib":
        x_step = 2.0 * np.arcsin(major / altitude) / float(keys["dx"])
        y_step = 2.0 * np.arcsin(minor / altitude) / float(keys["dy"])
    else:
        raise ValueError(f"step_source sconosciuto: {step_source}")

    return SpaceViewGeometry(
        nx=int(keys["Nx"]),
        ny=int(keys["Ny"]),
        x_offset=float(keys["XpInGridLengths"]),
        y_offset=float(keys["YpInGridLengths"]),
        x_step=x_step,
        y_step=y_step,
        sub_lon_rad=np.deg2rad(float(keys["longitudeOfSubSatellitePointInDegrees"])),
        altitude=altitude,
        semi_major=major,
        semi_minor=minor,
        x_sign=-1.0 if int(keys["iScansNegatively"]) else 1.0,
        y_sign=-1.0 if int(keys["jScansPositively"]) else 1.0,
    )


def block_lonlat(
    geometry: SpaceViewGeometry, row_start: int, row_stop: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latitudine, longitudine geodetiche e validita' per un blocco di righe.

    Fuori dal disco la retta di vista non interseca l'ellissoide: quei pixel sono marcati
    come non validi.
    """
    columns = np.arange(geometry.nx, dtype=np.float64)
    rows = np.arange(row_start, row_stop, dtype=np.float64)
    x = geometry.x_sign * (columns - geometry.x_offset) * geometry.x_step
    y = geometry.y_sign * (rows - geometry.y_offset) * geometry.y_step

    cos_x, sin_x = np.cos(x)[None, :], np.sin(x)[None, :]
    cos_y, sin_y = np.cos(y)[:, None], np.sin(y)[:, None]

    altitude = geometry.altitude
    ratio = geometry.flattening_ratio

    denominator = cos_y**2 + ratio * sin_y**2
    discriminant = (altitude * cos_x * cos_y) ** 2 - denominator * (
        altitude**2 - geometry.semi_major**2
    )
    valid = discriminant >= 0.0

    distance = (
        altitude * cos_x * cos_y - np.sqrt(np.where(valid, discriminant, 0.0))
    ) / denominator

    s1 = altitude - distance * cos_x * cos_y
    s2 = distance * sin_x * cos_y
    s3 = -distance * sin_y
    horizontal = np.hypot(s1, s2)

    longitude = np.rad2deg(np.arctan2(s2, s1) + geometry.sub_lon_rad)
    longitude = (longitude + 180.0) % 360.0 - 180.0
    latitude = np.rad2deg(np.arctan(ratio * s3 / np.where(horizontal > 0.0, horizontal, np.nan)))

    valid &= np.isfinite(latitude) & np.isfinite(longitude)
    return latitude, longitude, valid


def build_cell_index(
    geometry: SpaceViewGeometry,
    grid: RegularGrid,
    latitude_shift: float = 0.0,
    chunk_rows: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Indice lineare della cella ERA5 per ogni pixel satellitare, calcolato a blocchi.

    Restituisce ``(indice, dentro)`` appiattiti sul disco intero. Dove ``dentro`` e' falso
    l'indice non ha significato. ``latitude_shift`` serve da controllo negativo: spostare
    la mappa deve peggiorare qualunque verifica sensata.
    """
    index = np.zeros(geometry.ny * geometry.nx, dtype=np.int32)
    inside = np.zeros(geometry.ny * geometry.nx, dtype=bool)

    for start in range(0, geometry.ny, chunk_rows):
        stop = min(start + chunk_rows, geometry.ny)
        latitude, longitude, valid = block_lonlat(geometry, start, stop)
        latitude = latitude + latitude_shift

        rows = np.rint((grid.north - latitude) / grid.step)
        columns = np.rint((longitude - grid.west) / grid.step)
        block_inside = (
            valid & (rows >= 0) & (rows < grid.height) & (columns >= 0) & (columns < grid.width)
        )
        rows = np.where(block_inside, rows, 0).astype(np.int32)
        columns = np.where(block_inside, columns, 0).astype(np.int32)

        segment = slice(start * geometry.nx, stop * geometry.nx)
        index[segment] = (rows * grid.width + columns).reshape(-1)
        inside[segment] = block_inside.reshape(-1)

    return index, inside
