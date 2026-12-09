"""Feature fisiche derivate dal terreno e dalla geometria solare, senza nuovi dati."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from scipy.spatial import cKDTree

from dwf.data.solar import sun_direction
from dwf.data.topography import quota_in_metri

EARTH_RADIUS_KM = 6371.0088


def slope_solar_exposure(
    moment: datetime,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    geopotential: np.ndarray,
) -> np.ndarray:
    """Coseno non negativo dell'incidenza solare sul versante, senza ombre proiettate."""
    latitudes = np.asarray(latitudes, dtype=np.float64)
    longitudes = np.asarray(longitudes, dtype=np.float64)
    altitude = quota_in_metri(geopotential)
    if altitude.shape != (latitudes.size, longitudes.size) or min(altitude.shape) < 2:
        raise ValueError("La quota e gli assi devono descrivere la stessa griglia 2D")
    if np.any(np.abs(latitudes) >= 89.9):
        raise ValueError("La pendenza est/ovest non e' definita ai poli")
    if not np.isfinite(altitude).all():
        raise ValueError("Quota non finita")

    north_m = np.deg2rad(latitudes) * (EARTH_RADIUS_KM * 1000.0)
    east_radians = np.deg2rad(longitudes)
    slope_north = np.gradient(altitude, north_m, axis=0)
    slope_east = np.gradient(altitude, east_radians, axis=1) / (
        EARTH_RADIUS_KM * 1000.0 * np.cos(np.deg2rad(latitudes))[:, None]
    )
    sun_east, sun_north, sun_up = sun_direction(moment, latitudes, longitudes)
    incidence = (sun_up - slope_east * sun_east - slope_north * sun_north) / np.sqrt(
        1.0 + slope_east**2 + slope_north**2
    )
    return np.where(sun_up > 0.0, np.maximum(incidence, 0.0), 0.0).astype(np.float32)


def signed_coast_distance_km(
    land_fraction: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    lake_fraction: np.ndarray | None = None,
) -> np.ndarray:
    """Distanza approssimata alla costa marina: positiva su terra, negativa sul mare."""
    land = np.asarray(land_fraction, dtype=np.float32)
    latitudes = np.asarray(latitudes, dtype=np.float64)
    longitudes = np.asarray(longitudes, dtype=np.float64)
    if land.shape != (latitudes.size, longitudes.size) or land.ndim != 2:
        raise ValueError("La maschera terra/mare non coincide con la griglia")
    if not np.isfinite(land).all() or np.any((land < 0.0) | (land > 1.0)):
        raise ValueError("La frazione di terra deve essere finita e compresa fra 0 e 1")
    lakes = np.zeros_like(land) if lake_fraction is None else np.asarray(lake_fraction)
    if lakes.shape != land.shape or not np.isfinite(lakes).all():
        raise ValueError("La maschera lacustre non coincide con la griglia")
    sea = (land < 0.5) & (lakes < 0.5)
    if not sea.any() or sea.all():
        raise ValueError("Servono sia terra sia mare per calcolare la costa")

    latitude, longitude = np.meshgrid(np.deg2rad(latitudes), np.deg2rad(longitudes), indexing="ij")
    points = np.stack(
        (
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ),
        axis=-1,
    )
    distance = np.empty(land.shape, dtype=np.float64)
    for locations, opposite in ((~sea, sea), (sea, ~sea)):
        chord, _ = cKDTree(points[opposite]).query(points[locations], workers=1)
        distance[locations] = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0, 1))
    distance[sea] *= -1.0
    return distance.astype(np.float32)


__all__ = ["EARTH_RADIUS_KM", "signed_coast_distance_km", "slope_solar_exposure"]

