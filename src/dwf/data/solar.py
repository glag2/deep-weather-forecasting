"""Geometria solare deterministica per griglie meteorologiche."""
from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

SOLAR_CONSTANT_W_M2 = 1361.0


def _solar_parameters(moment: datetime) -> tuple[datetime, float, float, float]:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("moment deve essere UTC consapevole")

    instant = moment.astimezone(UTC)
    julian_day = instant.timestamp() / 86_400.0 + 2_440_587.5
    century = (julian_day - 2_451_545.0) / 36_525.0

    mean_longitude = np.mod(
        280.46646 + century * (36_000.76983 + 0.0003032 * century), 360.0
    )
    mean_anomaly = 357.52911 + century * (35_999.05029 - 0.0001537 * century)
    eccentricity = 0.016708634 - century * (0.000042037 + 0.0000001267 * century)
    anomaly_rad = np.deg2rad(mean_anomaly)
    equation_center = (
        np.sin(anomaly_rad) * (1.914602 - century * (0.004817 + 0.000014 * century))
        + np.sin(2.0 * anomaly_rad) * (0.019993 - 0.000101 * century)
        + np.sin(3.0 * anomaly_rad) * 0.000289
    )
    true_longitude = mean_longitude + equation_center
    true_anomaly = mean_anomaly + equation_center
    omega = 125.04 - 1934.136 * century
    apparent_longitude = true_longitude - 0.00569 - 0.00478 * np.sin(np.deg2rad(omega))

    mean_obliquity = 23.0 + (
        26.0 + (21.448 - century * (46.815 + century * (0.00059 - 0.001813 * century))) / 60.0
    ) / 60.0
    obliquity = mean_obliquity + 0.00256 * np.cos(np.deg2rad(omega))
    obliquity_rad = np.deg2rad(obliquity)
    declination = np.arcsin(
        np.sin(obliquity_rad) * np.sin(np.deg2rad(apparent_longitude))
    )

    y = np.tan(obliquity_rad / 2.0) ** 2
    equation_of_time = 4.0 * np.rad2deg(
        y * np.sin(2.0 * np.deg2rad(mean_longitude))
        - 2.0 * eccentricity * np.sin(anomaly_rad)
        + 4.0 * eccentricity * y * np.sin(anomaly_rad) * np.cos(2.0 * np.deg2rad(mean_longitude))
        - 0.5 * y**2 * np.sin(4.0 * np.deg2rad(mean_longitude))
        - 1.25 * eccentricity**2 * np.sin(2.0 * anomaly_rad)
    )

    radius_vector = (
        1.000001018 * (1.0 - eccentricity**2)
        / (1.0 + eccentricity * np.cos(np.deg2rad(true_anomaly)))
    )
    return instant, float(declination), float(equation_of_time), float(radius_vector)


def solar_geometry(
    moment: datetime, latitudes: np.ndarray, longitudes: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Restituisce declinazione, coseno dello zenith e insolazione TOA."""
    instant, declination, equation_of_time, radius_vector = _solar_parameters(moment)
    hour = instant.hour + instant.minute / 60.0 + (
        instant.second + instant.microsecond / 1_000_000.0
    ) / 3_600.0
    latitude = np.deg2rad(np.asarray(latitudes, dtype=np.float64)).reshape(-1, 1)
    longitude = np.asarray(longitudes, dtype=np.float64).reshape(1, -1)
    solar_minutes = np.mod(hour * 60.0 + equation_of_time + 4.0 * longitude, 1_440.0)
    hour_angle = np.deg2rad(solar_minutes / 4.0 - 180.0)
    cos_zenith = (
        np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle)
    )
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    toa = SOLAR_CONSTANT_W_M2 / radius_vector**2 * np.maximum(cos_zenith, 0.0)
    return float(declination), cos_zenith.astype(np.float32), toa.astype(np.float32)


def sun_direction(
    moment: datetime, latitudes: np.ndarray, longitudes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Componenti est, nord e zenit del vettore unitario verso il Sole."""
    instant, declination, equation_of_time, _ = _solar_parameters(moment)
    latitude = np.deg2rad(np.asarray(latitudes, dtype=np.float64))[:, None]
    longitude = np.asarray(longitudes, dtype=np.float64)[None, :]
    hour = instant.hour + instant.minute / 60.0 + (
        instant.second + instant.microsecond / 1_000_000.0
    ) / 3_600.0
    solar_minutes = np.mod(hour * 60.0 + equation_of_time + 4.0 * longitude, 1_440.0)
    angle = np.deg2rad(solar_minutes / 4.0 - 180.0)
    east = -np.cos(declination) * np.sin(angle)
    north = np.cos(latitude) * np.sin(declination) - (
        np.sin(latitude) * np.cos(declination) * np.cos(angle)
    )
    up = np.sin(latitude) * np.sin(declination) + (
        np.cos(latitude) * np.cos(declination) * np.cos(angle)
    )
    return tuple(
        np.broadcast_to(component, up.shape).astype(np.float32)
        for component in (east, north, up)
    )


def daylight_fraction(moment: datetime, latitudes: np.ndarray) -> np.ndarray:
    """Frazione astronomica del giorno con il Sole sopra l'orizzonte per latitudine."""
    _, declination, _, _ = _solar_parameters(moment)
    latitude = np.deg2rad(np.asarray(latitudes, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_hour_angle = -np.tan(latitude) * np.tan(declination)
    return (np.arccos(np.clip(cos_hour_angle, -1.0, 1.0)) / np.pi).astype(np.float32)


__all__ = ["SOLAR_CONSTANT_W_M2", "daylight_fraction", "solar_geometry", "sun_direction"]
