"""Contratti fisici delle feature di esposizione solare e prossimita' al mare."""

from datetime import UTC, datetime

import numpy as np
import pytest

from dwf.data.solar import daylight_fraction, solar_geometry, sun_direction
from dwf.data.surface_forcing import signed_coast_distance_km, slope_solar_exposure


def test_sun_direction_matches_the_existing_solar_geometry() -> None:
    instant = datetime(2026, 3, 20, 8, tzinfo=UTC)
    latitudes = np.array([45.0, 0.0], dtype=np.float32)
    longitudes = np.array([0.0, 15.0], dtype=np.float32)
    east, north, up = sun_direction(instant, latitudes, longitudes)
    _, zenith, _ = solar_geometry(instant, latitudes, longitudes)
    assert np.allclose(up, zenith, atol=1e-6)
    assert np.allclose(east**2 + north**2 + up**2, 1.0, atol=1e-5)


def test_flat_ground_and_night_match_the_horizontal_solar_geometry() -> None:
    latitudes = np.array([1.0, 0.0, -1.0])
    longitudes = np.array([-1.0, 0.0, 1.0])
    flat = np.zeros((3, 3), dtype=np.float32)
    for hour in (0, 12):
        instant = datetime(2026, 3, 20, hour, tzinfo=UTC)
        exposure = slope_solar_exposure(instant, latitudes, longitudes, flat)
        _, zenith, _ = solar_geometry(instant, latitudes, longitudes)
        assert np.allclose(exposure, np.maximum(zenith, 0), atol=1e-5)


def test_east_facing_slope_is_brighter_in_the_morning() -> None:
    latitudes = np.array([44.0, 45.0, 46.0])
    longitudes = np.array([-1.0, 0.0, 1.0])
    west_high = np.broadcast_to(np.array([0.0, 100_000.0, 200_000.0]), (3, 3))
    east_high = np.broadcast_to(np.array([200_000.0, 100_000.0, 0.0]), (3, 3))
    morning = datetime(2026, 3, 20, 9, tzinfo=UTC)
    assert slope_solar_exposure(morning, latitudes, longitudes, west_high)[1, 1] < (
        slope_solar_exposure(morning, latitudes, longitudes, east_high)[1, 1]
    )


def test_daylight_handles_equinox_polar_day_and_night() -> None:
    latitudes = np.array([0.0, 90.0, -90.0])
    equinox = daylight_fraction(datetime(2026, 3, 20, tzinfo=UTC), latitudes)
    summer = daylight_fraction(datetime(2026, 6, 21, tzinfo=UTC), latitudes)
    assert equinox[0] == pytest.approx(0.5, abs=0.01)
    assert summer.tolist() == pytest.approx([0.5, 1.0, 0.0], abs=0.01)


def test_coast_distance_has_land_sea_sign_and_latitude_sensitive_km() -> None:
    latitudes = np.array([60.0, 30.0, 0.0])
    longitudes = np.array([0.0, 1.0, 2.0])
    land = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0]], dtype=np.float32)
    distances = signed_coast_distance_km(land, latitudes, longitudes)
    assert distances[1, 1] > 0.0 and distances[1, 2] < 0.0
    assert distances[0, 1] < distances[2, 1]
    assert distances[2, 1] == pytest.approx(111.2, abs=1.0)


def test_lakes_are_not_coastline_and_fractional_land_is_classified_at_half() -> None:
    latitudes = np.array([2.0, 1.0, 0.0])
    longitudes = np.array([0.0, 1.0, 2.0])
    land = np.array([[1, 1, 1], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    lakes = np.zeros_like(land)
    lakes[1, 1] = 1.0
    distance = signed_coast_distance_km(land, latitudes, longitudes, lakes)
    assert distance[1, 1] > 0
    # ERA5 ha frazioni come 0,999 sul 35% della griglia: non sono coste.
    land[0, 1] = 0.999
    assert np.array_equal(
        signed_coast_distance_km(land, latitudes, longitudes, lakes), distance
    )
    land[0, 1] = 0.3
    assert signed_coast_distance_km(land, latitudes, longitudes, lakes)[0, 1] < 0


def test_invalid_grids_fail_explicitly() -> None:
    with pytest.raises(ValueError, match="griglia"):
        signed_coast_distance_km(np.ones((2, 3)), np.array([0.0]), np.arange(3))
    with pytest.raises(ValueError, match="terra sia mare"):
        signed_coast_distance_km(np.ones((2, 2)), np.arange(2), np.arange(2))
