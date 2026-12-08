"""Test della geometria solare deterministica."""
from datetime import UTC, datetime, timedelta, timezone
from math import asin, degrees

import numpy as np
import pytest

from dwf.data.solar import solar_geometry


def test_equinox_equator_noon_is_near_zenith() -> None:
    declination, cos_zenith, toa = solar_geometry(
        datetime(2026, 3, 20, 12, tzinfo=UTC),
        np.array([0.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
    )

    assert declination == pytest.approx(-0.00079, abs=0.001)
    assert cos_zenith[0, 0] > 0.995
    assert toa[0, 0] > 1_300.0


def test_solstices_distinguish_polar_day_and_night() -> None:
    latitude = np.array([90.0], dtype=np.float32)
    longitude = np.array([0.0], dtype=np.float32)

    june_declination, _, june_toa = solar_geometry(
        datetime(2026, 6, 21, 12, tzinfo=UTC), latitude, longitude
    )
    december_declination, _, december_toa = solar_geometry(
        datetime(2026, 12, 21, 12, tzinfo=UTC), latitude, longitude
    )

    assert june_declination == pytest.approx(0.4093, abs=0.003)
    assert june_toa[0, 0] == pytest.approx(524.0, abs=5.0)
    assert december_declination == pytest.approx(-0.4088, abs=0.003)
    assert december_toa[0, 0] == 0.0


def test_night_has_no_top_of_atmosphere_insolation() -> None:
    _, cos_zenith, toa = solar_geometry(
        datetime(2026, 3, 20, 0, tzinfo=UTC),
        np.array([0.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
    )

    assert cos_zenith[0, 0] < 0.0
    assert toa[0, 0] == 0.0


def test_grid_shape_and_physical_bounds_are_preserved() -> None:
    _, cos_zenith, toa = solar_geometry(
        datetime(2026, 3, 20, 12, tzinfo=UTC),
        np.array([-80.0, 0.0, 80.0], dtype=np.float32),
        np.array([-120.0, 0.0, 120.0, 179.0], dtype=np.float32),
    )

    assert cos_zenith.shape == (3, 4)
    assert toa.shape == (3, 4)
    assert np.all((-1.0 <= cos_zenith) & (cos_zenith <= 1.0))
    assert np.all(toa >= 0.0)


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(ValueError, match="UTC consapevole"):
        solar_geometry(
            datetime(2026, 3, 20, 12),
            np.array([0.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
        )


def test_same_instant_is_independent_of_timezone_representation() -> None:
    utc_moment = datetime(2024, 2, 29, 23, 59, 30, tzinfo=UTC)
    local_moment = utc_moment.astimezone(timezone(timedelta(hours=5, minutes=30)))
    latitudes = np.array([-60.0, 0.0, 60.0], dtype=np.float32)
    longitudes = np.array([-170.0, 0.0, 170.0], dtype=np.float32)

    utc_result = solar_geometry(utc_moment, latitudes, longitudes)
    local_result = solar_geometry(local_moment, latitudes, longitudes)

    assert local_result[0] == pytest.approx(utc_result[0])
    assert np.array_equal(local_result[1], utc_result[1])
    assert np.array_equal(local_result[2], utc_result[2])


def test_antimeridian_has_consistent_solar_geometry() -> None:
    _, cos_zenith, toa = solar_geometry(
        datetime(2024, 6, 21, 12, tzinfo=UTC),
        np.array([-45.0, 0.0, 45.0], dtype=np.float32),
        np.array([-180.0, 180.0], dtype=np.float32),
    )

    assert np.array_equal(cos_zenith[:, 0], cos_zenith[:, 1])
    assert np.array_equal(toa[:, 0], toa[:, 1])


def test_complete_leap_year_calendar_is_finite_and_physically_bounded() -> None:
    latitudes = np.array([-90.0, -66.5, -23.5, 0.0, 23.5, 66.5, 90.0], dtype=np.float32)
    longitudes = np.array([-180.0, -120.0, -60.0, 0.0, 60.0, 120.0, 180.0], dtype=np.float32)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    declinations: list[float] = []

    for offset_hours in range(0, 366 * 24, 6):
        declination, cos_zenith, toa = solar_geometry(
            start + timedelta(hours=offset_hours), latitudes, longitudes
        )
        declinations.append(declination)
        assert cos_zenith.shape == (len(latitudes), len(longitudes))
        assert toa.shape == (len(latitudes), len(longitudes))
        assert np.all(np.isfinite(cos_zenith))
        assert np.all(np.isfinite(toa))
        assert np.all((-1.0 <= cos_zenith) & (cos_zenith <= 1.0))
        assert np.all(toa >= 0.0)

    assert min(declinations) < -0.40
    assert max(declinations) > 0.40


@pytest.mark.parametrize(
    ("moment", "latitude", "longitude", "expected_declination", "expected_altitude"),
    [
        (datetime(2002, 1, 15, 12, tzinfo=UTC), 45.4642, 9.1900, -21.102210, 23.142919),
        (datetime(2012, 6, 21, 12, tzinfo=UTC), 69.6492, 18.9553, 23.435177, 42.493109),
        (datetime(2020, 12, 21, 12, tzinfo=UTC), 69.6492, 18.9553, -23.437104, -4.124207),
        (datetime(2024, 2, 29, 6, tzinfo=UTC), -33.8688, 151.2093, -7.767485, 30.669261),
        (datetime(2026, 3, 20, 12, tzinfo=UTC), 0.0, 0.0, -0.045442, 88.140231),
    ],
)
def test_matches_usno_geocentric_references(
    moment: datetime, latitude: float, longitude: float, expected_declination: float, expected_altitude: float
) -> None:
    declination, cos_zenith, _ = solar_geometry(
        moment, np.array([latitude]), np.array([longitude])
    )

    assert degrees(declination) == pytest.approx(expected_declination, abs=0.01)
    assert degrees(asin(float(cos_zenith[0, 0]))) == pytest.approx(
        expected_altitude, abs=0.01
    )
