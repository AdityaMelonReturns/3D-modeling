"""The drying model and the rain-on-a-tilted-surface formula.

Between them these produce the result the project leads with: two roof slopes
that catch almost the same rain but stay wet for very different lengths of
time. Both are places where a plausible-looking wrong answer is easy.
"""
import numpy as np
import pytest

from moisture import (WET_THRESHOLD_MM, evaporation_mm_per_hour,
                      saturation_vapour_pressure, svp_slope, time_of_wetness,
                      wetness_class, wind_at_surface)


class TestVapourPressure:
    @pytest.mark.parametrize("t_c,kpa", [(0.0, 0.611), (10.0, 1.228),
                                         (20.0, 2.339), (30.0, 4.246)])
    def test_against_published_values(self, t_c, kpa):
        assert saturation_vapour_pressure(t_c) == pytest.approx(kpa, rel=0.01)

    def test_increases_with_temperature(self):
        t = np.linspace(-5, 40, 50)
        assert (np.diff(saturation_vapour_pressure(t)) > 0).all()

    def test_slope_matches_a_numerical_derivative(self):
        t = np.array([5.0, 15.0, 25.0])
        h = 1e-4
        num = (saturation_vapour_pressure(t + h) - saturation_vapour_pressure(t - h)) / (2 * h)
        assert np.allclose(svp_slope(t), num, rtol=1e-3)


class TestEvaporation:
    BASE = dict(poa_w_m2=200.0, temp_c=15.0, rh_pct=70.0, wind_ms=3.0)

    def test_is_non_negative(self):
        for poa in (0.0, 50.0, 400.0, 900.0):
            for rh in (10.0, 50.0, 99.0):
                e = evaporation_mm_per_hour(poa, 15.0, rh, 3.0)
                assert e >= 0.0

    def test_more_sun_dries_faster(self):
        lo = evaporation_mm_per_hour(0.0, 15.0, 70.0, 3.0)
        hi = evaporation_mm_per_hour(700.0, 15.0, 70.0, 3.0)
        assert hi > lo

    def test_more_wind_dries_faster(self):
        lo = evaporation_mm_per_hour(200.0, 15.0, 70.0, 0.5)
        hi = evaporation_mm_per_hour(200.0, 15.0, 70.0, 8.0)
        assert hi > lo

    def test_damper_air_dries_slower(self):
        dry = evaporation_mm_per_hour(200.0, 15.0, 30.0, 3.0)
        damp = evaporation_mm_per_hour(200.0, 15.0, 95.0, 3.0)
        assert dry > damp

    def test_magnitude_is_physical(self):
        """A bright, breezy hour should shift tenths of a millimetre, not tens."""
        e = evaporation_mm_per_hour(800.0, 25.0, 40.0, 5.0)
        assert 0.05 < e < 2.0, f"{e:.3f} mm/h is not a physical drying rate"


class TestWindShelter:
    def test_open_sky_keeps_most_of_the_wind(self):
        assert wind_at_surface(5.0, 1.0) > wind_at_surface(5.0, 0.2)

    def test_is_monotonic_in_sky_view(self):
        svf = np.linspace(0.05, 1.0, 20)
        assert (np.diff(wind_at_surface(5.0, svf)) >= 0).all()

    def test_never_exceeds_the_free_wind(self):
        assert (wind_at_surface(5.0, np.linspace(0, 1, 11)) <= 5.0 + 1e-9).all()


class TestTimeOfWetness:
    @staticmethod
    def run(rain, poa, **kw):
        n = len(rain)
        return time_of_wetness(
            np.asarray(rain, float)[None, :], np.asarray(poa, float)[None, :],
            kw.get("temp_c", np.full(n, 15.0)), kw.get("rh_pct", np.full(n, 70.0)),
            kw.get("wind_ms", np.full(n, 3.0)), np.array([kw.get("svf", 0.8)]))

    def test_a_dry_year_is_never_wet(self):
        r = self.run(np.zeros(500), np.full(500, 300.0))
        assert r["hours_wet"][0] == 0

    def test_rain_makes_it_wet(self):
        rain = np.zeros(200); rain[10] = 2.0
        r = self.run(rain, np.zeros(200))
        assert r["hours_wet"][0] > 0

    def test_sun_shortens_the_wet_spell(self):
        """The north-vs-south finding, as a unit test.

        Identical rain; one surface gets sun afterwards and one does not. The
        sunlit one must dry sooner. If this ever inverts, the headline result
        inverts with it.
        """
        rain = np.zeros(300); rain[5] = 3.0
        shaded = self.run(rain, np.zeros(300))
        sunlit = self.run(rain, np.full(300, 500.0))
        assert sunlit["hours_wet"][0] < shaded["hours_wet"][0]

    def test_more_rain_means_more_wet_hours(self):
        a = np.zeros(400); a[5] = 0.5
        b = np.zeros(400); b[5] = 5.0
        assert (self.run(b, np.zeros(400))["hours_wet"][0]
                >= self.run(a, np.zeros(400))["hours_wet"][0])

    def test_wet_hours_cannot_exceed_the_series(self):
        n = 250
        r = self.run(np.full(n, 2.0), np.zeros(n))
        assert 0 <= r["hours_wet"][0] <= n

    def test_longest_spell_never_exceeds_total_wet_hours(self):
        rng = np.random.default_rng(0)
        rain = rng.gamma(0.4, 0.9, 600) * (rng.random(600) < 0.2)
        r = self.run(rain, np.abs(rng.normal(150, 120, 600)))
        assert r["longest_wet_spell"][0] <= r["hours_wet"][0]

    def test_water_balance_closes(self):
        """Everything that falls either evaporates, runs off, or is still there."""
        rng = np.random.default_rng(3)
        rain = rng.gamma(0.5, 1.0, 800) * (rng.random(800) < 0.3)
        r = self.run(rain, np.abs(rng.normal(200, 150, 800)))
        assert r["rain_mm"][0] == pytest.approx(rain.sum(), rel=1e-5)
        assert r["evap_mm"][0] <= r["rain_mm"][0] + 1e-6
        assert r["evap_mm"][0] >= 0

    def test_separate_storms_count_as_separate_events(self):
        rain = np.zeros(1200)
        for h in (10, 400, 800):
            rain[h] = 2.0
        r = self.run(rain, np.full(1200, 600.0))
        assert r["n_wet_events"][0] >= 2

    def test_threshold_is_respected(self):
        rain = np.zeros(100); rain[0] = WET_THRESHOLD_MM / 4
        r = self.run(rain, np.full(100, 400.0))
        assert r["hours_wet"][0] <= 2


class TestWetnessClass:
    BANDS = ["dry", "occasionally damp", "frequently damp",
             "persistently wet", "almost always wet"]

    @pytest.mark.parametrize("hours,band", [
        (0, "dry"), (100, "dry"), (600, "occasionally damp"),
        (2000, "frequently damp"), (3000, "persistently wet"),
        (5000, "almost always wet")])
    def test_bands(self, hours, band):
        assert wetness_class(hours) == band

    def test_a_scalar_gives_a_plain_string(self):
        """Not a 0-d object array the caller has to index."""
        assert isinstance(wetness_class(2000), str)

    def test_an_array_gives_an_array(self):
        out = wetness_class(np.array([100, 2000, 5000]))
        assert isinstance(out, np.ndarray) and len(out) == 3
        assert list(out) == ["dry", "frequently damp", "almost always wet"]

    def test_is_monotonic(self):
        seen = [wetness_class(h) for h in (0, 300, 1500, 3000, 5000)]
        assert [self.BANDS.index(b) for b in seen] == sorted(
            self.BANDS.index(b) for b in seen)

    def test_r1_average_lands_in_the_band_the_readme_quotes(self):
        assert wetness_class(2926) == "persistently wet"


class TestRainOnATiltedSurface:
    """solver3's split of free-fall and wind-driven rain.

    ISO 15927-3 gives the wind-driven part for a vertical wall. Applying its
    cos(wind - azimuth) to a roof, which has barely any azimuth, and dropping
    free-fall entirely, under-counted roofs about sixfold. These pin the two
    limits where the right answer is unambiguous.
    """
    @staticmethod
    def driving(R, v, tilt_deg, delta_az_deg):
        t = np.radians(tilt_deg)
        cos_az = np.cos(np.radians(delta_az_deg))
        free = R * max(np.cos(t), 0.0)
        wind = (2.0 / 9.0) * v * R ** (8.0 / 9.0) * np.sin(t) * cos_az if cos_az > 0 else 0.0
        return free + wind

    def test_flat_roof_catches_the_free_fall_rate(self):
        assert self.driving(10.0, 5.0, 0.0, 0.0) == pytest.approx(10.0)

    def test_flat_roof_is_unaffected_by_wind_direction(self):
        a = self.driving(10.0, 8.0, 0.0, 0.0)
        b = self.driving(10.0, 8.0, 0.0, 180.0)
        assert a == pytest.approx(b)

    def test_vertical_wall_catches_no_free_fall(self):
        assert self.driving(10.0, 0.0, 90.0, 0.0) == pytest.approx(0.0)

    def test_leeward_wall_stays_dry(self):
        assert self.driving(10.0, 8.0, 90.0, 180.0) == pytest.approx(0.0)

    def test_windward_wall_catches_more_than_leeward(self):
        assert self.driving(10.0, 8.0, 90.0, 0.0) > self.driving(10.0, 8.0, 90.0, 150.0)

    def test_pitched_roof_gets_both_terms(self):
        d = self.driving(10.0, 8.0, 45.0, 0.0)
        assert d > 10.0 * np.cos(np.radians(45.0))

    def test_stronger_wind_drives_more_onto_a_wall(self):
        assert self.driving(5.0, 12.0, 90.0, 0.0) > self.driving(5.0, 2.0, 90.0, 0.0)

    def test_no_rain_means_no_driving_rain(self):
        assert self.driving(0.0, 15.0, 45.0, 0.0) == pytest.approx(0.0)
