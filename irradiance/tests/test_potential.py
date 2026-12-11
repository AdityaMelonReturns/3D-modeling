"""PV yield, roof run-off and UV exposure.

These carry units, so the tests check the arithmetic against figures that can
be looked up independently -- a kWp is a kWp, a litre is a litre -- rather than
against the module's own constants.
"""
from __future__ import annotations

import numpy as np
import pytest

import potential


# ---------------------------------------------------------------------- PV
def test_capacity_matches_a_hand_calculation():
    """100 m2 x 70% usable x 20% efficient x 1 kW/m2 STC = 14 kWp."""
    assert potential.pv_capacity_kwp(100.0) == pytest.approx(14.0)


def test_capacity_scales_with_area():
    a = np.array([10.0, 50.0, 200.0])
    k = potential.pv_capacity_kwp(a)
    assert np.allclose(k / a, k[0] / a[0])


def test_yield_matches_a_hand_calculation():
    """1,000 kWh/m2/yr on 100 m2, 70% usable, 20% modules, PR 0.80
    = 1000 * 100 * 0.7 * 0.2 * 0.8 = 11,200 kWh/yr."""
    assert potential.pv_yield_kwh(1000.0, 100.0) == pytest.approx(11200.0)


def test_specific_yield_is_in_the_right_ballpark_for_the_pacific_northwest():
    """kWh per kWp per year. Western Washington runs roughly 700-1,000;
    anything outside that would mean the chain is wrong by a factor."""
    y = potential.pv_specific_yield(1000.0)
    assert 700.0 <= y <= 1000.0


def test_yield_equals_capacity_times_specific_yield():
    """The two routes to the same number must agree, or the constants drifted."""
    poa, area = 1150.0, 64.0
    direct = potential.pv_yield_kwh(poa, area)
    via_kwp = potential.pv_capacity_kwp(area) * potential.pv_specific_yield(poa)
    assert direct == pytest.approx(via_kwp)


def test_a_shaded_plane_is_not_worth_quoting():
    assert not potential.pv_suitable(400.0, 60.0)


def test_a_bright_but_tiny_plane_is_not_worth_quoting():
    assert not potential.pv_suitable(1200.0, 4.0)


def test_a_bright_roomy_plane_is():
    assert potential.pv_suitable(1200.0, 60.0)


def test_suitability_is_vectorised():
    got = potential.pv_suitable([400.0, 1200.0, 1200.0], [60.0, 4.0, 60.0])
    assert got.tolist() == [False, False, True]


def test_pv_bands_rank_the_way_the_map_does():
    assert potential.pv_band(500.0) == "unsuitable"
    assert potential.pv_band(1250.0) == "excellent"
    assert isinstance(potential.pv_band(900.0), str)


def test_bands_and_suitability_agree_at_the_bottom():
    """Nothing called unsuitable should pass the suitability gate on light."""
    k = np.linspace(0, 1400, 200)
    unsuitable = np.array([b == "unsuitable" for b in potential.pv_band(k)])
    passes = potential.pv_suitable(k, np.full_like(k, 100.0))
    assert not (unsuitable & passes).any()


# ---------------------------------------------------------------- rainwater
def test_runoff_matches_a_hand_calculation():
    """1,000 l/m2/yr on 80 m2 at 0.85 run-off = 68,000 l/yr."""
    assert potential.annual_runoff_litres(1000.0, 80.0) == pytest.approx(68000.0)


def test_a_cubic_metre_of_rain_is_a_thousand_litres():
    """1,000 mm over 1 m2 is 1 m3. At 100% run-off that is 1,000 l."""
    assert potential.annual_runoff_litres(1000.0, 1.0, runoff=1.0) == pytest.approx(1000.0)


def test_peak_flow_matches_a_hand_calculation():
    """20 mm in the worst hour on 100 m2 at 0.85 = 2,000 l * 0.85 / 3600 s."""
    rain = np.array([0.0, 5.0, 20.0, 1.0])
    got = potential.peak_flow_l_per_s(rain, 100.0)
    assert got == pytest.approx(20.0 * 100.0 * 0.85 / 3600.0)


def test_peak_flow_uses_the_worst_hour_not_the_total():
    flat = np.full(100, 2.0)
    spiky = np.concatenate([np.zeros(99), [200.0]])
    assert potential.peak_flow_l_per_s(spiky, 50.0) > \
           potential.peak_flow_l_per_s(flat, 50.0)


def test_first_flush_costs_the_same_per_event_regardless_of_rain():
    """0.5 mm diverted on each of 100 events over 80 m2 = 4,000 l."""
    gross = potential.annual_runoff_litres(1000.0, 80.0)
    net = potential.harvestable_litres(1000.0, 80.0, 100)
    assert gross - net == pytest.approx(0.5 * 100 * 80)


def test_harvest_never_goes_negative():
    """A dry year with many brief showers must not produce negative water."""
    assert potential.harvestable_litres(5.0, 80.0, 400) == 0.0


def test_more_events_means_less_harvested():
    a = potential.harvestable_litres(1200.0, 90.0, 60)
    b = potential.harvestable_litres(1200.0, 90.0, 180)
    assert a > b


# ----------------------------------------------------------------- UV
def test_uv_is_a_fixed_share_of_the_plane_total():
    assert potential.uv_dose_kwh_m2(1000.0) == pytest.approx(50.0)


def test_uv_ranks_the_same_way_as_sunlight():
    """It is a scaling, so it must not reorder anything -- which is exactly
    why it is reported in the click panel and not given its own map layer."""
    k = np.array([300.0, 900.0, 1250.0])
    assert np.array_equal(np.argsort(k), np.argsort(potential.uv_dose_kwh_m2(k)))


def test_coating_bands_span_shelter_to_severe():
    assert potential.coating_exposure_band(200.0) == "sheltered"
    assert potential.coating_exposure_band(1300.0) == "severe"


# ------------------------------------------------------------------ rollup
def test_assess_gives_what_it_can_from_sun_and_area_alone():
    out = potential.assess(1100.0, 70.0)
    assert "pv_yield_kwh" in out and "uv_dose" in out
    assert "runoff_litres" not in out and "peak_flow_l_s" not in out


def test_assess_adds_water_when_rain_is_supplied():
    out = potential.assess(1100.0, 70.0, wdr_l_m2=1200.0, n_events=120,
                           rain_hourly_mm=np.array([0.0, 9.0, 2.0]))
    for k in ("runoff_litres", "harvestable_litres", "peak_flow_l_s"):
        assert k in out


def test_assess_is_vectorised_over_planes():
    out = potential.assess(np.array([900.0, 1200.0]), np.array([40.0, 90.0]))
    assert out["pv_yield_kwh"].shape == (2,)
    assert out["pv_yield_kwh"][1] > out["pv_yield_kwh"][0]
