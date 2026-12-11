"""Moss, decay and freeze-thaw indices.

These are indices, not calibrated models, so the tests check the properties
that make an index trustworthy -- monotone in the right direction, bounded,
responding to the driver it claims to respond to, and agreeing with the one
piece of ground truth the study does have: a north slope is more hospitable to
moss than the south slope of the same roof.
"""
from __future__ import annotations

import numpy as np
import pytest

import risk


# -------------------------------------------------------------------- moss
def test_index_is_bounded():
    g = np.linspace(0, 6000, 40)
    for s in (0.0, 500.0, 2000.0):
        i = risk.moss_index(g, np.full_like(g, s))
        assert i.min() >= 0.0 and i.max() <= 1.0


def test_wetter_is_never_better():
    wet = np.linspace(0, 4000, 50)
    i = risk.moss_index(wet, np.full_like(wet, 600.0))
    assert np.all(np.diff(i) >= -1e-12)


def test_sunnier_is_never_worse():
    sun = np.linspace(0, 1500, 50)
    i = risk.moss_index(np.full_like(sun, 3000.0), sun)
    assert np.all(np.diff(i) <= 1e-12)


def test_both_drivers_are_necessary():
    """Multiplicative, not additive: either one alone is not enough.

    A soaking sunlit roof and a bone-dry shaded roof are both unsuitable. An
    average of the two drivers would call them moderate, which is the whole
    reason they multiply.
    """
    dry_shaded = risk.moss_index(200.0, 100.0)
    wet_sunny = risk.moss_index(3600.0, 1300.0)
    wet_shaded = risk.moss_index(3600.0, 100.0)
    assert dry_shaded < 0.05
    assert wet_sunny < 0.05
    assert wet_shaded > 0.9


def test_the_real_north_south_contrast():
    """The headline finding, as an assertion.

    On the surveyed house the north slope runs 621 h/yr wetter and far darker
    than the south slope. The index has to rank them the way a surveyor would.
    """
    north = risk.moss_index(3400.0, 420.0)
    south = risk.moss_index(2780.0, 1150.0)
    assert north > south
    assert risk.moss_band(north) != risk.moss_band(south)


def test_spell_length_modifies_but_does_not_dominate():
    base = risk.moss_index(3000.0, 500.0)
    short = risk.moss_index(3000.0, 500.0, 24.0)
    long_ = risk.moss_index(3000.0, 500.0, 200.0)
    assert short < long_
    assert long_ == pytest.approx(base)                 # full weight at the top
    assert short == pytest.approx(base * 0.80)          # never more than a 20% cut


def test_bands_are_ordered_and_cover_the_range():
    vals = np.linspace(0, 1, 200)
    names = list(risk.moss_band(vals))
    order = [n for n, _ in zip(names, vals)]
    # once a band is left it is never re-entered: the mapping is monotone
    seen = []
    for n in order:
        if not seen or n != seen[-1]:
            assert n not in seen
            seen.append(n)
    assert seen[0] == "unlikely" and seen[-1] == "near certain"


def test_band_of_a_scalar_is_a_string():
    assert isinstance(risk.moss_band(0.5), str)


# ------------------------------------------------------------------- decay
def _series(n=8760, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random(n) < 0.36                          # ~3,150 wet hours


def test_decay_hours_never_exceed_wet_hours():
    wet = _series()[None, :]
    t = np.full(8760, 30.0)                              # everything favourable
    assert risk.decay_hours(wet, t) <= wet.sum() + 1e-9


def test_cold_wet_hours_count_for_nothing():
    wet = np.ones((1, 100), bool)
    assert risk.decay_hours(wet, np.full(100, 2.0))[0] == pytest.approx(0.0)


def test_warmth_is_what_separates_two_equally_wet_roofs():
    wet = np.ones((2, 100), bool)
    cold = risk.decay_hours(wet, np.full(100, 8.0))[0]
    warm = risk.decay_hours(wet, np.full(100, 22.0))[0]
    assert warm > 4 * cold


def test_decay_is_linear_in_temperature_between_the_bounds():
    wet = np.ones((1, 10), bool)
    mid = (risk.DECAY_T_MIN + risk.DECAY_T_OPT) / 2
    assert risk.decay_hours(wet, np.full(10, mid))[0] == pytest.approx(5.0)


def test_decay_handles_many_patches_at_once():
    wet = np.stack([_series(seed=i) for i in range(5)])
    out = risk.decay_hours(wet, np.full(8760, 15.0))
    assert out.shape == (5,)
    assert np.all(out > 0)


def test_decay_bands_rise_with_hours():
    assert risk.decay_band(10.0) == "low"
    assert risk.decay_band(2000.0) == "high"


# -------------------------------------------------------------- freeze-thaw
def test_only_wet_freezing_transitions_count():
    t = np.array([3.0, -2.0, 3.0, -2.0, 3.0])            # two crossings
    dry = np.zeros((1, 5), bool)
    wet = np.ones((1, 5), bool)
    assert risk.freeze_thaw_cycles(dry, t)[0] == 0.0
    assert risk.freeze_thaw_cycles(wet, t)[0] == 2.0


def test_a_dry_frost_does_nothing():
    t = np.array([5.0, -5.0, 5.0, -5.0])
    wet = np.array([[False, False, False, False]])
    assert risk.freeze_thaw_cycles(wet, t)[0] == 0.0


def test_a_wet_mild_winter_does_nothing():
    t = np.full(500, 6.0)
    assert risk.freeze_thaw_cycles(np.ones((1, 500), bool), t)[0] == 0.0


def test_staying_frozen_is_one_cycle_not_many():
    """What damages masonry is the transition, not the hours below zero."""
    t = np.concatenate([[4.0], np.full(48, -6.0), [4.0]])
    wet = np.ones((1, len(t)), bool)
    assert risk.freeze_thaw_cycles(wet, t)[0] == 1.0


def test_freeze_thaw_bands():
    assert risk.freeze_thaw_band(1.0) == "negligible"
    assert risk.freeze_thaw_band(100.0) == "significant"


# ------------------------------------------------------------------ rollup
def test_assess_omits_what_it_cannot_compute():
    """Without the hourly film series, decay and freeze-thaw are left out
    rather than guessed at."""
    out = risk.assess(3000.0, 600.0)
    assert set(out) == {"moss_index", "moss_band"}


def test_assess_with_hourly_data_returns_everything():
    wet = np.ones((3, 200), bool)
    t = np.concatenate([np.full(100, 18.0), np.full(100, -1.0)])
    out = risk.assess(np.full(3, 3000.0), np.full(3, 600.0),
                      wet_hourly=wet, temp_c=t)
    assert set(out) == {"moss_index", "moss_band", "decay_hours", "decay_band",
                        "freeze_thaw_cycles", "freeze_thaw_band"}
    assert out["decay_hours"].shape == (3,)
