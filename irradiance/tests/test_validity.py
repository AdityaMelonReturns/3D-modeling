"""The buried-patch test, and that excluding them actually fixes the scale.

A patch sealed inside two overlapping LoD2 solids sees no sky and records zero
sun, zero rain and zero wetness. Those zeros are modelling artifacts. The thing
worth testing is not just that the predicate works, but that leaving the zeros
in is what collapses a percentile colour scale -- because that is the bug a
reader saw on the map.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import validity


def test_sealed_patch_is_invalid():
    assert not validity.patch_is_valid(0.0)


def test_exposed_patch_is_valid_however_dark():
    # a deeply overshadowed north wall still sees a sliver of sky
    assert validity.patch_is_valid(0.004)


def test_the_test_is_not_a_tuned_threshold():
    """Anything above floating-point noise counts as exposed."""
    assert validity.patch_is_valid(1e-6)
    assert not validity.patch_is_valid(1e-12)


def test_vectorised():
    got = validity.patch_is_valid([0.0, 0.3, 0.0, 1.0])
    assert got.tolist() == [False, True, False, True]


def _frame(svf):
    n = len(svf)
    return pd.DataFrame({"svf": svf, "kwh_m2": np.where(np.array(svf) > 0, 900.0, 0.0),
                         "patch_area": np.full(n, 6.25)})


def test_drop_buried_removes_exactly_the_zeros():
    df = _frame([0.0, 0.5, 0.0, 0.8, 0.2])
    assert len(validity.drop_buried(df)) == 3
    assert (validity.drop_buried(df).svf > 0).all()


def test_summary_counts_and_percentage():
    s = validity.summarise_validity(_frame([0.0] * 7 + [0.5] * 93))
    assert (s["total"], s["valid"], s["buried"]) == (100, 93, 7)
    assert s["buried_pct"] == pytest.approx(7.0)


def test_missing_svf_column_keeps_everything():
    """A patch table from an older run has no svf; it must not silently empty."""
    df = pd.DataFrame({"kwh_m2": [900.0, 800.0]})
    assert len(validity.drop_buried(df)) == 2


def test_weighted_mean_ignores_the_buried():
    v = np.array([0.0, 1000.0, 1000.0])
    w = np.array([10.0, 10.0, 10.0])
    mask = validity.patch_is_valid([0.0, 0.5, 0.5])
    assert validity.weighted_mean(v, w) == pytest.approx(666.67, abs=0.01)
    assert validity.weighted_mean(v, w, mask) == pytest.approx(1000.0)


def test_weighted_mean_of_nothing_is_nan():
    assert np.isnan(validity.weighted_mean([1.0, 2.0], [1.0, 1.0],
                                           mask=[False, False]))


def test_weighted_mean_skips_nan_values():
    assert validity.weighted_mean([np.nan, 4.0], [1.0, 1.0]) == pytest.approx(4.0)


# ----------------------------------------------------- the bug this prevents
def test_buried_zeros_collapse_a_percentile_scale():
    """Why it matters: with the zeros in, the whole real range goes red.

    Real Cedar River wetness spans 2,750-3,506 h/yr -- a 756 h spread. Add 7%
    zeros and the 2nd percentile drops to 0, so that spread occupies the top
    fifth of the ramp and every roof reads as the same alarming colour.
    """
    rng = np.random.default_rng(0)
    real = rng.uniform(2750, 3506, 33485)
    buried = np.zeros(2487)
    both = np.concatenate([real, buried])

    lo_all, hi_all = np.percentile(both, [2, 98])
    lo_ok, hi_ok = np.percentile(real, [2, 98])

    assert lo_all == 0.0                       # the zeros own the low end
    span_all = hi_all - lo_all
    span_ok = hi_ok - lo_ok
    assert span_ok / span_all < 0.25           # real variation crushed 4x

    # the driest roof should sit near the bottom of the ramp, not at 4/5 of it
    driest = real.min()
    assert (driest - lo_all) / span_all > 0.75
    assert (driest - lo_ok) / span_ok < 0.05


def test_dropping_them_lifts_the_mean():
    """2,487 hard zeros bias an area-weighted mean low by about 7%."""
    rng = np.random.default_rng(1)
    svf = np.concatenate([rng.uniform(0.2, 0.9, 33485), np.zeros(2487)])
    val = np.where(svf > 0, rng.uniform(800, 1200, len(svf)), 0.0)
    w = np.full(len(svf), 6.25)

    naive = validity.weighted_mean(val, w)
    fixed = validity.weighted_mean(val, w, validity.patch_is_valid(svf))
    assert fixed > naive
    assert naive / fixed == pytest.approx(33485 / len(svf), abs=0.01)
