"""Packing the field into the uint16 layer stack the browser reads.

The browser never sees the solved values -- it sees a quantised byte pair per
face plus a colour ramp, and reconstructs what the PNG shows. Three things have
to hold for that picture to be honest: the scale must ignore faces with no
data, the quantisation must be lossless at the precision anyone can see, and
the sentinel must survive as a sentinel.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import rf_glb


# -------------------------------------------------------------------- scale
def test_scale_ignores_missing_faces():
    """The whole point: NaN faces must not drag the low end to zero."""
    vals = np.concatenate([np.full(50, np.nan), np.linspace(2750, 3506, 950)])
    lo, hi = rf_glb.scale(vals)
    assert lo > 2700 and hi < 3520


def test_scale_trims_outliers_to_the_2nd_and_98th_percentile():
    vals = np.concatenate([[0.0], np.full(998, 500.0), [1e6]])
    lo, hi = rf_glb.scale(vals)
    assert lo == pytest.approx(500.0) and hi == pytest.approx(500.0)


def test_fixed_scale_wins():
    assert rf_glb.scale(np.array([0.1, 0.2]), fixed=(0.0, 1.0)) == (0.0, 1.0)


def test_scale_of_nothing_does_not_explode():
    assert rf_glb.scale(np.full(10, np.nan)) == (0.0, 1.0)


# -------------------------------------------------------------- quantisation
def test_round_trip_is_lossless_to_four_significant_figures():
    vals = np.linspace(411.0, 1301.0, 20000)
    lo, hi = 411.0, 1301.0
    q = rf_glb.quantise(vals, lo, hi)
    back = lo + (q.astype(float) / (rf_glb.NODATA - 1)) * (hi - lo)
    assert np.abs(back - vals).max() < (hi - lo) / 65534.0


def test_ends_land_on_the_ends():
    q = rf_glb.quantise(np.array([10.0, 20.0]), 10.0, 20.0)
    assert q[0] == 0 and q[1] == rf_glb.NODATA - 1


def test_out_of_range_clamps_rather_than_wrapping():
    """A value past the 98th percentile must saturate, not alias to the bottom."""
    q = rf_glb.quantise(np.array([-500.0, 1e9]), 0.0, 100.0)
    assert q[0] == 0 and q[1] == rf_glb.NODATA - 1


def test_missing_data_becomes_the_sentinel():
    q = rf_glb.quantise(np.array([np.nan, 5.0, np.inf]), 0.0, 10.0)
    assert q[0] == rf_glb.NODATA and q[2] == rf_glb.NODATA
    assert q[1] != rf_glb.NODATA


def test_a_real_value_can_never_collide_with_the_sentinel():
    vals = np.linspace(-1e6, 1e6, 10000)
    assert (rf_glb.quantise(vals, 0.0, 1.0) == rf_glb.NODATA).sum() == 0


def test_a_degenerate_scale_does_not_divide_by_zero():
    q = rf_glb.quantise(np.full(5, 7.0), 7.0, 7.0)
    assert np.isfinite(q).all()


# --------------------------------------------------------------------- ramp
def test_ramp_is_the_matplotlib_colormap():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hexes = rf_glb.ramp_hex("inferno")
    assert len(hexes) == rf_glb.RAMP_N
    got = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes])
    want = np.rint(plt.get_cmap("inferno")(
        np.linspace(0, 1, rf_glb.RAMP_N))[:, :3] * 255)
    assert np.array_equal(got, want)


def test_browser_interpolation_tracks_the_colormap():
    """Replay the viewer's lerp and compare against matplotlib directly.

    The tolerance is matplotlib's own staircase: its 256-entry table steps by
    up to 4.2/255 between adjacent entries on inferno, so the shipped ramp is
    if anything smoother than the PNG it has to match.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name in ("inferno", "RdYlGn_r", "YlGnBu", "YlGn", "viridis"):
        ramp = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)]
                         for h in rf_glb.ramp_hex(name)], float) / 255.0
        stops = len(ramp) - 1
        u = np.linspace(0, 1, 3000)
        t = u * stops
        i0 = np.minimum(np.floor(t).astype(int), stops - 1)
        f = (t - i0)[:, None]
        drawn = ramp[i0] * (1 - f) + ramp[i0 + 1] * f
        want = plt.get_cmap(name)(u)[:, :3]
        assert np.abs(drawn - want).max() * 255 < 5.0, name


# ------------------------------------------------------------------ manifest
def test_layer_ids_are_unique_and_the_cmaps_exist():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = [s["id"] for s in rf_glb.LAYERS]
    assert len(set(ids)) == len(ids)
    for s in rf_glb.LAYERS:
        plt.get_cmap(s["cmap"])
        assert s["src"] in ("patch", "surface")
        assert s["unit"] and s["note"]


def test_write_layers_round_trips(tmp_path):
    specs = rf_glb.LAYERS[:2]
    n = 500
    rng = np.random.default_rng(0)
    stack = [(s, rng.uniform(0, 1000, n), (0.0, 1000.0)) for s in specs]
    b, j = tmp_path / "l.bin", tmp_path / "l.json"
    rf_glb.write_layers(stack, b, j)

    man = json.loads(j.read_text())
    buf = np.fromfile(b, dtype="<u2")
    assert len(buf) == n * len(specs)
    assert man["nodata"] == rf_glb.NODATA
    for k, (spec, vals, (lo, hi)) in enumerate(stack):
        L = man["layers"][k]
        assert L["id"] == spec["id"] and L["count"] == n
        assert L["offset"] == k * n * 2
        assert L["offset"] % 2 == 0          # Uint16Array needs an even offset
        q = buf[L["offset"] // 2: L["offset"] // 2 + n]
        back = lo + q.astype(float) / (rf_glb.NODATA - 1) * (hi - lo)
        assert np.abs(back - vals).max() < 0.1


def test_nodata_is_counted_in_the_manifest(tmp_path):
    vals = np.full(100, np.nan)
    vals[:60] = 5.0
    rf_glb.write_layers([(rf_glb.LAYERS[0], vals, (0.0, 10.0))],
                        tmp_path / "l.bin", tmp_path / "l.json")
    man = json.loads((tmp_path / "l.json").read_text())
    assert man["layers"][0]["nodata"] == 40
