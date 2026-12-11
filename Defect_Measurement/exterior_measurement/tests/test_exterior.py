"""Exterior measurement tests - run without the private data (synthetic camera + house).

    pytest -q
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

import synthetic_house as S  # noqa: E402
from extmeasure import house as H  # noqa: E402
from extmeasure import rulers as R  # noqa: E402


@pytest.fixture(scope="module")
def built():
    cam, im, cols = S.build()
    gray = np.zeros((im.h, im.w), np.uint8)
    r, ctx = H.measure_ruler(im, gray, cols[::16])
    g = H.measure_geometry(im, cam, ctx["st"])
    return cam, im, r, g


def test_geometry_reads_known_heights(built):
    _, _, _, g = built
    assert g["status"] == "ok"
    assert g["eave_m"] == pytest.approx(S.EAVE, rel=0.03)
    assert g["ridge_m"] == pytest.approx(S.RIDGE, rel=0.03)
    assert g["cam_h_est_m"] == pytest.approx(S.CAM_H, rel=0.05)


def test_geometry_reads_front_width(built):
    _, _, _, g = built
    assert g["house_in_view"]
    assert g["front_width_m"] == pytest.approx(g["footprint_visible_width_m"], rel=0.05)


def test_door_size_from_geometry(built):
    cam, im, _, _ = built
    door = H.components_geometry(im, cam)["front_door"][0]
    assert door["height_cm"] == pytest.approx(S.DOOR_H * 100, rel=0.03)
    assert door["width_cm"] == pytest.approx(S.DOOR_W * 100, rel=0.05)


def test_ruler_method_eave_and_ridge_bias(built):
    _, _, r, _ = built
    assert r["status"] == "ok" and r["scale"]["names"] == ["front_door"]
    assert r["eave_m"] == pytest.approx(S.EAVE, rel=0.03)
    assert r["ridge_m"] < S.RIDGE          # set-back bias the calibration corrects


def test_rulers_combine_and_flag_disagreement():
    a = dict(name="front_door", px_per_cm=2.0, tol_pct=4.0)
    b = dict(name="garage_door", px_per_cm=3.0, tol_pct=5.0)
    c = R.combine([a, b])
    assert c["n"] == 2 and not c["agree"]
    assert R.combine([a, b], exclude=("front_door",))["names"] == ["garage_door"]


def test_stories_thresholds():
    assert H.stories_from(5.0, 3.0) == 1.0
    assert H.stories_from(6.8, 3.2) == 1.5
    assert H.stories_from(8.0, 5.5) == 2.0
