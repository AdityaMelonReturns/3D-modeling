"""Regression tests for the defect-measurement pipeline (CPU, uses the cached SAM2 masks).

    pytest -q
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from config import CARD_LENGTH_CM, DEFECTS, OUTPUT_DIR, PROMPTS_DIR  # noqa: E402
from measure import card as cardmod  # noqa: E402
from measure import depth_band, gravity, metrics, reference  # noqa: E402
from measure.reference_sizes import REFERENCE_SIZES  # noqa: E402
import run  # noqa: E402


def test_ruler_found_with_expected_scale():
    """ceiling_05: the blue ruler is found and gives ~27 px/cm (published result)."""
    _, img, _, focal, _ = run.load_shot("ceiling", "05")
    card, _ = cardmod.detect_card(img, focal)
    assert card is not None and card["plausible"]
    assert card["length_px"] / CARD_LENGTH_CM == pytest.approx(27.0, rel=0.05)


def test_false_ruler_rejected():
    """hole_01 has blue window glass but no ruler: nothing may be accepted as a card."""
    _, img, _, focal, _ = run.load_shot("hole", "01")
    card, candidates = cardmod.detect_card(img, focal)
    assert card is None
    assert candidates, "the glass should still show up as a rejected candidate"


def test_gravity_in_camera_frame():
    """Phone upright in portrait: accelerometer (0,-1,0) -> 'down' is +x in the raw
    (landscape, EXIF orientation 6) image, and the camera looks level."""
    g = gravity.gravity_cam((0.0, -1.0, 0.0))
    assert g == pytest.approx([1.0, 0.0, 0.0])
    pitch, _ = gravity.camera_tilt(g)
    assert pitch == pytest.approx(0.0, abs=1e-6)


def test_metrics_on_known_rectangle():
    """A 100 x 40 px rectangle at 10 px/cm is 10 x 4 cm = 40 cm2."""
    m = np.zeros((200, 300), bool)
    m[80:120, 100:200] = True
    out = metrics.measure_mask(m, 10.0)
    assert out["area_cm2"] == pytest.approx(40.0, rel=0.01)
    assert out["extent_cm"][0] == pytest.approx(10.0, rel=0.03)
    assert out["extent_cm"][1] == pytest.approx(4.0, rel=0.05)
    assert out["length_cm"] == pytest.approx(6.0, abs=1.5)     # skeleton of a bar is shorter than the bar


def test_every_reference_object_has_a_source():
    for key, spec in REFERENCE_SIZES.items():
        assert spec.get("source"), f"{key} has no source"
        assert spec["kind"] in ("repeating", "single")
        assert spec["size_cm"] is None or spec["size_cm"] > 0


def test_disagreeing_objects_are_flagged():
    a = dict(object="lumber_2x6_face", found=True, same_surface=True, px_per_cm=20.0, uncertainty_pct=10.0,
             confidence="medium", notes=[], n_repeats=1, reference_size_source="s", scale_direction="d")
    b = dict(a, object="deck_board", px_per_cm=30.0)
    comb = reference.combine([a, b])
    assert comb["found"] and not comb["agree"]
    assert comb["confidence"] == "low"


def test_depth_band_mapping():
    assert depth_band.band_from_cm(0.5) == "<1 cm"
    assert depth_band.band_from_cm(2.0) == "1-3 cm"
    assert depth_band.band_from_cm(4.0) == ">3 cm"


def test_one_photo_end_to_end(tmp_path, monkeypatch):
    """ceiling_05 from its cached SAM2 mask reproduces the published area (52.07 cm2).
    The cached mask is fed in directly, so the test never needs SAM2 / torch."""
    src = os.path.join(OUTPUT_DIR, "ceiling", "masks", "05.npz")
    if not os.path.exists(src):
        pytest.skip("cached SAM2 mask not present")
    from measure import segment
    z = np.load(src)
    monkeypatch.setattr(run.segment, "segment",
                        lambda *a, **k: (z["mask"].astype(bool), float(z["score"])))
    prompt = segment.load_prompts(os.path.join(PROMPTS_DIR, "ceiling.json"))["05"]
    rec, _ = run.measure_shot("ceiling", "05", prompt, DEFECTS["ceiling"], str(tmp_path))
    assert rec["scale"]["source"] == "card"
    assert rec["measurements"]["area"]["value"] == pytest.approx(52.07, rel=0.01)
    assert rec["measurements"]["extent"]["across_cm"] == pytest.approx(7.49, rel=0.02)
