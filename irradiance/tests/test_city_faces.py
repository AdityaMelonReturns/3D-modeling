"""Mapping solved values back onto the city's roof triangles.

These need the Cedar River scene, which is licensed and local-only, so they
skip on a clean clone. They guard the fix that stopped roof colours crossing
ridge lines: a face must only ever take values from its own roof plane.
"""
import numpy as np
import pandas as pd
import pytest

from conftest import needs_scene

pytestmark = needs_scene


@pytest.fixture(scope="module")
def scene():
    import rf_scene
    return rf_scene.load()


@pytest.fixture(scope="module")
def patches():
    import rf_glb
    p = rf_glb.RES / "R1_patches.csv"
    if not p.exists():
        pytest.skip("R1 results not computed locally")
    df = pd.read_csv(p)
    return df[df.kind == "roof"]


def test_surface_names_reproduce_the_solvers(scene, patches):
    """The mapping is only valid if the clustering is reproduced exactly.

    rf_faces re-runs rf_scene's plane clustering to recover which triangles
    belong to which solved surface. If that ever drifts out of step with the
    solver, faces silently take another plane's values -- so this asserts the
    two name sets are identical, not merely overlapping.
    """
    import rf_faces
    mine = set(rf_faces.surface_faces(scene, "roof"))
    solver = set(patches.surface.unique())
    assert mine == solver, (
        f"{len(solver - mine)} solver surfaces missing, "
        f"{len(mine - solver)} extra")


def test_every_face_belongs_to_at_most_one_surface(scene):
    import rf_faces
    seen = {}
    for name, (faces, _) in rf_faces.surface_faces(scene, "roof").items():
        for f in faces:
            assert f not in seen, f"face {f} in both {seen[f]} and {name}"
            seen[f] = name


def test_all_faces_get_a_value(scene, patches):
    import rf_faces
    vals, hit, filled, grey = rf_faces.face_values(scene, patches, "kwh_m2")
    assert grey == 0, f"{grey} faces left unresolved"
    assert np.isfinite(vals).all()
    assert hit > 0 and hit + filled == len(vals)


def test_values_stay_inside_the_solved_range(scene, patches):
    """Interpolation must not invent values outside what the solver produced."""
    import rf_faces
    vals, *_ = rf_faces.face_values(scene, patches, "kwh_m2")
    lo, hi = patches.kwh_m2.min(), patches.kwh_m2.max()
    assert vals.min() >= lo - 1e-6
    assert vals.max() <= hi + 1e-6


def test_the_ridge_stays_sharp(scene, patches):
    """North and south slopes must keep their own values.

    The bug this replaces took the nearest patch on the same *building*, which
    crosses the ridge: a face just north of it is closer to a south-slope patch
    than to its own slope's nearest patch. Rendered per-plane means must track
    the solver's per-surface means closely.
    """
    import rf_faces
    import rf_glb
    surf = pd.read_csv(rf_glb.RES / "R1_surfaces.csv").set_index("surface")
    vals, *_ = rf_faces.face_values(scene, patches, "kwh_m2")
    sf = rf_faces.surface_faces(scene, "roof")

    errs = []
    for name, (faces, _) in sf.items():
        if name not in surf.index:
            continue
        errs.append(abs(np.nanmean(vals[faces]) - surf.loc[name, "kwh_m2_mean"]))
    errs = np.array(errs)
    assert np.median(errs) < 20.0, f"median error {np.median(errs):.1f} kWh/m2/yr"
    assert np.mean(errs) < 40.0, f"mean error {np.mean(errs):.1f} kWh/m2/yr"


def test_north_and_south_slopes_stay_apart(scene, patches):
    """The gap between opposing slopes must survive the render."""
    import collections

    import rf_faces
    import rf_glb
    surf = pd.read_csv(rf_glb.RES / "R1_surfaces.csv").set_index("surface")
    vals, *_ = rf_faces.face_values(scene, patches, "kwh_m2")
    sf = rf_faces.surface_faces(scene, "roof")

    byb = collections.defaultdict(list)
    for name, (faces, _) in sf.items():
        if name in surf.index:
            byb[name[1:5]].append((name, surf.loc[name, "azimuth_deg"], faces))

    rend_s, rend_n, true_s, true_n = [], [], [], []
    for lst in byb.values():
        s = [x for x in lst if 120 < x[1] < 240]
        n = [x for x in lst if x[1] < 60 or x[1] > 300]
        if s and n:
            rend_s.append(np.nanmean(vals[s[0][2]]))
            rend_n.append(np.nanmean(vals[n[0][2]]))
            true_s.append(surf.loc[s[0][0], "kwh_m2_mean"])
            true_n.append(surf.loc[n[0][0], "kwh_m2_mean"])

    assert len(rend_s) > 100, "expected many buildings with opposing slopes"
    rendered_gap = np.mean(rend_s) - np.mean(rend_n)
    true_gap = np.mean(true_s) - np.mean(true_n)
    assert rendered_gap > 200, f"slopes only {rendered_gap:.0f} apart; ridge is smeared"
    assert abs(rendered_gap - true_gap) < 30, (
        f"rendered gap {rendered_gap:.0f} vs solver {true_gap:.0f}")
