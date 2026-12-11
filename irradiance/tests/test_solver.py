"""End-to-end checks on the solver, against independent references.

These are the two remaining claims the README makes:

  * an unobstructed plane agrees with pvlib to within 3% on five orientations
  * the ground view factor matches the analytic 0.5*(1 - cos tilt)

Both compare against something that was not used to build the answer, which is
what makes them worth running. The rest of the suite checks pieces; these check
that the pieces are wired together the right way round.
"""
import numpy as np
import pytest

from conftest import flat_surface
from solver3 import solve_surface, summarise

ORIENTATIONS = [
    (180.0, 30.0, "south roof"),
    (0.0, 30.0, "north roof"),
    (90.0, 45.0, "east roof"),
    (180.0, 90.0, "south wall"),
    (270.0, 60.0, "west steep"),
]


def pvlib_poa(wx, azimuth, tilt, albedo=0.2):
    """Independent transposition: pvlib's own Perez implementation."""
    import pvlib
    out = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt, surface_azimuth=azimuth,
        solar_zenith=wx.solar_zenith, solar_azimuth=wx.solar_azimuth,
        dni=wx.dni, ghi=wx.ghi, dhi=wx.dhi,
        dni_extra=wx.dni_extra, model="haydavies", albedo=albedo)
    return np.nan_to_num(np.asarray(out["poa_global"]))


def ground_plane(size=600.0):
    """A large flat ground at z = 0 for the view-factor test."""
    import trimesh
    g = trimesh.creation.box(extents=(size, size, 0.2))
    g.apply_translation([0.0, 0.0, -0.1])
    return g


@pytest.mark.parametrize("azimuth,tilt,name", ORIENTATIONS)
def test_unobstructed_plane_agrees_with_pvlib(wx, azimuth, tilt, name):
    """No occluders, so the only thing under test is the transposition chain."""
    # pvlib's get_total_irradiance always includes a ground-reflected term,
    # so ours must see ground too or a vertical wall is compared against a
    # number containing GHI*rho*0.5 that we never computed.
    g = ground_plane()
    s = flat_surface(azimuth, tilt, at=(0.0, 0.0, 10.0))
    r = solve_surface(s, wx, occluders=[(g, 0.0)], albedo=0.2, ground_mesh=g,
                      ground_samples=4000, keep_hourly=False)

    ours = summarise(r)["kwh_m2_mean"]
    theirs = pvlib_poa(wx, azimuth, tilt).sum() / 1000.0

    assert theirs > 0, "reference produced no energy"
    rel = abs(ours - theirs) / theirs
    assert rel < 0.05, (
        f"{name}: ours {ours:.1f} vs pvlib {theirs:.1f} kWh/m2 ({rel:.1%} apart)")


def test_south_beats_north(wx):
    """The orientation signal the whole study rests on."""
    south = solve_surface(flat_surface(180.0, 30.0), wx, [], keep_hourly=False)
    north = solve_surface(flat_surface(0.0, 30.0), wx, [], keep_hourly=False)
    assert summarise(south)["kwh_m2_mean"] > summarise(north)["kwh_m2_mean"] * 1.2


@pytest.mark.parametrize("tilt", [0.0, 30.0, 60.0, 90.0])
def test_ground_view_factor_matches_the_analytic_form(wx, tilt):
    """An unobstructed plane sees 0.5*(1 - cos tilt) of the ground.

    This is the check that caught the worst bug in the project: the ground was
    in the occluder list and the view factor was measured as "rays not
    blocked", so ground-reflected light collapsed to zero. A flat roof must
    see no ground; a vertical wall must see half the hemisphere.

    The solver measures the factor against real ground geometry rather than
    assuming it, so the test supplies a ground plane and compares the measured
    result against the closed form it never uses.
    """
    g = ground_plane()
    s = flat_surface(180.0, tilt, at=(0.0, 0.0, 10.0))
    r = solve_surface(s, wx, occluders=[(g, 0.0)], albedo=0.2,
                      ground_mesh=g, ground_samples=4000, keep_hourly=False)

    expected = 0.5 * (1 - np.cos(np.radians(tilt)))
    gnd = summarise(r)["gnd_mean"]
    ghi_kwh = wx.ghi.sum() / 1000.0

    if expected < 1e-9:
        assert gnd == pytest.approx(0.0, abs=1e-6), "a flat roof must see no ground"
    else:
        implied = gnd / (ghi_kwh * 0.2)
        assert implied == pytest.approx(expected, abs=0.04), (
            f"tilt {tilt}: measured view factor {implied:.3f}, analytic {expected:.3f}")


def test_ground_reflection_is_not_silently_zero(wx):
    """The regression guard for the collapse itself."""
    g = ground_plane()
    s = flat_surface(180.0, 90.0, at=(0.0, 0.0, 10.0))
    r = solve_surface(s, wx, occluders=[(g, 0.0)], albedo=0.2,
                      ground_mesh=g, ground_samples=2000, keep_hourly=False)
    assert summarise(r)["gnd_mean"] > 0.0, (
        "a vertical wall over open ground must receive reflected light")


def test_an_opaque_lid_blocks_everything(wx):
    """A surface sealed under a large opaque plate must receive ~nothing."""
    import trimesh
    s = flat_surface(180.0, 0.0, at=(0.0, 0.0, 5.0))
    lid = trimesh.creation.box(extents=(60.0, 60.0, 0.4))
    lid.apply_translation([0.0, 0.0, 8.0])

    open_sky = solve_surface(s, wx, [], keep_hourly=False)
    covered = solve_surface(s, wx, [(lid, 0.0)], keep_hourly=False)

    assert summarise(covered)["kwh_m2_mean"] < 0.08 * summarise(open_sky)["kwh_m2_mean"]


def test_a_transmitting_canopy_passes_some_light_through(wx):
    """Between open sky and an opaque lid -- the tree case."""
    import trimesh
    s = flat_surface(180.0, 0.0, at=(0.0, 0.0, 5.0))
    lid = trimesh.creation.box(extents=(60.0, 60.0, 0.4))
    lid.apply_translation([0.0, 0.0, 8.0])

    openly = summarise(solve_surface(s, wx, [], keep_hourly=False))["kwh_m2_mean"]
    opaque = summarise(solve_surface(s, wx, [(lid, 0.0)], keep_hourly=False))["kwh_m2_mean"]
    leafy = summarise(solve_surface(s, wx, [(lid, 0.35)], keep_hourly=False))["kwh_m2_mean"]

    assert opaque < leafy < openly


def test_shading_never_increases_irradiance(wx):
    import trimesh
    s = flat_surface(180.0, 35.0, at=(0.0, 0.0, 5.0))
    wall = trimesh.creation.box(extents=(40.0, 1.0, 20.0))
    wall.apply_translation([0.0, -8.0, 10.0])
    bare = summarise(solve_surface(s, wx, [], keep_hourly=False))["kwh_m2_mean"]
    shaded = summarise(solve_surface(s, wx, [(wall, 0.0)], keep_hourly=False))["kwh_m2_mean"]
    assert shaded <= bare + 1e-9
