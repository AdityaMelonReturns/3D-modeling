"""The sky dome and the Perez radiance distribution.

These guard the two claims the README makes about the sky: that the dome is a
complete hemisphere, and that however Perez shapes the luminance, the total
diffuse energy still equals the weather file's DHI. The second is the one that
would fail silently -- a mis-normalised dome still produces plausible-looking
numbers, just the wrong ones.
"""
import numpy as np
import pytest

from skymodel import sky_radiance, tregenza_patches


def test_dome_is_a_full_hemisphere():
    _, omegas = tregenza_patches()
    assert omegas.sum() == pytest.approx(2 * np.pi, abs=1e-9)


def test_patch_count_is_tregenza_145():
    dirs, omegas = tregenza_patches()
    assert len(dirs) == 145
    assert len(omegas) == 145


def test_directions_are_unit_vectors_above_the_horizon():
    dirs, _ = tregenza_patches()
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)
    assert (dirs[:, 2] > 0).all(), "every patch centre must be above the horizon"


def test_solid_angles_are_positive():
    _, omegas = tregenza_patches()
    assert (omegas > 0).all()


def test_annual_diffuse_energy_is_conserved(wx):
    """Cosine-weighted integral of radiance over the dome must reproduce DHI.

    This is the README's "annual diffuse energy conserved: 0.33%" claim. The
    tolerance here is tighter because it is checked per hour on a clear-sky
    series rather than over a whole TMY.
    """
    dirs, omegas = tregenza_patches()
    L = sky_radiance(wx, wx.sun_vectors(), dirs, omegas)
    integrated = (L * np.maximum(dirs[:, 2], 0.0)[None, :] * omegas[None, :]).sum(axis=1)

    day = wx.dhi > 1.0
    assert day.sum() > 20, "fixture should contain daylight hours"
    rel = np.abs(integrated[day] - wx.dhi[day]) / wx.dhi[day]
    assert rel.max() < 0.01, f"worst hour off by {rel.max():.3%}"

    total = integrated[day].sum() / wx.dhi[day].sum() - 1.0
    assert abs(total) < 0.005, f"annual diffuse off by {total:.3%}"


def test_radiance_is_finite_and_non_negative(wx):
    dirs, omegas = tregenza_patches()
    L = sky_radiance(wx, wx.sun_vectors(), dirs, omegas)
    assert np.isfinite(L).all()
    assert (L >= 0).all()


def test_night_hours_have_no_sky_radiance(wx):
    dirs, omegas = tregenza_patches()
    L = sky_radiance(wx, wx.sun_vectors(), dirs, omegas)
    night = wx.dhi <= 0
    if night.any():
        assert np.allclose(L[night], 0.0)


def _overcast(wx):
    """A realistic overcast hour series: all diffuse, ~25% of clear-sky GHI.

    Using the clear-sky GHI as the overcast DHI (the obvious shortcut) pushes
    Perez's sky brightness Delta to ~0.7, outside the range the coefficients
    were fitted over, and the model then misbehaves. A real overcast is far
    darker than that.
    """
    import copy
    ov = copy.copy(wx)
    ov.dni = np.zeros_like(wx.dni)
    ov.dhi = np.where(wx.ghi > 0, np.maximum(0.25 * wx.ghi, 1.0), 0.0)
    ov.ghi = ov.dhi.copy()
    return ov


def test_overcast_sky_is_brighter_at_the_zenith(wx):
    """Under overcast the gradation must not be inverted.

    The CIE standard overcast sky is three times brighter at the zenith than
    at the horizon; Perez's fit of that regime is flatter, so this asserts the
    direction and a sane magnitude rather than the textbook 3.0. An inverted
    gradation is the failure that matters: it piles the hour's diffuse onto
    the horizon ring, which is exactly where neighbours and trees block it.
    """
    ov = _overcast(wx)
    dirs, omegas = tregenza_patches()
    L = sky_radiance(ov, ov.sun_vectors(), dirs, omegas)
    day = ov.dhi > 50
    assert day.any()

    z = L[day][:, dirs[:, 2] > 0.95].mean()
    h = L[day][:, dirs[:, 2] < 0.2].mean()
    assert z > h, "overcast zenith must be brighter than the horizon"
    assert 1.2 < z / h < 6.0, f"zenith:horizon ratio {z/h:.2f} is not physical"


def test_sky_brightness_is_clamped_to_the_fitted_range():
    """Delta must never leave the range Perez fitted the coefficients over.

    Past Delta ~0.6 the gradation coefficient b turns positive and
    exp(b/cos zeta) inverts the dome -- by eight orders of magnitude at 0.9.
    sky_radiance() renormalises to DHI afterwards, so the hour's total energy
    is still right and nothing downstream notices.
    """
    from skymodel import DELTA_MAX, DELTA_MIN, sky_brightness

    dhi = np.array([0.0, 50.0, 100.0, 300.0, 600.0])
    for airmass in (1.0, 5.0, 10.0, 26.0):
        d = sky_brightness(dhi, np.full_like(dhi, airmass), np.full_like(dhi, 1367.0))
        assert (d >= DELTA_MIN).all() and (d <= DELTA_MAX).all()

    # the case that motivated the clamp: dim overcast at low sun
    d = sky_brightness(np.array([100.0]), np.array([10.0]), np.array([1367.0]))
    assert d[0] == pytest.approx(DELTA_MAX), "0.73 unclamped should hit the ceiling"


def test_overcast_dome_never_collapses_onto_the_horizon(wx):
    """The regression guard for the inversion, end to end through sky_radiance."""
    ov = _overcast(wx)
    dirs, omegas = tregenza_patches()
    L = sky_radiance(ov, ov.sun_vectors(), dirs, omegas)
    day = ov.dhi > 20
    lowest = dirs[:, 2] < 0.2                      # the 6 degree ring
    share = (L[day][:, lowest] * omegas[lowest]).sum() / (L[day] * omegas).sum()
    assert share < 0.35, (
        f"{share:.1%} of overcast diffuse landed on the horizon ring; "
        "the dome has inverted")
