"""What the wetness and sunlight actually predict: moss, decay, freeze-thaw.

Hours wet and kWh/m2 are intermediate quantities. What a surveyor or an owner
wants is which elevation grows moss, which one rots, and which one spalls.
These are the three mechanisms the pipeline already has the inputs for.

Each is an **index**, not a validated growth model. They are built from
published thresholds, the thresholds are named here, and the output is a band
plus the drivers behind it so a reading can be argued with. None of them has
been calibrated against surveyed buildings -- doing that needs inspection data
we do not have, and until then these rank surfaces rather than predict a date.

What is deliberately not modelled: nutrient supply and spore availability (so a
roof under a tree gets no credit for the litter it collects), surface material
and texture, pitch-driven run-off, coatings and biocides, and the zinc or
copper flashing that suppresses growth for metres downslope. Material matters
enormously and we do not know it, so these are read as "how hospitable is this
surface", not "this will be mossy".
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- moss / algae
#
# Moss and algae on roofs need three things together: water for long enough to
# metabolise, shade (direct sun both desiccates and delivers UV), and a surface
# that stays cool. In maritime temperate climates the practical signature is
# well established and consistent across trade and building-science guidance:
# north-facing, overshadowed, persistently damp roof planes colonise first,
# south-facing open ones last.
#
# The drivers used here, with the thresholds that bracket them:
#
#   hours wet     below ~1,500 h/yr growth is slow and patchy; above ~3,000 h
#                 moisture has stopped being the limiting factor at all
#   sunlight      below ~400 kWh/m2/yr a surface is deeply shaded; above
#                 ~1,100 it is an open sunlit plane that dries hard and fast
#   longest spell a single long unbroken wet period matters more than the same
#                 hours split into many short ones, because colonisation needs
#                 continuity -- 72 h is the point past which it stops being an
#                 interruption
MOSS_WET_LO, MOSS_WET_HI = 1500.0, 3000.0
MOSS_SUN_LO, MOSS_SUN_HI = 400.0, 1100.0
MOSS_SPELL_H = 72.0

MOSS_BANDS = [(0.25, "unlikely"), (0.45, "possible"),
              (0.65, "likely"), (0.85, "very likely"), (1.01, "near certain")]


def _ramp(x, lo, hi):
    """0 below lo, 1 above hi, linear between. Keeps every driver comparable."""
    return np.clip((np.asarray(x, float) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)


def moss_index(hours_wet, kwh_m2, longest_wet_spell_h=None):
    """0-1 hospitality to moss and algae. Higher is worse.

    Wetness and shade are both necessary, so they multiply rather than add: a
    bone-dry shaded surface and a soaking sunlit one are each unsuitable, and
    an average of the two would wrongly call both moderate. Spell length is a
    modifier, not a gate.
    """
    wet = _ramp(hours_wet, MOSS_WET_LO, MOSS_WET_HI)
    shade = 1.0 - _ramp(kwh_m2, MOSS_SUN_LO, MOSS_SUN_HI)
    idx = wet * shade
    if longest_wet_spell_h is not None:
        idx = idx * (0.80 + 0.20 * _ramp(longest_wet_spell_h, 24.0, MOSS_SPELL_H))
    return np.clip(idx, 0.0, 1.0)


def moss_band(index):
    """Plain-language band for a moss index."""
    i = np.asarray(index, float)
    out = np.full(i.shape, MOSS_BANDS[-1][1], dtype=object)
    for thr, name in reversed(MOSS_BANDS):
        out[i < thr] = name
    return str(out.item()) if out.ndim == 0 else out


# ------------------------------------------------------------------- decay
#
# Timber decay fungi need free water and warmth together. The dose-response
# literature (Viitanen's work on Scots pine and spruce underpins the VTT mould
# model and the ASHRAE 160 criteria) puts the practical floor near 20 degC and
# sustained high surface moisture; below about 5 degC growth effectively stops
# whatever the wetness. So hours wet alone over-states risk for a cold damp
# climate, which is exactly the climate here.
#
# This weights each wet hour by how favourable its temperature is, which is why
# it needs the hourly series rather than the annual total.
DECAY_T_MIN, DECAY_T_OPT = 5.0, 25.0
DECAY_BANDS = [(150.0, "low"), (600.0, "moderate"),
               (1500.0, "elevated"), (1e18, "high")]


def decay_hours(wet_hourly, temp_c):
    """Temperature-weighted wet hours per year. Hours, not a 0-1 index.

    wet_hourly : (n_patches, n_hours) bool or 0/1 -- film present that hour
    temp_c     : (n_hours,) air temperature
    """
    w = np.asarray(wet_hourly, float)
    f = _ramp(temp_c, DECAY_T_MIN, DECAY_T_OPT)[None, :]
    return (w * f).sum(axis=1)


def decay_band(hours):
    h = np.asarray(hours, float)
    out = np.full(h.shape, DECAY_BANDS[-1][1], dtype=object)
    for thr, name in reversed(DECAY_BANDS):
        out[h < thr] = name
    return str(out.item()) if out.ndim == 0 else out


# -------------------------------------------------------------- freeze-thaw
#
# Spalling of masonry, render and tile needs the surface to be wet AND to cross
# zero. A dry frost does nothing; a wet mild winter does nothing. What counts is
# the number of transitions through freezing while a film is present, which is
# the standard way durability guidance frames it.
FREEZE_C = 0.0
FT_BANDS = [(5.0, "negligible"), (20.0, "low"),
            (50.0, "moderate"), (1e18, "significant")]


def freeze_thaw_cycles(wet_hourly, temp_c):
    """Count of wet freezing transitions per patch per year."""
    w = np.asarray(wet_hourly, bool)
    t = np.asarray(temp_c, float)
    crossing = np.zeros(t.shape, bool)
    crossing[1:] = (t[:-1] > FREEZE_C) & (t[1:] <= FREEZE_C)
    return (w & crossing[None, :]).sum(axis=1).astype(float)


def freeze_thaw_band(cycles):
    c = np.asarray(cycles, float)
    out = np.full(c.shape, FT_BANDS[-1][1], dtype=object)
    for thr, name in reversed(FT_BANDS):
        out[c < thr] = name
    return str(out.item()) if out.ndim == 0 else out


# ------------------------------------------------------------------ rollup
def assess(hours_wet, kwh_m2, longest_wet_spell_h=None,
           wet_hourly=None, temp_c=None) -> dict:
    """Every index available from what was passed in.

    Decay and freeze-thaw need the hourly film series; without it they are
    omitted rather than guessed at.
    """
    out = {}
    mi = moss_index(hours_wet, kwh_m2, longest_wet_spell_h)
    out["moss_index"] = mi
    out["moss_band"] = moss_band(mi)
    if wet_hourly is not None and temp_c is not None:
        dh = decay_hours(wet_hourly, temp_c)
        out["decay_hours"] = dh
        out["decay_band"] = decay_band(dh)
        ft = freeze_thaw_cycles(wet_hourly, temp_c)
        out["freeze_thaw_cycles"] = ft
        out["freeze_thaw_band"] = freeze_thaw_band(ft)
    return out
