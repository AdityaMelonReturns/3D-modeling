"""Seasonal canopy transmittance.

v2 gave every tree one transmittance for the whole year. That is wrong in a way
that matters here: a deciduous tree passes roughly 0.15-0.20 of beam radiation
in leaf and 0.55-0.70 bare. In a Pacific Northwest climate the bare season *is*
the wet season, so v2 was modelling a summer canopy shading a December storm --
over-shading exactly the months when drying matters most, and therefore
over-stating how damp a surface stays.

Transmittance is resolved **monthly**. Leaf phenology moves over weeks, not
hours, so a monthly curve is as fine as the input data justifies, and it lets
the solver pre-compute twelve occlusion matrices instead of one per hour.

Profiles are for the Pacific Northwest (leaf-out ~late April, leaf-fall ~late
October). `leaf_on` / `leaf_off` can be overridden per tree for other climates.
"""
from __future__ import annotations

import numpy as np

# month index 1..12
_MONTHS = np.arange(1, 13)


def _ramp(month, leaf_on: float, leaf_off: float, t_leaf: float, t_bare: float,
          transition: float = 0.75) -> float:
    """Transmittance for one month given leaf-on / leaf-off month boundaries.

    leaf_on / leaf_off are fractional months (4.8 = late April). The transition
    is smoothed over `transition` months so budburst and leaf-fall are not a
    step change.
    """
    def s(x):                      # smooth 0 -> 1
        return float(np.clip(x, 0.0, 1.0) ** 2 * (3 - 2 * np.clip(x, 0.0, 1.0)))

    m = month + 0.5                # mid-month
    if leaf_on < leaf_off:
        leafiness = s((m - leaf_on) / transition) * (1.0 - s((m - leaf_off) / transition))
    else:                          # southern hemisphere / wrapped season
        leafiness = 1.0 - (s((m - leaf_off) / transition)
                           * (1.0 - s((m - leaf_on) / transition)))
    return t_leaf * leafiness + t_bare * (1.0 - leafiness)


PROFILES = {
    # name: (transmittance in leaf, transmittance bare, leaf_on, leaf_off)
    "evergreen":  (0.08, 0.08, 1.0, 12.9),   # conifer: no seasonal change
    "deciduous":  (0.18, 0.62, 4.8, 10.6),   # broadleaf: bare Nov-Apr
    "shrub":      (0.25, 0.55, 4.5, 11.0),
    "constant":   (0.15, 0.15, 1.0, 12.9),   # v2 behaviour, for comparison
}


def monthly_transmittance(profile: str = "deciduous", *,
                          t_leaf: float | None = None,
                          t_bare: float | None = None,
                          leaf_on: float | None = None,
                          leaf_off: float | None = None) -> np.ndarray:
    """Return transmittance for months 1..12 as a (12,) array."""
    if profile not in PROFILES:
        raise ValueError(f"unknown canopy profile {profile!r}; "
                         f"choose from {sorted(PROFILES)}")
    tl, tb, lon_, loff = PROFILES[profile]
    tl = t_leaf if t_leaf is not None else tl
    tb = t_bare if t_bare is not None else tb
    lon_ = leaf_on if leaf_on is not None else lon_
    loff = leaf_off if leaf_off is not None else loff
    return np.array([_ramp(m, lon_, loff, tl, tb) for m in _MONTHS])


def describe(profile: str, **kw) -> str:
    t = monthly_transmittance(profile, **kw)
    names = "J F M A M J J A S O N D".split()
    return "  ".join(f"{n}{v:.2f}" for n, v in zip(names, t))
