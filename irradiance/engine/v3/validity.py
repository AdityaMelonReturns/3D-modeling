"""Which solved patches are real, and which are geometry artifacts.

The problem
-----------
LoD2 solids reconstructed from lidar overlap: a roof part often pushes through
a neighbouring one, and the grid of patch centres laid over a plane can land
inside that intersection. Such a patch sees none of the 145 sky patches, so it
receives no beam, no diffuse, no ground reflection and no rain, and the solver
records zeros for all of them.

Those zeros are not a result. A real roof face is not sealed inside a solid.
Carrying them through as data does three things, all bad:

  * the area-weighted means are biased low -- 2,486 of 35,972 Cedar River roof
    patches (6.9%) are affected
  * any percentile colour scale is anchored at zero, so the real variation
    (2,750-3,506 wet hours) is squeezed into the top fifth of the ramp and the
    whole map reads solid red
  * a reader cannot tell a genuinely dark north-facing roof from a modelling
    artifact

The test
--------
Sky view factor of exactly zero. A patch that can see no part of a 2*pi
hemisphere is enclosed; an exposed surface, however deeply shaded, retains some
small view. Of the 2,486 affected patches in R1 every single one has
svf == 0.000 and simultaneously zero sun, zero rain and zero wetness, so the
test is unambiguous rather than a threshold that needs tuning.

Only 3 of 3,256 surfaces are affected in their entirety; the other 430 have
valid patches alongside, so a surface mean stays meaningful once the artifacts
are dropped.
"""
from __future__ import annotations

import numpy as np

SVF_EPS = 1e-9


def patch_is_valid(svf, *, eps: float = SVF_EPS) -> np.ndarray:
    """True where a patch can see some sky, i.e. is not buried in a solid."""
    return np.asarray(svf, dtype=float) > eps


def valid_mask(df, svf_col: str = "svf") -> np.ndarray:
    """Boolean mask over a patch table."""
    if svf_col not in df.columns:
        return np.ones(len(df), bool)
    return patch_is_valid(df[svf_col].values)


def drop_buried(df, svf_col: str = "svf"):
    """The patch table with buried patches removed."""
    return df[valid_mask(df, svf_col)]


def summarise_validity(df, svf_col: str = "svf") -> dict:
    """Counts for reporting, so the exclusion is always stated, never silent."""
    m = valid_mask(df, svf_col)
    n = len(df)
    return dict(total=n, valid=int(m.sum()), buried=int((~m).sum()),
                buried_pct=round(100.0 * (~m).sum() / n, 2) if n else 0.0)


def weighted_mean(values, weights, mask=None) -> float:
    """Area-weighted mean over valid entries only. NaN if nothing is valid."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    ok = np.isfinite(v) & np.isfinite(w)
    if mask is not None:
        ok &= np.asarray(mask, bool)
    if not ok.any() or w[ok].sum() <= 0:
        return float("nan")
    return float(np.average(v[ok], weights=w[ok]))
