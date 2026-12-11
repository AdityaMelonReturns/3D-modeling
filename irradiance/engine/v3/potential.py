"""What the field is worth, not just what it damages.

risk.py turns the solved field into things that go wrong. This turns the same
field into things you would act on: how much electricity a roof plane would
make, how much water it sheds and what that means for a gutter, and how hard
the sun works on its coating.

Every assumption is a named constant with a source, because all three are
sensitive to them and a reader has to be able to substitute their own.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ solar PV
#
# Annual AC yield from plane-of-array irradiance is the textbook chain:
#
#     yield = POA  x  area  x  usable fraction  x  module efficiency  x  PR
#
# MODULE_EFFICIENCY   mono-Si modules shipping today sit at 0.20-0.23 of STC;
#                     0.20 is deliberately the conservative end.
# PERFORMANCE_RATIO   everything between the cells and the meter: inverter
#                     losses, temperature derate, soiling, mismatch, wiring.
#                     0.80 is the standard planning figure for a well-built
#                     residential system in a temperate maritime climate; hot
#                     climates run lower.
# USABLE_FRACTION     a roof plane is not all mountable. Setbacks for fire
#                     access, vents, flues, dormers, valleys and the edge zone
#                     typically leave about 70% of a simple plane.
# MIN_AREA_M2         below this a plane cannot take a meaningful string.
# MIN_POA             below this an installer will not quote, whatever the area.
MODULE_EFFICIENCY = 0.20
PERFORMANCE_RATIO = 0.80
USABLE_FRACTION = 0.70
MIN_AREA_M2 = 10.0
MIN_POA_KWH_M2 = 650.0
STC_IRRADIANCE_W_M2 = 1000.0

PV_BANDS = [(650.0, "unsuitable"), (850.0, "marginal"),
            (1000.0, "good"), (1e18, "excellent")]


def pv_capacity_kwp(area_m2, usable_fraction=USABLE_FRACTION,
                    module_efficiency=MODULE_EFFICIENCY):
    """Installable DC capacity, kWp. Area x usable x efficiency at STC."""
    a = np.asarray(area_m2, float) * usable_fraction
    return a * module_efficiency * STC_IRRADIANCE_W_M2 / 1000.0


def pv_yield_kwh(kwh_m2, area_m2, usable_fraction=USABLE_FRACTION,
                 module_efficiency=MODULE_EFFICIENCY,
                 performance_ratio=PERFORMANCE_RATIO):
    """Annual AC generation, kWh/yr.

    kwh_m2 is the shaded plane-of-array total the solver produced, so tree and
    neighbour shading is already in it -- which is the whole reason to compute
    this here rather than from a map of roof areas.
    """
    return (np.asarray(kwh_m2, float) * np.asarray(area_m2, float)
            * usable_fraction * module_efficiency * performance_ratio)


def pv_specific_yield(kwh_m2, performance_ratio=PERFORMANCE_RATIO):
    """kWh per kWp per year -- the number that lets you compare sites."""
    return np.asarray(kwh_m2, float) * performance_ratio


def pv_suitable(kwh_m2, area_m2, min_area=MIN_AREA_M2, min_poa=MIN_POA_KWH_M2):
    """Worth quoting at all: enough light and enough room."""
    return ((np.asarray(kwh_m2, float) >= min_poa)
            & (np.asarray(area_m2, float) >= min_area))


def pv_band(kwh_m2):
    k = np.asarray(kwh_m2, float)
    out = np.full(k.shape, PV_BANDS[-1][1], dtype=object)
    for thr, name in reversed(PV_BANDS):
        out[k < thr] = name
    return str(out.item()) if out.ndim == 0 else out


# --------------------------------------------------------------- rainwater
#
# The solver's driving-rain total already carries the free-fall term
# R*cos(tilt), so wdr x plane area is the volume arriving on that plane in
# litres per year, with its tilt accounted for. Two things follow:
#
#   collection   what a tank could take, after run-off losses
#   gutter       the peak flow the drainage has to carry
#
# RUNOFF_COEFFICIENT  fraction reaching the gutter rather than being absorbed,
#                     evaporated off the surface or lost to splash. 0.85 is the
#                     usual figure for tile and sheet metal; a porous or deeply
#                     textured covering is lower.
# FIRST_FLUSH_MM      discarded per event in a potable or near-potable system,
#                     carrying the dust, moss debris and bird fouling.
RUNOFF_COEFFICIENT = 0.85
FIRST_FLUSH_MM = 0.5
LITRES_PER_M3 = 1000.0


def annual_runoff_litres(wdr_l_m2, area_m2, runoff=RUNOFF_COEFFICIENT):
    """Water shed by a plane in a year, litres."""
    return np.asarray(wdr_l_m2, float) * np.asarray(area_m2, float) * runoff


def peak_flow_l_per_s(rain_hourly_mm, area_m2, runoff=RUNOFF_COEFFICIENT):
    """Peak drainage load, litres per second, from the worst hour on record.

    An hourly series under-states a true design storm, which is set by a short
    burst rather than an hour's mean. Treat this as a floor on the gutter size,
    not a substitute for a local rainfall-intensity standard.
    """
    worst = np.max(np.asarray(rain_hourly_mm, float), axis=-1)
    return worst * np.asarray(area_m2, float) * runoff / 3600.0


def harvestable_litres(wdr_l_m2, area_m2, n_events,
                       runoff=RUNOFF_COEFFICIENT, first_flush_mm=FIRST_FLUSH_MM):
    """Annual yield after first-flush diversion on every wetting event."""
    gross = annual_runoff_litres(wdr_l_m2, area_m2, runoff)
    lost = np.asarray(n_events, float) * first_flush_mm * np.asarray(area_m2, float)
    return np.maximum(gross - lost, 0.0)


# ------------------------------------------------------------ UV / coating
#
# Coatings, sealants, membranes and plastics age with cumulative solar dose.
# About 5% of broadband POA is UV at sea level, and manufacturers' accelerated
# weathering is quoted against total received energy, so POA ranks exposure
# directly. This says which elevation reaches a repaint first, not when.
UV_FRACTION_OF_POA = 0.05
COATING_BANDS = [(400.0, "sheltered"), (700.0, "moderate"),
                 (1000.0, "high"), (1e18, "severe")]


def uv_dose_kwh_m2(kwh_m2, uv_fraction=UV_FRACTION_OF_POA):
    """Annual ultraviolet dose, kWh/m2/yr."""
    return np.asarray(kwh_m2, float) * uv_fraction


def coating_exposure_band(kwh_m2):
    """Relative weathering severity, for ranking maintenance intervals."""
    k = np.asarray(kwh_m2, float)
    out = np.full(k.shape, COATING_BANDS[-1][1], dtype=object)
    for thr, name in reversed(COATING_BANDS):
        out[k < thr] = name
    return str(out.item()) if out.ndim == 0 else out


def assess(kwh_m2, area_m2, wdr_l_m2=None, n_events=None, rain_hourly_mm=None) -> dict:
    """Everything derivable from what was passed in."""
    out = {
        "pv_kwp": pv_capacity_kwp(area_m2),
        "pv_yield_kwh": pv_yield_kwh(kwh_m2, area_m2),
        "pv_specific_yield": pv_specific_yield(kwh_m2),
        "pv_suitable": pv_suitable(kwh_m2, area_m2),
        "pv_band": pv_band(kwh_m2),
        "uv_dose": uv_dose_kwh_m2(kwh_m2),
        "coating_band": coating_exposure_band(kwh_m2),
    }
    if wdr_l_m2 is not None:
        out["runoff_litres"] = annual_runoff_litres(wdr_l_m2, area_m2)
        if n_events is not None:
            out["harvestable_litres"] = harvestable_litres(wdr_l_m2, area_m2, n_events)
    if rain_hourly_mm is not None:
        out["peak_flow_l_s"] = peak_flow_l_per_s(rain_hourly_mm, area_m2)
    return out
