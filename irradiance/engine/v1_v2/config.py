"""Shared paths, site constants and pipeline thresholds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "Shelton 3d"
DATA = ROOT / "data"
FILTERED = DATA / "filtered"
FRAMES = DATA / "video_frames"
SFM = DATA / "sfm_input"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
TABLES = RESULTS / "tables"
METADATA = DATA / "metadata.csv"

for _p in (FILTERED, FRAMES, SFM, MODELS, RESULTS, FIGS, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

HOUSES = ["House 1", "House 2", "House 3", "House 4"]

# Site — Shelton, Mason County, WA. Per-house centroids are computed from EXIF;
# this is the fallback/reference used for climate lookups.
SITE_LAT, SITE_LON, SITE_TZ, SITE_ALT = 47.2089, -123.1094, "Etc/GMT+8", 45.0

# Shelton climate normals (NOAA 1991-2020, Shelton area). Used by the rain model
# until station data is wired in; see src/31_rain_wdr.py for provenance notes.
ANNUAL_RAINFALL_MM = 1650.0
PREVAILING_WET_SEASON_WIND_DIR = 190.0   # degrees FROM which wind blows (S/SSW)
MEAN_WIND_SPEED_MS = 3.2

# ---------------------------------------------------------------- filtering
BLUR_MIN_VAR_LAPLACIAN = 60.0     # below this = rejected as blurred
OUTLIER_MAX_DIST_M = 40.0         # from the house centroid
SKY_FRACTION_MIN = 0.015          # building-scale frames almost always see some sky
GROUND_PITCH_REJECT = 0.55        # >55% of frame below horizon => ground shot
MIN_LINE_SPAN_FRAC = 0.30         # longest straight edge must span 30% of frame
DUP_HASH_BITS = 64

# ---------------------------------------------------------------- geometry
PATCH_SIZE_M = 0.25               # surface subdivision for irradiance fields
DEFAULT_EAVE_DEPTH_M = 0.60       # until measured per house
EAVE_SENSITIVITY_M = (0.3, 0.6, 1.0)

# ---------------------------------------------------------------- simulation
SIM_YEAR = 2023               # non-leap, so 8760 h aligns 1:1 with TMY
ALBEDO = 0.2
SKY_SAMPLES = 20000               # hemisphere rays per patch for diffuse SVF
