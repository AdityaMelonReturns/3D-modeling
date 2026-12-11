"""Exterior natural-object library (step 1 of TASK.md).

RULERS: objects of known size seen on house exteriors. For each:
  size_cm      the dimension used as the ruler, and which one ("height" / "width")
  tolerance_pct how far real objects stray from the standard (goes into uncertainty)
  sam3         the text SAM3 is prompted with
  min_px       smaller than this in the photo -> too coarse to use as a ruler
  aspect       plausible height/width range of the object's box - rejects wrong detections
  source       where the size comes from
Which rulers actually WORK is decided from the data (report: usable on N of 100 houses).

COMPONENTS: what we measure with the rulers (and SAM3 prompts for them).
"""
IN = 2.54

RULERS = {
    "front_door": dict(
        dim="height", size_cm=80 * IN, tolerance_pct=4.0, sam3="front door", min_px=60, aspect=(1.7, 3.4),
        source="36 x 80 in (3/0 x 6/8) is the most common US residential entry door - Lowe's Exterior Door Buying "
               "Guide https://www.lowes.com/n/buying-guide/exterior-door-buying-guide ; Fine Homebuilding "
               "https://www.finehomebuilding.com/project-guides/windows-doors/284-the-ins-and-outs-of-exterior-doors",
        note="96 in doors exist on newer houses; storm doors / trim make the box read tall"),
    "garage_door": dict(
        dim="height", size_cm=7 * 12 * IN, tolerance_pct=5.0, sam3="garage door", min_px=40, aspect=(0.25, 1.1),
        source="7 ft is the standard residential garage door height; widths 8/9 ft single, 16 ft double - Angi "
               "https://angi.com/articles/standard-garage-door-sizes.htm ; Clopay standard widths "
               "https://www.clopaydoor.com/residential/buyingguide/residential-faq",
        note="8 ft tall doors exist; width is NOT a ruler (8, 9, 10 or 16 ft)"),
    "stair_riser": dict(
        dim="height", size_cm=7.25 * IN, tolerance_pct=10.0, sam3="steps", min_px=30, aspect=(0.05, 3.0),
        source="IRC R311.7.5.1: riser at most 7-3/4 in; 7-7.75 in typical - Boise stair handout "
               "https://www.cityofboise.org/media/14405/437-treads-risers_march-2022.pdf",
        note="used per riser: steps height / number of risers; count is estimated - weak"),
    "brick_course": dict(
        dim="repeat", size_cm=8 * IN / 3, tolerance_pct=2.0, sam3="brick wall", min_px=80, aspect=(0.05, 20),
        source="BIA Technical Note 10: 3 courses of modular brick = 8 in "
               "https://gobrick.com/media/file/10-dimensioning-and-estimating-brick-masonry.pdf"),
    "house_number": dict(
        dim="height", size_cm=4 * IN, tolerance_pct=25.0, sam3="house number", min_px=15, aspect=(0.3, 4.0),
        source="IRC R319.1 requires address numbers at least 4 in high (often 4-6 in) - minimum, not exact",
        note="weak: real digits are often 5-6 in"),
    "railing_guard": dict(
        dim="height", size_cm=36 * IN, tolerance_pct=10.0, sam3="porch railing", min_px=30, aspect=(0.05, 3.0),
        source="IRC R312.1.2 guard height at least 36 in (42 in in some states) - verify the adopted code",
        note="minimum, not exact"),
}

COMPONENTS = {
    "house": "house", "roof": "roof", "window": "window", "door": "front door", "garage_door": "garage door",
    "gutter": "gutter", "steps": "steps", "railing": "porch railing", "chimney": "chimney",
    "wall": "exterior wall", "siding": "siding", "brick": "brick wall", "house_number": "house number",
}

# standard sizes the measured components are compared with (not used as rulers)
STANDARD_COMPONENTS = {
    "front_door": {"width_cm": 36 * IN, "height_cm": 80 * IN},
    "garage_door": {"height_cm": 7 * 12 * IN, "width_cm_single": [8 * 12 * IN, 9 * 12 * IN], "width_cm_double": 16 * 12 * IN},
    "window": {"note": "no single standard size"},
}

SAM3_PROMPTS = sorted(set(COMPONENTS.values()) | {r["sam3"] for r in RULERS.values()})

# expected LiDAR ridge height per story count (README of the sample) - used only to read stories from height
STORY_RIDGE_RANGES_M = {1.0: (4.5, 6.0), 1.5: (6.0, 7.5), 2.0: (7.0, 9.5)}
