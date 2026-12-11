"""EXIF reading helpers shared across the pipeline.

Everything the project depends on downstream comes out of here: position,
true-north heading, focal length and a timezone-correct capture time.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import ExifTags, Image, ImageOps


def _dms_to_deg(dms, ref: str | None) -> float:
    d, m, s = (float(x) for x in dms)
    val = d + m / 60.0 + s / 3600.0
    return -val if (ref or "N").upper() in ("S", "W") else val


def _tz_from_offset(off: str | None) -> timezone:
    """'-08:00' -> tzinfo. Falls back to UTC when the tag is absent."""
    if not off:
        return timezone.utc
    off = str(off).strip()
    try:
        sign = -1 if off[0] == "-" else 1
        hh, mm = int(off[1:3]), int(off[4:6])
        return timezone(sign * timedelta(hours=hh, minutes=mm))
    except (ValueError, IndexError):
        return timezone.utc


def read_exif(path: Path) -> dict:
    """Pull every field the pipeline needs from one image.

    Returns a flat dict; missing tags come back as None rather than raising,
    so a partially-tagged image still flows through the filter cascade and
    gets rejected explicitly instead of crashing the run.
    """
    raw = path.read_bytes()
    with Image.open(path) as im:
        size = im.size
        orientation_applied = ImageOps.exif_transpose(im).size
        ex = im.getexif()
        ifd = {ExifTags.TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items()}
        gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in ex.get_ifd(0x8825).items()}
        base = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}

    lat = lon = None
    if "GPSLatitude" in gps:
        lat = _dms_to_deg(gps["GPSLatitude"], gps.get("GPSLatitudeRef"))
    if "GPSLongitude" in gps:
        lon = _dms_to_deg(gps["GPSLongitude"], gps.get("GPSLongitudeRef"))

    dt_local = None
    if ifd.get("DateTimeOriginal"):
        try:
            naive = datetime.strptime(str(ifd["DateTimeOriginal"]), "%Y:%m:%d %H:%M:%S")
            dt_local = naive.replace(tzinfo=_tz_from_offset(ifd.get("OffsetTimeOriginal")))
        except ValueError:
            dt_local = None

    def _f(x):
        return None if x is None else float(x)

    return {
        "path": str(path),
        "name": path.name,
        "house": path.parent.name,
        "bytes": len(raw),
        "md5": hashlib.md5(raw).hexdigest(),
        "width": size[0],
        "height": size[1],
        # size after the EXIF rotation is applied -- differs from (width,height)
        # whenever Orientation is not 1, which is true for every image here.
        "width_upright": orientation_applied[0],
        "height_upright": orientation_applied[1],
        "orientation": base.get("Orientation"),
        "camera": base.get("Model"),
        "lat": lat,
        "lon": lon,
        "altitude_m": _f(gps.get("GPSAltitude")),
        "heading_deg": _f(gps.get("GPSImgDirection")),
        "heading_ref": gps.get("GPSImgDirectionRef"),
        "gps_err_m": _f(gps.get("GPSHPositioningError")),
        "focal_mm": _f(ifd.get("FocalLength")),
        "focal35_mm": _f(ifd.get("FocalLengthIn35mmFilm")),
        "datetime_local": dt_local.isoformat() if dt_local else None,
        "datetime_utc": dt_local.astimezone(timezone.utc).isoformat() if dt_local else None,
        "tz_offset": str(ifd.get("OffsetTimeOriginal") or ""),
    }


def upright(path: Path) -> Image.Image:
    """Open an image with its EXIF rotation baked into the pixels.

    COLMAP and friends read raw pixel data and ignore the Orientation tag, so
    every consumer in this pipeline must go through here.
    """
    return ImageOps.exif_transpose(Image.open(path))
