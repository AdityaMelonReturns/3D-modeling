"""Step 0e -- recover usable geometry frames from the walk-around videos.

The still photos are inspection shots and only ~25-30% are building-scale, which
leaves too few frames to reconstruct anything. The 5 MOV files were not
mentioned in the brief but carry exactly what the stills lack: continuous
coverage with high frame-to-frame overlap.

Frames are extracted on a grid, then within each window only the sharpest frame
is kept -- handheld video has motion blur that would poison feature matching.

Usage:  python s03_video_frames.py [House 1] [--fps 3] [--max-frames 300]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

import config as C

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    info = dict(
        fps=cap.get(cv2.CAP_PROP_FPS),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    info["duration_s"] = info["n_frames"] / info["fps"] if info["fps"] else 0.0
    cap.release()
    return info


def extract(video: Path, out_dir: Path, target_fps: float, max_frames: int,
            long_edge: int = 2048, sharp_window: int = 3) -> int:
    """Decode at target_fps, keep the sharpest frame per window."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    if not info["fps"]:
        print(f"    !! cannot read {video.name}")
        return 0

    tmp = out_dir / "_tmp"
    tmp.mkdir(exist_ok=True)
    for old in tmp.glob("*.jpg"):
        old.unlink()

    scale = f"scale='if(gt(iw,ih),{long_edge},-2)':'if(gt(iw,ih),-2,{long_edge})'"
    cmd = [FFMPEG, "-nostdin", "-loglevel", "error", "-i", str(video),
           "-vf", f"fps={target_fps},{scale}", "-q:v", "2",
           str(tmp / "f_%05d.jpg")]
    subprocess.run(cmd, check=True)

    frames = sorted(tmp.glob("*.jpg"))
    if not frames:
        return 0

    # sharpness-gated decimation
    sharp = []
    for f in frames:
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        sharp.append(cv2.Laplacian(g, cv2.CV_64F).var() if g is not None else 0.0)
    sharp = np.array(sharp)

    keep = []
    for i in range(0, len(frames), sharp_window):
        blk = sharp[i:i + sharp_window]
        if blk.size:
            keep.append(i + int(np.argmax(blk)))

    # global floor: drop anything in the bottom decile of sharpness
    floor = np.percentile(sharp, 10)
    keep = [i for i in keep if sharp[i] >= floor]

    if len(keep) > max_frames:
        keep = [keep[i] for i in np.linspace(0, len(keep) - 1, max_frames).astype(int)]

    stem = video.stem.replace(" ", "_")
    n = 0
    for j, i in enumerate(keep):
        dst = out_dir / f"{stem}_f{j:04d}.jpg"
        frames[i].replace(dst)
        n += 1
    for leftover in tmp.glob("*.jpg"):
        leftover.unlink()
    tmp.rmdir()

    print(f"    {video.name}: {info['duration_s']:.0f}s @ {info['fps']:.0f}fps "
          f"{info['width']}x{info['height']} -> decoded {len(frames)}, kept {n} "
          f"(sharpness {sharp[keep].min():.0f}-{sharp[keep].max():.0f})")
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("house", nargs="?", default=None, help='e.g. "House 1"')
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--long-edge", type=int, default=2048)
    a = ap.parse_args()

    houses = [a.house] if a.house else C.HOUSES
    total = 0
    for h in houses:
        vids = sorted(p for p in (C.RAW / h).glob("*") if p.suffix.lower() in (".mov", ".mp4"))
        if not vids:
            print(f"{h}: no video")
            continue
        print(f"{h}: {len(vids)} video(s)")
        out = C.FRAMES / h.replace(" ", "")
        for v in vids:
            total += extract(v, out, a.fps, a.max_frames, a.long_edge)
    print(f"\n{total} frames -> {C.FRAMES.relative_to(C.ROOT)}/")
    print("These carry no per-frame GPS heading (iPhone stores it once per file);")
    print("they contribute geometry, and the stills georegister the result.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
