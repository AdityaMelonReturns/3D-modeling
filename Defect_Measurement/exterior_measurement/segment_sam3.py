"""Step 2 of TASK.md: segment every photo with SAM3 (text prompt -> instance masks).

Runs ONCE on a GPU pod; everything after it (rulers, measuring, validation)
runs on a laptop CPU from the cached masks this writes:

    masks/<pid>/<image>.npz      one entry per concept: packed instance masks, boxes, scores
    masks/<pid>/<image>.json     the same without pixels (counts, boxes, scores) - quick to read

    python segment_sam3.py                     # all houses, both images
    python segment_sam3.py --limit 3           # smoke test
    python segment_sam3.py --check             # print the API this transformers version offers, then exit

Needs: transformers with SAM3 (Sam3Model / Sam3Processor), access to the gated
facebook/sam3 checkpoint (log in on the pod yourself: `hf auth login`).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from extmeasure.library import SAM3_PROMPTS  # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "masks")
IMAGES = ["mly_view.jpg", "assessor_photo_0.jpg"]
SCORE_MIN = 0.30        # keep low-ish here; measurement code applies its own, per-object thresholds


def load_model(device):
    from transformers import Sam3Model, Sam3Processor
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    return proc, model.to(device).eval()


def segment_image(proc, model, img, prompts, device):
    """Returns {prompt: dict(masks=bool[N,H,W], boxes=[N,4], scores=[N])}.
    Vision features are computed once per image and reused for every prompt
    when this transformers version supports it."""
    out = {}
    base = proc(images=img, return_tensors="pt").to(device)
    vision = None
    if hasattr(model, "get_vision_features"):
        with torch.no_grad():
            vision = model.get_vision_features(pixel_values=base["pixel_values"].to(model.dtype))
    for p in prompts:
        inp = proc(images=img, text=p, return_tensors="pt").to(device)
        kw = {k: v for k, v in inp.items() if k != "pixel_values"}
        with torch.no_grad():
            if vision is not None:
                o = model(vision_embeds=vision, **kw)
            else:
                o = model(pixel_values=inp["pixel_values"].to(model.dtype), **kw)
        r = proc.post_process_instance_segmentation(
            o, threshold=SCORE_MIN, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist())[0]
        m = r["masks"].bool().cpu().numpy() if len(r["masks"]) else np.zeros((0, img.height, img.width), bool)
        out[p] = dict(masks=m, boxes=r["boxes"].float().cpu().numpy().round(1),
                      scores=r["scores"].float().cpu().numpy().round(3))
    return out


def save(res, path_base, shape):
    arrays, meta = {}, {"shape": list(shape), "concepts": {}}
    for i, (p, r) in enumerate(res.items()):
        key = f"c{i}"
        arrays[key + "_masks"] = np.packbits(r["masks"], axis=-1) if len(r["masks"]) else np.zeros((0,), np.uint8)
        arrays[key + "_boxes"], arrays[key + "_scores"] = r["boxes"], r["scores"]
        meta["concepts"][p] = {"key": key, "n": int(len(r["scores"])),
                               "boxes": r["boxes"].tolist(), "scores": r["scores"].tolist(),
                               "areas": [int(m.sum()) for m in r["masks"]]}
    np.savez_compressed(path_base + ".npz", **arrays)
    json.dump(meta, open(path_base + ".json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.check:
        import transformers
        from transformers import Sam3Model
        print("transformers", transformers.__version__, "device", device)
        print("get_vision_features:", hasattr(Sam3Model, "get_vision_features"))
        return
    proc, model = load_model(device)
    pids = sorted(os.listdir(os.path.join(DATA, "houses")))
    if a.limit:
        pids = pids[:a.limit]
    t0 = time.time()
    for i, pid in enumerate(pids):
        os.makedirs(os.path.join(OUT, pid), exist_ok=True)
        for name in IMAGES:
            src = os.path.join(DATA, "houses", pid, name)
            dst = os.path.join(OUT, pid, name.rsplit(".", 1)[0])
            if not os.path.exists(src) or (os.path.exists(dst + ".npz") and not a.overwrite):
                continue
            img = Image.open(src).convert("RGB")
            res = segment_image(proc, model, img, SAM3_PROMPTS, device)
            save(res, dst, (img.height, img.width))
        print(f"{i + 1}/{len(pids)} {pid}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
