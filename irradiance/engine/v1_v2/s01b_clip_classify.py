"""Step 0c -- zero-shot classification of frames into building-scale vs detail.

The geometric heuristics in s01_features.py separate these classes poorly on
this corpus (best single-feature AUC ~0.68), because inspection close-ups of
pale siding read as "sky" and lap siding produces long straight edges just as
roof lines do. CLIP separates them on semantics instead, and needs no training
data.

Runs on CPU in about a minute for 76 images -- no GPU required.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config as C
from exif_utils import upright

MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"

# Prompts are grouped, not paired: several phrasings per class, scores pooled.
# Keeps the decision from hinging on one lucky wording.
PROMPTS = {
    "building": [
        "a photograph of a whole house seen from outside",
        "an exterior photograph of a building showing its roof and walls",
        "a wide view of a residential building with the sky visible",
        "a photo of a detached garage or outbuilding seen from a distance",
        "a street view photograph of a home",
    ],
    "detail": [
        "an extreme close-up photograph of wall siding texture",
        "a close-up inspection photo of a window frame or door",
        "a photograph pointing down at the ground, soil, grass or concrete",
        "a close-up of a utility meter, pipe, hose or vent",
        "a photograph taken indoors inside a room",
        "a close-up photograph of a deck, stairs or walkway surface",
    ],
}


def main() -> int:
    import open_clip

    meta = pd.read_csv(C.METADATA)
    print(f"loading {MODEL} / {PRETRAINED} (CPU) ...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    tokenizer = open_clip.get_tokenizer(MODEL)
    model.eval()

    classes = list(PROMPTS)
    flat, owner = [], []
    for ci, c in enumerate(classes):
        flat += PROMPTS[c]
        owner += [ci] * len(PROMPTS[c])
    owner = np.array(owner)

    with torch.no_grad():
        tfeat = model.encode_text(tokenizer(flat))
        tfeat /= tfeat.norm(dim=-1, keepdim=True)

    rows = []
    for i, p in enumerate(meta["path"], 1):
        img = upright(Path(p)).convert("RGB")
        with torch.no_grad():
            ifeat = model.encode_image(preprocess(img).unsqueeze(0))
            ifeat /= ifeat.norm(dim=-1, keepdim=True)
            sims = (100.0 * ifeat @ tfeat.T).softmax(dim=-1).numpy()[0]
        # pool prompt probabilities within each class
        scores = {c: float(sims[owner == ci].sum()) for ci, c in enumerate(classes)}
        rows.append({"name": Path(p).name,
                     "clip_building": scores["building"],
                     "clip_detail": scores["detail"],
                     "clip_label": max(scores, key=scores.get)})
        if i % 10 == 0 or i == len(meta):
            print(f"  {i}/{len(meta)}")

    df = pd.DataFrame(rows)
    out = C.DATA / "clip_scores.csv"
    df.to_csv(out, index=False)
    print(f"\n-> {out.relative_to(C.ROOT)}")

    gt = C.DATA / "ground_truth_labels.csv"
    if gt.exists():
        m = df.merge(pd.read_csv(gt), on="name")
        acc = (m.clip_label == m.label).mean()
        b = m.loc[m.label == "building", "clip_building"].values
        d = m.loc[m.label == "detail", "clip_building"].values
        auc = (b[:, None] > d[None, :]).mean() + 0.5 * (b[:, None] == d[None, :]).mean()
        tp = ((m.clip_label == "building") & (m.label == "building")).sum()
        fp = ((m.clip_label == "building") & (m.label == "detail")).sum()
        fn = ((m.clip_label == "detail") & (m.label == "building")).sum()
        print(f"\nvs hand labels: accuracy {acc:.1%} | AUC {auc:.3f}")
        print(f"  building recall {tp}/{tp + fn}  precision {tp}/{tp + fp}")
        bad = m[m.clip_label != m.label][["name", "label", "clip_label", "clip_building", "note"]]
        if len(bad):
            print("\ndisagreements:")
            print(bad.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
