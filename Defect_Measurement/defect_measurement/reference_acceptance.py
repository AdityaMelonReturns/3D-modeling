"""Task A acceptance test: on every photo that HAS a ruler, ignore the ruler,
infer scale from the reference object, and compare with the ruler's scale.

Both scales are taken at the same spot (the ruler's centre), so perspective
doesn't make them differ. The ruler is masked out so it can't help the
reference fit.

    python reference_acceptance.py      -> output/REFERENCE_ACCEPTANCE.md + .json
                                           output/reference_check/<defect>_<shot>.jpg

Targets from the brief: within 10% on repeating patterns, 15% on single
objects. Photos with no reference are listed and counted, not dropped.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CARD_LENGTH_CM, OUTPUT_DIR
from measure import card as cardmod
from measure import reference
from measure.reference_sizes import REFERENCE_SIZES
from run import load_shot

HERE = os.path.dirname(os.path.abspath(__file__))


def load_ref_prompts(defect):
    p = os.path.join(HERE, "prompts_reference", f"{defect}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def main():
    reference._CAL = {}          # calibrate every object, trusted or not
    rows = []
    os.makedirs(os.path.join(OUTPUT_DIR, "reference_check"), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(OUTPUT_DIR, "*", "[0-9][0-9].json"))):
        rec = json.load(open(f))
        if rec.get("scale", {}).get("source") != "card":
            continue
        d, s = rec["defect"], rec["shot"]
        _, img, _, focal, _ = load_shot(d, s)
        card, _ = cardmod.detect_card(img, focal)
        ruler_ppc = card["length_px"] / CARD_LENGTH_CM
        row = {"photo": f"{d}_{s}", "ruler_px_per_cm": round(ruler_ppc, 2)}
        prompts = reference.as_list(load_ref_prompts(d).get(s))
        if not prompts:
            row.update(found=False, reason="no standard-size object visible (none prompted)")
            rows.append(row)
            continue
        refs = reference.reference_scales(img, prompts, card["center"], exclude=cardmod.card_mask(img.shape, card, 10))
        import cv2
        o = reference.draw_all(img.copy(), refs)
        for p_, ref in zip(prompts, refs):
            r = dict(row, object=p_["object"], kind=REFERENCE_SIZES[p_["object"]]["kind"], found=ref["found"])
            if ref["found"]:
                diff = 100 * (ref["px_per_cm"] / ruler_ppc - 1)
                target = 10 if r["kind"] == "repeating" else 15
                r.update(ref_px_per_cm=round(ref["px_per_cm"], 2), diff_pct=round(diff, 1),
                         within_target=bool(abs(diff) <= target), target_pct=target,
                         n_repeats=ref["n_repeats"], confidence=ref["confidence"], notes=ref["notes"],
                         implied_object_cm=round(ref.get("spacing_px", ref.get("width_px", 0)) / ruler_ppc, 2),
                         standard_cm=round(ref["reference_size_cm"], 2))
            else:
                r["reason"] = ref.get("reason")
            rows.append(r)
            x0, y0, x1, y1 = map(int, p_["box"])
            cv2.rectangle(o, (x0, y0), (x1, y1), (0, 255, 0), 3)
        comb = reference.combine(refs)
        if comb.get("n_objects_used", 0) > 1:
            rows.append(dict(row, object="COMBINED: " + comb["object"], kind="combined", found=True,
                             ref_px_per_cm=round(comb["px_per_cm"], 2),
                             diff_pct=round(100 * (comb["px_per_cm"] / ruler_ppc - 1), 1),
                             within_target=bool(abs(100 * (comb["px_per_cm"] / ruler_ppc - 1)) <= 10), target_pct=10,
                             n_repeats=comb["n_repeats"], confidence=comb["confidence"], notes=comb["notes"],
                             implied_object_cm="-"))
        cv2.polylines(o, [np.int32(card["rect_quad"])], True, (0, 120, 255), 3)
        Image.fromarray(o).resize((960, 498)).save(os.path.join(OUTPUT_DIR, "reference_check", f"{d}_{s}.jpg"), quality=85)

    found = [r for r in rows if r.get("found") and r.get("kind") != "combined"]
    ok = [r for r in found if r.get("within_target")]
    photos = sorted({r["photo"] for r in rows})
    with_ref = sorted({r["photo"] for r in found})
    L = ["# Reference-object scale - acceptance test on the ruler photos", "",
         "Ruler ignored; scale inferred from standard-size building parts at the ruler's position, then",
         "compared with the ruler's own scale (ruler = 17.0 cm body, still awaiting a tape check).",
         "Caution: where the ruler is HAND-HELD (rotten_wood, gaps, peeling_paint) the ruler itself is not",
         "on the surface, so a big difference there can mean the ruler is wrong, not the object.", "",
         f"- Ruler photos: **{len(photos)}**; with at least one reference object found: **{len(with_ref)}**; "
         f"none visible / found: **{len(photos) - len(with_ref)}**",
         f"- Object measurements: **{len(found)}**; within target (10% repeating, 15% single object): **{len(ok)}**", "",
         "| Photo | Reference | Found | Inferred px/cm | Ruler px/cm | Difference | Target met | Repeats | Implied size by ruler (standard) | Notes |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("found"):
            std = f" ({r['standard_cm']} cm)" if "standard_cm" in r else ""
            L.append(f"| {r['photo']} | {r['object']} | yes | {r['ref_px_per_cm']} | {r['ruler_px_per_cm']} | "
                     f"{r['diff_pct']:+.1f}% | {'yes' if r['within_target'] else 'no'} | {r['n_repeats']} | "
                     f"{r['implied_object_cm']} cm{std} | {'; '.join(r['notes']) or '-'} |")
        else:
            L.append(f"| {r['photo']} | {r.get('object', '-')} | no | - | {r['ruler_px_per_cm']} | - | - | - | - | {r.get('reason', '')} |")

    # ---- calibration: what size does each object type REALLY have, by the ruler? ----
    from collections import defaultdict
    cal = {}
    by = defaultdict(list)
    for r in found:
        by[r["object"]].append(r["implied_object_cm"])
    L += ["", "## Calibration: each object's real size measured by the ruler", "",
          "If the median is far from the standard size, either the object is a different type than assumed or",
          "the ruler in those photos is off the surface. This is how the library learns which objects to trust.", "",
          "| Object | Standard | Photos | Median by ruler | Range | Verdict |", "|---|---|---|---|---|---|"]
    for obj, vals in sorted(by.items()):
        std = REFERENCE_SIZES[obj]["size_cm"]
        med = float(np.median(vals))
        verdict = "trust" if abs(med / std - 1) <= 0.15 else "DOES NOT MATCH - wrong type or ruler off-surface"
        cal[obj] = {"n": len(vals), "median_cm": med, "standard_cm": std, "trusted": verdict == "trust"}
        L.append(f"| {obj} | {std:.2f} cm | {len(vals)} | {med:.2f} cm | {min(vals):.1f}-{max(vals):.1f} | {verdict} |")

    json.dump(cal, open(os.path.join(OUTPUT_DIR, "reference_calibration.json"), "w"), indent=1)
    L += ["", "Objects marked DOES NOT MATCH in 2+ photos are no longer used as a scale in this job "
          "(output/reference_calibration.json)."]

    # ---- the photos with NO ruler: what the fallback gave them (run.py output) ----
    L += ["", "## Photos with no usable ruler - reference-object fallback (numbers marked inferred)", "",
          "| Photo | Reference | Result | px/cm | Confidence | Key number | Notes / reason |", "|---|---|---|---|---|---|---|"]
    n_inf = n_none = 0
    for f in sorted(glob.glob(os.path.join(OUTPUT_DIR, "*", "[0-9][0-9].json"))):
        rec = json.load(open(f))
        sc = rec.get("scale", {})
        if sc.get("source") == "card":
            continue
        ref = sc.get("reference")
        M = rec.get("measurements", {})
        key = ""
        if "length" in M:
            key = f"length {M['length']['value']} cm +-{M['length'].get('uncertainty_pct')}%"
        elif "area" in M:
            key = f"area {M['area']['value']} cm2 +-{M['area'].get('uncertainty_pct')}%"
        name = f"{rec['defect']}_{rec['shot']}"
        if rec.get("error"):
            L.append(f"| {name} | - | outline failed | - | - | - | {rec['error']} |")
            n_none += 1
        elif ref and ref.get("found"):
            n_inf += 1
            L.append(f"| {name} | {ref['object']} | **inferred** | {ref['px_per_cm']:.2f} | {ref['confidence']} | {key} | "
                     f"{'; '.join(ref.get('notes') or []) or '-'} |")
        elif ref:
            n_none += 1
            L.append(f"| {name} | {ref['object']} | not found | - | - | - | {ref.get('reason')} |")
        else:
            n_none += 1
            why = "angle only - no scale needed" if "angle" in M else "no standard-size object visible"
            L.append(f"| {name} | - | none | - | - | - | {why} |")
    L.insert(8, f"- No-ruler photos: **{n_inf + n_none}**; scale inferred from a reference: **{n_inf}**; none: **{n_none}**")
    open(os.path.join(OUTPUT_DIR, "REFERENCE_ACCEPTANCE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(rows, open(os.path.join(OUTPUT_DIR, "reference_acceptance.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
