# Reference-object scale - acceptance test on the ruler photos

Ruler ignored; scale inferred from standard-size building parts at the ruler's position, then
compared with the ruler's own scale (ruler = 17.0 cm body, still awaiting a tape check).
Caution: where the ruler is HAND-HELD (rotten_wood, gaps, peeling_paint) the ruler itself is not
on the surface, so a big difference there can mean the ruler is wrong, not the object.

- Ruler photos: **25**; with at least one reference object found: **14**; none visible / found: **11**
- No-ruler photos: **30**; scale inferred from a reference: **6**; none: **24**
- Object measurements: **14**; within target (10% repeating, 15% single object): **1**

| Photo | Reference | Found | Inferred px/cm | Ruler px/cm | Difference | Target met | Repeats | Implied size by ruler (standard) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| ceiling_04 | - | no | - | 43.37 | - | - | - | - | no standard-size object visible (none prompted) |
| ceiling_05 | - | no | - | 27.0 | - | - | - | - | no standard-size object visible (none prompted) |
| ceiling_06 | - | no | - | 30.11 | - | - | - | - | no standard-size object visible (none prompted) |
| ceiling_07 | - | no | - | 21.66 | - | - | - | - | no standard-size object visible (none prompted) |
| ceiling_08 | - | no | - | 30.27 | - | - | - | - | no standard-size object visible (none prompted) |
| ceiling_09 | - | no | - | 16.24 | - | - | - | - | no standard-size object visible (none prompted) |
| gaps_02 | - | no | - | 37.54 | - | - | - | - | no standard-size object visible (none prompted) |
| gaps_04 | - | no | - | 41.33 | - | - | - | - | no standard-size object visible (none prompted) |
| gaps_05 | - | no | - | 50.95 | - | - | - | - | no standard-size object visible (none prompted) |
| gaps_06 | - | no | - | 54.11 | - | - | - | - | no standard-size object visible (none prompted) |
| peeling_paint_06 | deck_board | yes | 6.06 | 38.7 | -84.3% | no | 6 | 2.26 cm (14.45 cm) | - |
| peeling_paint_07 | deck_board | yes | 11.97 | 44.26 | -72.9% | no | 7 | 3.91 cm (14.45 cm) | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| peeling_paint_08 | deck_board | yes | 14.67 | 43.97 | -66.6% | no | 6 | 4.82 cm (14.45 cm) | - |
| peeling_paint_09 | deck_board | yes | 10.34 | 37.19 | -72.2% | no | 7 | 4.02 cm (14.45 cm) | - |
| peeling_paint_11 | deck_board | yes | 12.0 | 32.27 | -62.8% | no | 6 | 5.37 cm (14.45 cm) | - |
| roof_03 | shingle_3tab | yes | 15.58 | 18.34 | -15.1% | no | 3 | 10.79 cm (12.7 cm) | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| rotten_wood_04 | fence_picket_1x6 | yes | 11.17 | 51.15 | -78.2% | no | 3 | 3.05 cm (13.97 cm) | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| rotten_wood_06 | - | no | - | 24.53 | - | - | - | - | no standard-size object visible (none prompted) |
| rotten_wood_08 | fence_picket_1x6 | yes | 13.06 | 19.74 | -33.8% | no | 2 | 9.25 cm (13.97 cm) | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| rotten_wood_09 | fence_picket_1x6 | yes | 5.36 | 30.6 | -82.5% | no | 5 | 2.45 cm (13.97 cm) | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| rotten_wood_10 | fence_picket_1x6 | yes | 12.76 | 25.69 | -50.3% | no | 3 | 6.94 cm (13.97 cm) | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| rotten_wood_11 | fence_picket_1x6 | yes | 10.62 | 29.43 | -63.9% | no | 3 | 5.04 cm (13.97 cm) | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| rotten_wood_15 | fence_picket_1x6 | yes | 9.95 | 19.01 | -47.7% | no | 5 | 7.31 cm (13.97 cm) | - |
| wood1_05 | lumber_2x6_face | yes | 22.99 | 28.31 | -18.8% | no | 1 | 11.34 cm (13.97 cm) | pattern direction unclear (coherence 0.23) |
| wood1_06 | lumber_2x6_face | yes | 34.24 | 31.28 | +9.4% | yes | 1 | 15.29 cm (13.97 cm) | - |

## Calibration: each object's real size measured by the ruler

If the median is far from the standard size, either the object is a different type than assumed or
the ruler in those photos is off the surface. This is how the library learns which objects to trust.

| Object | Standard | Photos | Median by ruler | Range | Verdict |
|---|---|---|---|---|---|
| deck_board | 14.45 cm | 5 | 4.02 cm | 2.3-5.4 | DOES NOT MATCH - wrong type or ruler off-surface |
| fence_picket_1x6 | 13.97 cm | 6 | 5.99 cm | 2.5-9.2 | DOES NOT MATCH - wrong type or ruler off-surface |
| lumber_2x6_face | 13.97 cm | 2 | 13.31 cm | 11.3-15.3 | trust |
| shingle_3tab | 12.70 cm | 1 | 10.79 cm | 10.8-10.8 | DOES NOT MATCH - wrong type or ruler off-surface |

## Photos with no usable ruler - reference-object fallback (numbers marked inferred)

| Photo | Reference | Result | px/cm | Confidence | Key number | Notes / reason |
|---|---|---|---|---|---|---|
| ceiling_01 | - | none | - | - | - | no standard-size object visible |
| ceiling_02 | - | none | - | - | - | no standard-size object visible |
| ceiling_03 | - | none | - | - | - | no standard-size object visible |
| gaps_01 | - | none | - | - | - | no standard-size object visible |
| gaps_03 | - | none | - | - | - | no standard-size object visible |
| gaps_07 | - | outline failed | - | - | - | ridge filter found no line in the box |
| gaps_08 | - | none | - | - | - | no standard-size object visible |
| hole_01 | - | none | - | - | - | no standard-size object visible |
| hole_02 | - | none | - | - | - | no standard-size object visible |
| hole_03 | - | none | - | - | - | no standard-size object visible |
| hole_04 | - | none | - | - | - | no standard-size object visible |
| hole_05 | - | none | - | - | - | no standard-size object visible |
| hole_06 | - | none | - | - | - | no standard-size object visible |
| invlined_railing_01 | - | none | - | - | - | angle only - no scale needed |
| invlined_railing_02 | - | none | - | - | - | angle only - no scale needed |
| invlined_railing_03 | - | none | - | - | - | angle only - no scale needed |
| invlined_railing_04 | - | none | - | - | - | angle only - no scale needed |
| invlined_railing_05 | - | none | - | - | - | angle only - no scale needed |
| invlined_railing_06 | - | none | - | - | - | angle only - no scale needed |
| invlined_railing_07 | - | none | - | - | - | angle only - no scale needed |
| peeling_paint_01 | - | outline failed | - | - | - | empty mask |
| peeling_paint_02 | deck_board | **inferred** | 8.90 | low | area 3944.63 cm2 +-23.0% | reference is on a different surface from the defect - scale does not transfer; weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| peeling_paint_03 | - | outline failed | - | - | - | empty mask |
| peeling_paint_04 | deck_board | **inferred** | 6.88 | low | area 4409.71 cm2 +-22.0% | reference is on a different surface from the defect - scale does not transfer; weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| peeling_paint_10 | - | outline failed | - | - | - | empty mask |
| roof_01 | shingle_3tab | **inferred** | 8.98 | low | length 26.67 cm +-11.4% | weak pattern fit (few repeats / weak periodicity / outside the pattern) |
| wood1_01 | - | none | - | - | - | no standard-size object visible |
| wood1_02 | lumber_2x6_face | **inferred** | 19.52 | medium | length 21.77 cm +-10.2% | - |
| wood1_03 | lumber_2x6_face | **inferred** | 21.90 | medium | length 36.23 cm +-10.2% | - |
| wood1_04 | lumber_2x6_face | **inferred** | 15.48 | medium | length 35.18 cm +-10.2% | - |
