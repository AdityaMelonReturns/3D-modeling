# Exterior measurement with natural-object rulers - report

100 Spokane houses, two images each. Truth: LiDAR 2022 ridge/eave (`data/lidar_truth.csv`), assessor stories and footprint (`data/labels.csv`). Reproduce every number: `python run.py` (SAM3 masks: `segment_sam3.py`, once, on a GPU).

**LiDAR caveat:** 20 houses have a LiDAR ridge far outside what their story count allows (a tree or neighbour inside the footprint). Errors are shown on all houses and without those.

> Overlay links point to `results/overlays/`, which is kept local (internal / CC BY-SA photos, public repo). Run `python run.py` to regenerate.

## street view (Mapillary)

### Ruler set

| Object | Size used | Visible on (houses) | Big enough on | Usable as ruler on | Source |
|---|---|---|---|---|---|
| front_door | height 203.2 cm (+-4.0%) | 60 | 59 | 46 | 36 x 80 in (3/0 x 6/8) is the most common US residential entry door |
| garage_door | height 213.4 cm (+-5.0%) | 48 | 48 | 47 | 7 ft is the standard residential garage door height; widths 8/9 ft single, 16 ft double |
| stair_riser | height 18.4 cm (+-10.0%) | 41 | 41 | 0 | IRC R311.7.5.1: riser at most 7-3/4 in; 7-7.75 in typical |
| brick_course | repeat 6.8 cm (+-2.0%) | 24 | 20 | 10 | BIA Technical Note 10: 3 courses of modular brick = 8 in https://gobrick.com/media/file/10 |
| house_number | height 10.2 cm (+-25.0%) | 16 | 9 | 6 | IRC R319.1 requires address numbers at least 4 in high (often 4-6 in) |
| railing_guard | height 91.4 cm (+-10.0%) | 26 | 26 | 25 | IRC R312.1.2 guard height at least 36 in (42 in in some states) |

### Coverage (houses with a number, of 100)

| Measurement | Houses |
|---|---|
| ridge height (geometry) | 93 |
| eave height (geometry) | 90 |
| front width (geometry) | 93 |
| ridge height (ruler) | 76 |
| eave height (ruler) | 75 |
| front width (ruler) | 76 |
| front door size | 55 |
| garage door size | 45 |
| window size | 88 |

### Height accuracy vs LiDAR ridge

| Method | n | median abs error m | median abs error % | 90th pct error % | median signed m | Spearman |
|---|---|---|---|---|---|---|
| geometry (this work) | 93 | 0.97 | 15% | 65% | -0.24 | +0.36 |
| geometry (this work), LiDAR-plausible houses | 74 | 0.63 | 13% | 36% | +0.08 | +0.66 |
| ruler, raw (this work) | 76 | 0.99 | 19% | 72% | -0.68 | +0.30 |
| ruler, raw (this work), LiDAR-plausible houses | 61 | 0.62 | 13% | 61% | -0.55 | +0.52 |
| ruler, set-back corrected (this work) | 76 | 0.92 | 17% | 70% | +0.02 | +0.30 |
| ruler, set-back corrected (this work), LiDAR-plausible houses | 61 | 0.74 | 13% | 63% | +0.24 | +0.52 |
| baseline A_cam | 97 | 0.87 | 14% | 70% | -0.61 | +0.31 |
| baseline A_cam, LiDAR-plausible houses | 77 | 0.51 | 10% | 36% | -0.35 | +0.61 |
| baseline door ruler | 71 | 1.75 | 30% | 73% | -1.75 | +0.28 |
| baseline door ruler, LiDAR-plausible houses | 56 | 1.43 | 27% | 42% | -1.43 | +0.55 |

Eave height vs LiDAR eave (LiDAR eave is rough):

| Method | n | median abs error m | median abs error % | 90th pct error % | median signed m | Spearman |
|---|---|---|---|---|---|---|
| mly_G_eave_m | 90 | 0.81 | 25% | 72% | -0.58 | +0.27 |

### Stories vs assessor (1 / 1.5 / 2 story houses; split level excluded)

Correct: **70%** of 83 houses (from `mly_G_stories`; thresholds from the README's ridge ranges, not fitted). Rows = assessor, columns = measured:

| assessor \ measured | 1.0 | 1.5 | 2.0 |
|---|---|---|---|
| 1.0 | 41 | 3 | 2 |
| 1.5 | 6 | 6 | 4 |
| 2.0 | 4 | 6 | 11 |

### Front width

| Compared with | n | median abs error m | median abs error % | 90th pct % | median signed m | Spearman |
|---|---|---|---|---|---|---|
| footprint corner-to-corner width (house fully in view: 74 houses) | 74 | 3.78 | 24% | 68% | -3.78 | +0.59 |
| (26 houses are wider than the photo - cut at an image edge - not scored) | | | | | | |
| footprint long side | 93 | 4.34 | 25% | 69% | -4.34 | +0.51 |
| footprint short side | 93 | 4.07 | 39% | 82% | +0.71 | +0.15 |

### Component sizes (median, IQR) vs standard

| Component | n | width cm | height cm | standard |
|---|---|---|---|---|
| front_door | 55 | 86 (76-103) | 185 (166-203) | 91 x 203 cm (36 x 80 in) |
| garage_door | 45 | 413 (293-444) | 202 (186-217) | 244/274 or 488 wide x 213 cm high |
| window | 88 | 88 (70-118) | 101 (73-118) | no standard |

Street view component sizes come from camera geometry (independent of the rulers).

### 10 worst houses

| House | Measured m | LiDAR m | Error | Why | Overlay |
|---|---|---|---|---|---|
| 45271.3405 | 1.56 | 11.34 | -86% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/45271.3405_mly.jpg) |
| 26223.2411 | 3.5 | 18.36 | -81% | LiDAR ridge implausible for a 2.0-story house (tree or neighbour in the footprint) | [image](results/overlays/26223.2411_mly.jpg) |
| 45282.4022 | 6.37 | 29.15 | -78% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/45282.4022_mly.jpg) |
| 25024.5705 | 7.2 | 27.1 | -73% | LiDAR ridge implausible for a 1.5-story house (tree or neighbour in the footprint) | [image](results/overlays/25024.5705_mly.jpg) |
| 45213.2007 | 3.89 | 14.19 | -73% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/45213.2007_mly.jpg) |
| 45182.0324 | 3.91 | 14.2 | -72% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/45182.0324_mly.jpg) |
| 45283.2913 | 2.97 | 9.73 | -69% | wall base hidden (cars / bushes) - camera height assumed | [image](results/overlays/45283.2913_mly.jpg) |
| 25032.1215 | 6.6 | 21.15 | -69% | LiDAR ridge implausible for a 2.0-story house (tree or neighbour in the footprint) | [image](results/overlays/25032.1215_mly.jpg) |
| 45211.1633 | 3.73 | 11.47 | -67% | LiDAR ridge implausible for a 1.5-story house (tree or neighbour in the footprint) | [image](results/overlays/45211.1633_mly.jpg) |
| 44042.1426 | 4.59 | 13.16 | -65% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/44042.1426_mly.jpg) |

## assessor photo

### Ruler set

| Object | Size used | Visible on (houses) | Big enough on | Usable as ruler on | Source |
|---|---|---|---|---|---|
| front_door | height 203.2 cm (+-4.0%) | 89 | 72 | 61 | 36 x 80 in (3/0 x 6/8) is the most common US residential entry door |
| garage_door | height 213.4 cm (+-5.0%) | 58 | 56 | 49 | 7 ft is the standard residential garage door height; widths 8/9 ft single, 16 ft double |
| stair_riser | height 18.4 cm (+-10.0%) | 60 | 21 | 0 | IRC R311.7.5.1: riser at most 7-3/4 in; 7-7.75 in typical |
| brick_course | repeat 6.8 cm (+-2.0%) | 28 | 17 | 5 | BIA Technical Note 10: 3 courses of modular brick = 8 in https://gobrick.com/media/file/10 |
| house_number | height 10.2 cm (+-25.0%) | 29 | 6 | 3 | IRC R319.1 requires address numbers at least 4 in high (often 4-6 in) |
| railing_guard | height 91.4 cm (+-10.0%) | 48 | 43 | 42 | IRC R312.1.2 guard height at least 36 in (42 in in some states) |

### Coverage (houses with a number, of 100)

| Measurement | Houses |
|---|---|
| ridge height (ruler) | 94 |
| eave height (ruler) | 94 |
| front width (ruler) | 94 |
| front door size | 64 |
| garage door size | 51 |
| window size | 94 |

### Height accuracy vs LiDAR ridge

| Method | n | median abs error m | median abs error % | 90th pct error % | median signed m | Spearman |
|---|---|---|---|---|---|---|
| ruler, raw (this work) | 94 | 1.06 | 19% | 68% | -1.03 | +0.48 |
| ruler, raw (this work), LiDAR-plausible houses | 77 | 0.58 | 11% | 49% | -0.54 | +0.59 |
| ruler, set-back corrected (this work) | 94 | 0.86 | 16% | 64% | -0.33 | +0.48 |
| ruler, set-back corrected (this work), LiDAR-plausible houses | 77 | 0.71 | 13% | 44% | +0.23 | +0.59 |
| baseline door ruler | 83 | 2.00 | 35% | 76% | -1.93 | +0.28 |
| baseline door ruler, LiDAR-plausible houses | 68 | 1.60 | 30% | 58% | -1.52 | +0.44 |

Eave height vs LiDAR eave (LiDAR eave is rough):

| Method | n | median abs error m | median abs error % | 90th pct error % | median signed m | Spearman |
|---|---|---|---|---|---|---|
| asr_R_eave_m | 94 | 0.76 | 24% | 55% | -0.72 | +0.26 |

### Stories vs assessor (1 / 1.5 / 2 story houses; split level excluded)

Correct: **73%** of 85 houses (from `asr_R_stories_cal`; thresholds from the README's ridge ranges, not fitted). Rows = assessor, columns = measured:

| assessor \ measured | 1.0 | 1.5 | 2.0 |
|---|---|---|---|
| 1.0 | 43 | 2 | 1 |
| 1.5 | 7 | 7 | 5 |
| 2.0 | 4 | 4 | 12 |

### Front width

| Compared with | n | median abs error m | median abs error % | 90th pct % | median signed m | Spearman |
|---|---|---|---|---|---|---|
| footprint long side | 94 | 2.60 | 16% | 58% | -2.31 | +0.63 |
| footprint short side | 94 | 3.97 | 36% | 94% | +2.64 | +0.37 |

### Component sizes (median, IQR) vs standard

| Component | n | width cm | height cm | standard |
|---|---|---|---|---|
| front_door | 64 | 75 (42-96) | 165 (112-201) | 91 x 203 cm (36 x 80 in) |
| garage_door | 51 | 235 (133-395) | 186 (116-231) | 244/274 or 488 wide x 213 cm high |
| window | 94 | 80 (60-121) | 95 (72-118) | no standard |

A ruler object is sized with the OTHER rulers only (leave-one-out), never with itself.

### 10 worst houses

| House | Measured m | LiDAR m | Error | Why | Overlay |
|---|---|---|---|---|---|
| 45282.4022 | 5.72 | 29.15 | -80% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/45282.4022_asr.jpg) |
| 45333.0706 | 10.6 | 5.95 | +78% | over-read: outline includes trees / neighbour | [image](results/overlays/45333.0706_asr.jpg) |
| 45172.0501 | 2.04 | 7.54 | -73% | under-read: ridge hidden or set far back | [image](results/overlays/45172.0501_asr.jpg) |
| 45213.2007 | 4.08 | 14.19 | -71% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/45213.2007_asr.jpg) |
| 25024.5705 | 7.81 | 27.1 | -71% | LiDAR ridge implausible for a 1.5-story house (tree or neighbour in the footprint) | [image](results/overlays/25024.5705_asr.jpg) |
| 36314.0718 | 1.53 | 5.19 | -71% | under-read: ridge hidden or set far back | [image](results/overlays/36314.0718_asr.jpg) |
| 45143.0803 | 1.34 | 4.49 | -70% | under-read: ridge hidden or set far back | [image](results/overlays/45143.0803_asr.jpg) |
| 25031.0412 | 4.93 | 14.32 | -66% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/25031.0412_asr.jpg) |
| 44042.1426 | 4.55 | 13.16 | -65% | LiDAR ridge implausible for a 1.0-story house (tree or neighbour in the footprint) | [image](results/overlays/44042.1426_asr.jpg) |
| 25032.1215 | 7.51 | 21.15 | -64% | LiDAR ridge implausible for a 2.0-story house (tree or neighbour in the footprint) | [image](results/overlays/25032.1215_asr.jpg) |

