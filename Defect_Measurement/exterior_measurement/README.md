# Exterior Measurement (natural-object rulers)

Measure house exteriors from a photo - door, window and garage-door sizes, house height (ground to eave, ground to
ridge), front width - using objects of known size as the ruler, validated against LiDAR and the assessor record.
Task: `data/TASK.md` (100 Spokane houses; street view + assessor photo each).

```mermaid
flowchart TD
  I["Street view + assessor photo"] --> S3["SAM3 (text prompts):<br/>house, roof, door, garage door, window,<br/>steps, railing, gutter, chimney, house number, brick..."]
  S3 --> RU["Ruler set: front door 80 in, garage door 7 ft,<br/>brick course, house number, railing 36 in"]
  S3 --> ST["House structure: ground / eave / ridge rows"]
  RU --> MR["R: ruler method (both images)"]
  ST --> MR
  ST --> MG["G: camera geometry (street view only)<br/>camera.json + assessor footprint"]
  MG --> K["learn ruler set-back correction<br/>(geometry vs ruler, never LiDAR)"]
  K --> MR
  MR --> V["Validate: LiDAR ridge/eave, assessor stories, footprint width"]
  MG --> V
  V --> REP["REPORT.md + results/ + overlays"]
```

## Run
```
# once, on a GPU pod (facebook/sam3 is gated - `hf auth login` first):
bash pod_setup.sh && python segment_sam3.py        # -> masks/
# then anywhere (CPU):
python run.py                                      # -> results/, REPORT.md
python tests/synthetic_house.py                    # self-check on a house of known size
```

| File | What |
|---|---|
| `extmeasure/library.py` | ruler objects with sizes + sources, SAM3 prompts, story ranges |
| `segment_sam3.py` | SAM3 segmentation, cached per image |
| `extmeasure/rulers.py` | usable-ruler filters, px/cm, combining (weighted median) |
| `extmeasure/house.py` | house structure, method R and G, components, overlays |
| `extmeasure/geometry.py` | camera rays, footprint distances, camera-height estimate |
| `run.py` | one command: measure all houses + REPORT.md |

Synthetic self-check (house of known size in a real camera): geometry reads eave 3.00 / ridge 5.01 m (truth 3.0 / 5.0),
door 91 x 204 cm (truth 91 x 203); ruler-only ridge reads 4.45 m - the set-back bias the calibration corrects.

Data notes: `data/` and `data_zip/` are not shared (assessor photos internal; Mapillary CC BY-SA 4.0).
20 houses have LiDAR ridges impossible for their story count (trees / neighbours) - reported with and without them;
20 houses are wider than the street-view photo, so their front width is not scored.
