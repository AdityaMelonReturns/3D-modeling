# 3D-modeling

Three projects, each keeping only its final version plus one README that tells the whole story
(the problem, every earlier approach and why it was replaced, how the final version works, results, how to run).

| Project | Folder | What it does |
|---|---|---|
| Defect measurement | [`Defect_Measurement/defect_measurement`](Defect_Measurement/defect_measurement) | measure house defects (holes, cracks, rot, peeling paint, leaning railings) in cm from one photo, with a ruler or standard building parts as the scale |
| Exterior measurement | [`Defect_Measurement/exterior_measurement`](Defect_Measurement/exterior_measurement) | measure house exteriors (doors, windows, garage doors, eave and ridge height, front width) with natural-object rulers + SAM3, validated against LiDAR |
| 3D model | [`3D_Model`](3D_Model) | 3D point cloud + mesh of a defect from a few photos (Qwen3-VL + SAM2 + DA3) |
| Irradiance | [`irradiance`](irradiance) | solar exposure, driving rain and time-of-wetness per house surface |

Not in git: model checkpoints, zips, and the exterior project's photos (internal / CC BY-SA) - see each README.
