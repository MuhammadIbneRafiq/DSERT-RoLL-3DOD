# 05 · Benchmarks and metrics

Never change a dataset's official protocol. Report extra analysis next to it, not instead of it.

| Dataset | Official metric | Report |
|---|---|---|
| VoD | AP per class (Car IoU 0.5, Pedestrian 0.25, Cyclist 0.25), mAP over classes; "entire annotated area" and "driving corridor" (as in LEROjD++) | mAP_EA, mAP_DC, per class |
| DSERT-RoLL | Waymo-style AP; Vehicle 3D IoU 0.5, Pedestrian / Bike 0.3; X in [0, 70] m | Overall, per weather (6), per lighting (4) |
| MAN TruckScenes | Devkit mAP and NDS (centre-distance matching) | mAP, NDS, per class |

## Published numbers we must match first (scratch, radar-only)

| Dataset | Model | Published | Ours (v0) |
|---|---|---|---|
| VoD | PointPillars | 47.80 mAP_EA (LEROjD++ Table I) | not run yet |
| DSERT-RoLL | VoxelNeXt, Vehicle AP Clear / Fog / L.Rain / H.Rain / L.Snow / H.Snow | 25.0 / 44.0 / 48.8 / 27.9 / 37.4 / 32.8 | 23.4 / 38.8 / 43.0 / 31.2 / 36.4 / 18.4 |
| DSERT-RoLL | HEDNet, same order | 24.1 / 43.5 / 41.2 / 28.6 / 31.3 / 25.7 | not run yet |

Our v0 VoxelNeXt radar is below the paper in 5 of 6 weathers, by 14 points in heavy snow. Likely causes: input channels, Doppler handling, epochs or config. **Gate G1: match within about 1–2 AP before any transfer claim.**

## Statistics

- 3 seeds per setting. Report mean ± std.
- Call a difference real only if it is larger than the seed spread, and holds on 2 datasets and 2 models.
- For per-weather or per-slice numbers, bootstrap over frames for confidence intervals. Small splits (heavy snow ~216 test frames) are noisy.

## Extra analysis (on top of the official metric)

- Error type: recall at fixed IoU; oracle re-ranking of scores (ranking ceiling); matched-box errors in x, y, z, size, yaw.
- Slices: distance bins, points per box, standing vs moving (compensated speed < 0.5 m/s), weather, lighting.
