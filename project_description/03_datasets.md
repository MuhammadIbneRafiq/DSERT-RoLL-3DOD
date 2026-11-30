# 03 · Datasets

All three record LiDAR and 4D radar at the same time, so we can pretrain on LiDAR and fine-tune on radar of the same scenes.

| | View-of-Delft (VoD) | DSERT-RoLL | MAN TruckScenes |
|---|---|---|---|
| Role | **Main benchmark.** Where LEROjD, LEROjD++ and SCKD report | **Adverse weather** + official radar-only baselines | **Second domain** (trucks, highways) |
| Venue | RA-L 2022 | CVPR 2026 | NeurIPS 2024 |
| Size | 8,693 frames | ~22k frames (our split: 16,042 train / 5,637 test) | our split: 20,907 train / 2,995 test |
| Radar | ZF FRGen21 | RETINA-4FN | Several radars per truck |
| Radar fields | x, y, z, RCS, v_r, v_r_compensated, time | x, y, z, Doppler, power (check with `channel_stats.py`) | x, y, z, vrel_x, vrel_y, rcs |
| LiDAR | 64-layer | Livox HAP (used), Ouster OS0-128 | Several |
| Conditions | Urban Delft, many pedestrians and cyclists | 6 weathers × 4 lighting | Highway, rural, urban; some bad weather |
| Classes we evaluate | Car, Pedestrian, Cyclist | Vehicle (+ Pedestrian, Bike near 0 on radar) | Devkit classes |
| Ego motion | Already compensated in v_r_compensated | Odometry / pose provided, compensation is ours to do | Ego poses provided |
| Published radar-only numbers | Many (PointPillars 47.80 mAP in LEROjD++) | RTNH, VoxelNeXt, HEDNet (paper Table 4) | Few |

## Why each one is in

- **VoD**: reviewers trust it. It lets us put our numbers next to LEROjD and LEROjD++ in one table. Radar pedestrian and cyclist AP is usable there (5-frame accumulation, close range), so we can measure them.
- **DSERT-RoLL**: the adverse-weather story and standing-car analysis. It has official radar-only baselines for VoxelNeXt and HEDNet, so it is not "our own setup".
- **TruckScenes**: shows the effect is not one-dataset. Optional if time runs short.

## Notes

- VoD radar: LEROjD and the VoD paper use 5 accumulated radar sweeps. Do the same.
- VoD test labels are not public. LEROjD++ evaluates on the official validation set. Follow LEROjD++, not the original LEROjD 80/20 re-split.
- DSERT-RoLL: the paper reports per weather and per lighting. Keep both.
- Optional extra: TJ4DRadSet (7,757 frames) if a third radar point-cloud dataset is needed.
