# 04 · Models (established detectors only)

Our claim is relative: LiDAR init vs scratch, same architecture, same data. So we need standard, reproducible detectors with published numbers, not the best detector.

| Model | Family | Where it was used on radar | Why it is in |
|---|---|---|---|
| **PointPillars** (CVPR 2019) | Pillars, BEV 2D CNN, anchor head | VoD paper; LEROjD; LEROjD++ (radar-only 47.80 mAP on VoD) | Direct comparison with LEROjD / LEROjD++. Light, fast, a standard radar baseline |
| **VoxelNeXt** (CVPR 2023) | Fully sparse voxels, centre-based, NMS-light | DSERT-RoLL paper Table 4 (radar-only) | Second family. Published DSERT-RoLL radar numbers to match. Runs on both LiDAR and radar |
| **HEDNet** (NeurIPS 2023) | Sparse encoder-decoder, centre-based | DSERT-RoLL paper Table 4 (radar-only) | Official DSERT-RoLL radar baseline. Public code. Tests a third backbone |

## Dropped or optional

- **DSERT-RoLL "paper model" (CenterPoint + LoGoHead single-sensor)**: dropped from the main results. It is our own cut of the fusion model, with no published single-sensor numbers. Keep v0 numbers as an internal note.
- **SECOND**: used by SCKD. LEROjD++ calls it a weak backbone. Not needed.
- **Radar-specific detectors** (MAFF-Net, SMURF, AS-Det, RadarPillars): optional later, to ask "does LiDAR init help a radar-native design?" Only parts shared with a LiDAR model can take LiDAR weights. MAFF-Net has public code with VoD configs.
- **RTNH**: radar-tensor model; does not take LiDAR weights naturally.

## How to defend the choice (one paragraph for the paper)

> We use PointPillars for direct comparison with LEROjD and LEROjD++ on VoD, and VoxelNeXt and HEDNet, the radar-only baselines of the DSERT-RoLL benchmark, to test sparse centre-based detectors. All three accept multi-channel point features and run unchanged on LiDAR and radar, so LiDAR checkpoints load into the radar models without architectural changes.

## Caveat on variety

VoxelNeXt and HEDNet are both sparse, centre-based detectors. PointPillars gives the real contrast (pillars, dense BEV, anchors). If compute is short, keep PointPillars + VoxelNeXt and run HEDNet on DSERT-RoLL only.

## What "transfer" copies, per model (from our logs)

- Paper model, encoder scope: 226 of 385 tensors copied, 159 left at init (heads incl. the LoGoHead second stage).
- VoxelNeXt, encoder scope: 217 of 272 tensors copied, 55 left at init (the head).
- `--pretrained_scope all` copies the heads too. See [08_controls.md](08_controls.md).
