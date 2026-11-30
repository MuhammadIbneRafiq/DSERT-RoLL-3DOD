# 08 · Controls: is the gain really LiDAR knowledge?

A LiDAR-initialised model differs from a scratch model in three ways at once:

1. its weights hold **LiDAR knowledge** (what we want to claim);
2. its weights have **good scale and statistics** (any trained network has this);
3. it has had **more total training** (20 LiDAR epochs + 20 radar epochs).

Controls pull these apart.

## C1. Shuffled LiDAR weights ("randomised LiDAR weights")

- Take the LiDAR checkpoint. Inside every tensor, randomly permute the values.
- Each layer keeps the same mean, spread and scale. The learned structure is destroyed.
- Fine-tune on radar exactly like the real LiDAR init.

| Result | Meaning |
|---|---|
| Shuffled ≈ scratch, LiDAR init > both | The gain is **LiDAR knowledge**. Strongest outcome |
| Shuffled ≈ LiDAR init > scratch | The gain is **weight scale / optimisation**, not knowledge |
| In between | Both play a role. Report the split |

Variant: per-tensor Gaussian with the same mean and std. Same idea.

## C2. Longer scratch (matched training)

- Train radar from scratch for 40 epochs (20 + 20, matching LiDAR pretrain + fine-tune).
- Better: also a "radar → radar" run: scratch radar checkpoint, fine-tuned again for 20 epochs.
- If the gap to LiDAR init closes, the gain was mostly extra training (He et al. 2019 found pretraining mainly speeds up convergence when the target data is large).

## C3. Full transfer vs encoder-only

What it means:

- A detector = **encoder** (voxel feature layer, 3D sparse backbone, BEV backbone) + **head** (heatmap, box regression, second stage).
- In v0 we copied only the encoder: 226 of 385 tensors for the paper model, 217 of 272 for VoxelNeXt. The heads started random.
- Full transfer = also copy the heads (`--pretrained_scope all`).

Why test it:

- LEROjD transfers the whole detector. Comparisons are only fair if we know what we copied.
- The heads hold "what a car looks like in BEV" and score calibration. If the gain is in ranking, the head may matter.

| Result | Meaning |
|---|---|
| Full > encoder-only | Head knowledge transfers too; report full as default |
| Full ≈ encoder-only | Knowledge sits in the encoder |
| Full < encoder-only | LiDAR heads are miscalibrated for radar (different score / density); reset heads |

## C4. Partial transfer by depth (Q2.3)

- Copy only early blocks; copy only late blocks; freeze the first N blocks.
- Shows which depth carries the transferable knowledge.

## C5. Label fractions (Q2.5)

- Train scratch and LiDAR init on 10, 25, 50, 100 % of radar training frames (same subset for both, fixed by seed).
- Plot the **gap** (init − scratch), not just the two lines.

| Gap as labels shrink | Meaning |
|---|---|
| Grows | LiDAR weights replace radar labels. Foundation-model story |
| Constant | LiDAR gives something radar data cannot (shape prior) |
| Shrinks / negative | Mismatch dominates when data is scarce |

- Also plot the gap against the **absolute number** of labelled frames, so VoD and DSERT-RoLL share one x-axis.
- Start with 10 % and 100 % only. Fill in 25 / 50 % if the gap differs.
- Basis: He et al. 2019 (ImageNet pretraining), LiDAR SSL papers (e.g. R-MAE 20 % / 100 %), Image2Point (few-shot gains), radar SSL (Schwarzer et al.: +4.9 at 1 % labels vs +3.3 at 100 %). No LiDAR→radar paper reports this curve.

## What these controls do NOT test

- Sensor density differences between datasets. That is a separate axis: AP by points-per-box bins, or thinning the radar input. Label fractions change the amount of labels, not the sensor.
