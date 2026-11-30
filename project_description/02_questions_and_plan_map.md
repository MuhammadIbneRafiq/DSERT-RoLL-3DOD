# 02 · Research questions and how the plan maps onto them

## The two questions

- **RQ1. Does it work?** Does a radar detector initialised from LiDAR-pretrained weights beat the same architecture trained from scratch on the same radar data?
- **RQ2. How to use it well?** How can the representations in LiDAR-pretrained weights be used effectively to train radar encoders?

RQ1 is a yes/no with a number. RQ2 is "under which conditions, through which parts, in which way".

## Sub-questions

| ID | Sub-question | Parent |
|---|---|---|
| Q1.1 | With correct radar inputs, is LiDAR init > scratch, over 3 seeds? | RQ1 |
| Q1.2 | Does it hold for 2+ detectors and 2+ datasets? | RQ1 |
| Q1.3 | Is the gain LiDAR *knowledge*, or just a better starting scale / more training? (controls) | RQ1 |
| Q2.1 | Which error type improves: recall, ranking or localisation? | RQ2 |
| Q2.2 | Which objects improve: distance, points per box, standing vs moving, weather? | RQ2 |
| Q2.3 | Which layers carry the gain: early, late, head? Full vs encoder-only transfer? | RQ2 |
| Q2.4 | How should radar-only channels (Doppler, power) enter a LiDAR-initialised network? | RQ2 |
| Q2.5 | How does the gain change with the amount of radar labels? | RQ2 |

## Map of earlier plan items and known problems

| Item from the earlier plan / slides | What it is | Question it serves | Status |
|---|---|---|---|
| Doppler fed into the LiDAR intensity slot; power unused | Input bug | Precondition for all | Fix in Phase 0 |
| Doppler not ego-compensated | Input bug | Precondition; Q2.2 standing cars | Fix in Phase 0 |
| Our VoxelNeXt radar scratch < DSERT-RoLL paper numbers | Baseline gap | Precondition for Q1.1 | Phase 0 gate |
| Reproduce LEROjD on VoD with PointPillars | Comparability | Q1.2 | Phase 0 |
| Corrected scratch vs LiDAR-init, 3 seeds | Core result | Q1.1, Q1.2 | Phase 1 |
| Shuffled LiDAR weights | Control | Q1.3 | Phase 1 |
| Longer scratch (matched epochs) | Control | Q1.3 | Phase 1 |
| Full transfer (heads too) vs encoder-only | Transfer scope | Q2.3 | Phase 1 |
| Separate Doppler path / zero-init new channels | Channel interface | Q2.4 | Phase 1 |
| "Gain is ranking, not recall" (358 more / 338 fewer frames) | Hypothesis | Q2.1 | Phase 2 test |
| Standing vs moving vehicle AP | Slice | Q2.2 | Phase 2 |
| Weather gains (+9.6 heavy snow) | Slice, may be a proxy | Q2.2 | Phase 2, conditional |
| Label fractions 10 / 25 / 50 / 100 % | Data regime | Q2.5 | Phase 2 |
| Freeze early layers vs fine-tune all | Transfer scope | Q2.3 | Phase 2 |
| LEROjD thinning, distillation, height supervision | Methods | Phase 3 candidates | **Not yet.** Chosen at gate G2 |
| Duplicates / NMS | Hygiene | None | Fix quietly, keep protocol |
| Pedestrian / cyclist near zero on DSERT-RoLL radar | Limitation | Q1.2 | Measure on VoD instead (radar ped/cyc AP is usable there) |

## What is out of scope (for now)

- A new radar detector architecture.
- Radar tensors (RTNH-style). We stay with radar point clouds.
- Fusion at inference. Inference is radar-only.
- Height/z refinement as a contribution. It is a radar-detection problem more than a transfer problem.
