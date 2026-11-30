# 09 · Literature review plan

## When does the literature review come in? Before or after the model work?

Both. It happens in three short passes, each with a different job.

| Pass | When | Job | Output |
|---|---|---|---|
| 1. Setup | **Now** (this week, mostly done) | Baselines, protocols, channels, published numbers to match | 03–06 of this folder |
| 2. Targeted | **After Phase 2 diagnosis**, at gate G2 (~23 Jan) | Methods that fix the failure we found (e.g. ranking → distillation papers) | Shortlist of 2–3 methods for Phase 3 |
| 3. Writing | **Before writing** (late Feb) | Related work section; re-check arXiv for anything that scoops us | Related work + novelty check |

Why not all at the start: you don't yet know which failure you are fixing, so you can't tell which method papers matter. Reading everything first is how the exploratory phase never ends.

## How do we know a paper is relevant to our questions?

A paper is relevant if it answers **yes** to at least one:

1. Does it move knowledge from LiDAR to radar, with **radar-only inference**? → core related work.
2. Does it report numbers on **our datasets or models**? → baseline or comparison row.
3. Does it address the **failure mode** we measured (ranking, standing cars, sparse objects)? → method candidate (pass 2).
4. Does it give a **control or analysis method** we use (pretraining vs scratch, label efficiency, weight transfer across modalities)? → method / analysis citation.

If none: skim the abstract, log it, move on.

## Reading log

Keep one table (e.g. `research_notes/reading_log.md`): paper · venue · which of 1–4 · one-line takeaway · numbers we use.

## Core papers per bucket (already identified)

- **LiDAR → radar, radar-only inference:** LEROjD (ECCV 2024), LEROjD++ (RadarConf 2026), RadarDistill (CVPR 2024), SCKD (AAAI 2025), Cross-Modal MAE for 4D radar (IEEE Access 2026), CORENet (IROS 2025).
- **Datasets / baselines:** VoD (RA-L 2022), DSERT-RoLL (CVPR 2026), MAN TruckScenes (NeurIPS 2024); PointPillars, VoxelNeXt, HEDNet.
- **Pretraining analysis / controls:** He et al. "Rethinking ImageNet Pre-training" (ICCV 2019); Image2Point (ECCV 2022) for cross-modal weight transfer; R-MAE / LiDAR SSL label-fraction protocols.
- **Radar-specific inputs:** RadarPillars (Doppler decomposition), radar SSL (Schwarzer et al., RiCL).

## How to keep finding new ones

- Cited-by on LEROjD (Semantic Scholar listed 9 citing papers in Nov 2026) and on RadarDistill.
- Backward: LEROjD / LEROjD++ related-work sections.
- Graph tools: Connected Papers, Litmaps.
- Alerts: Google Scholar alert on "LEROjD"; arXiv search "4D radar" + "LiDAR" + "pretrain".
