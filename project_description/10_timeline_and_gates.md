# 10 · Timeline and decision gates (to 7 March 2027, 50 % time)

| Weeks | Dates | Phase | What | Gate at the end |
|---|---|---|---|---|
| W1 | 26 Nov – 2 Dec | 0 | E0.1 channel check, Doppler compensation, VoD + LEROjD repo setup, Kaggle job scripts | — |
| W2–3 | 3 – 16 Dec | 0 | E0.2 input choice, E0.3 DSERT-RoLL baseline match, E0.4 VoD PointPillars | **G1** (16 Dec) |
| W4–6 | 17 Dec – 9 Jan | 1 | E1.1 Batch A, E1.2 Batch B, E1.3 VoD, E1.4 controls (holiday weeks: queue long runs) | — |
| W7–8 | 10 – 23 Jan | 2 | E2.1–E2.2 analysis (no training), E2.3–E2.5 runs; lit pass 2 | **G2** (~23 Jan) |
| W9–12 | 24 Jan – 20 Feb | 3 | One method; compare with LEROjD / LEROjD++ on VoD + DSERT-RoLL | **G3** (~13 Feb) |
| W13–14 | 21 Feb – 7 Mar | — | Writing; lit pass 3; arXiv re-check; figures | Submit |

## Gates

**G1 — Pipeline trusted? (16 Dec)**
- Pass: radar scratch matches published numbers within ~1–2 AP (DSERT-RoLL VoxelNeXt; VoD PointPillars 47.8).
- Fail: fix config before anything else. Transfer results on a broken baseline are not publishable.

**G2 — When do methods start? (~23 Jan, meeting with Daan and Hamza)**
This is the "when to target methods" point. Bring:
- the Phase 1 table (RQ1 + controls),
- the error-type and slice breakdown,
- the label-fraction 10 % / 100 % result.
Decide one method direction from the table in 07 (Phase 3). Also decide: ICCV or a fallback venue.

**G3 — Does the method work? (~13 Feb)**
- Pass: beats plain LiDAR init on 2 datasets and 2 models, beyond seed spread.
- Fail: write the analysis paper (Phase 1 + 2 findings), with the method as a negative / partial result.

## Rules

- Only start a run if you can write its "if yes / if no" line.
- Long runs (LiDAR pretraining, 40-epoch scratch) go on Snellius; 3-seed radar runs can go on Kaggle.
- Log every run in `run_matrix.csv` with status and result.
