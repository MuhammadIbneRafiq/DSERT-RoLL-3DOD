# 07 · Experiments (no methods yet)

Every experiment has: the question it answers, the runs, what we expect, and what we do next either way.
All training runs: 3 seeds unless marked. Default radar input = the winner of E0.2. Default transfer interface = IF-1 (x, y, z weights copied, new radar channels zero-init), unless the experiment varies it.

---

## Phase 0 — Fix the input, match published baselines (precondition)

### E0.1 Channel inspection and Doppler check (no training)
- **Question:** What fields does DSERT-RoLL radar store? Is Doppler already ego-compensated?
- **Do:** `channel_stats.py --sensors livox radar`; Doppler of static background points vs −v_ego·cos(azimuth).
- **Expect:** fields include Doppler and power; Doppler is raw (not compensated).
- **If yes:** implement compensation. **If no (already compensated):** skip compensation, note it.

### E0.2 Radar input choice (VoxelNeXt, DSERT-RoLL, scratch)
- **Question:** Which radar input gives the best scratch detector?
- **Runs:** CH-a … CH-e, 1 seed each (5 runs), then the winner × 3 seeds.
- **Expect:** compensated Doppler + power (CH-d or CH-e) wins. v0 input (CH-b) is worse.
- **If yes:** freeze that input. **If no:** use the winner anyway; note that compensation did not help.

### E0.3 Match DSERT-RoLL radar-only baselines (gate G1)
- **Question:** Does our VoxelNeXt radar scratch reach the paper's Table 4 (Clear 25.0, Fog 44.0, H.Snow 32.8)?
- **Runs:** part of E0.2 (winner × 3 seeds).
- **If within ~1–2 AP:** pipeline trusted. **If not:** diff our config against the paper's (epochs, range, voxel size, channels, sweeps). Do not start transfer runs until fixed.

### E0.4 Reproduce VoD PointPillars (gate G1)
- **Question:** Does our VoD pipeline give radar-only PointPillars ≈ 47.8 mAP_EA (LEROjD++)?
- **Runs:** PointPillars radar scratch × 3. Optional: LEROjD MSTM from their public code × 1, to check we reach ≈ 49.4.
- **If yes:** VoD numbers comparable with LEROjD / LEROjD++. **If no:** align with the LEROjD repo configs first.

---

## Phase 1 — RQ1: does LiDAR init beat scratch? (clean answer)

### E1.1 VoxelNeXt on DSERT-RoLL (Batch A, 6 runs)
- Radar scratch × 3, radar LiDAR-init × 3. LiDAR checkpoints: reuse `vnx_livox_s1..s3`.
- **Expect:** a gain remains after the input fix (v0 was +1.4 Vehicle AP).
- **If gain > seed spread:** RQ1 = yes on this setup. **If ~0:** v0 gain was partly an input artefact; report it.

### E1.2 HEDNet on DSERT-RoLL (Batch B, 9 runs, Kaggle)
- LiDAR × 3, radar scratch × 3, radar LiDAR-init × 3. Radar input = E0.2 winner.
- Check radar scratch against the paper's HEDNet numbers (Clear 24.1, Fog 43.5).
- **Purpose:** second detector on the same data.

### E1.3 PointPillars on VoD
- LiDAR × 1–3, radar scratch × 3 (from E0.4), radar LiDAR-init × 3.
- **Purpose:** RQ1 on the standard benchmark, next to LEROjD's "plain L→R" row.
- **Expect:** small gain or mixed (LEROjD saw −1.8 short range / +1.7 mid range). Our input fix may change that.

### E1.4 Controls (see 08_controls.md)
- C1 shuffled LiDAR weights × 3; C2 longer scratch (40 epochs) × 3. On VoxelNeXt/DSERT-RoLL and PointPillars/VoD.
- **Decides:** whether RQ1's "yes" is LiDAR knowledge or just a better starting point.

### E1.5 TruckScenes (optional)
- VoxelNeXt radar scratch vs LiDAR-init with corrected channels, × 3.

**Output of Phase 1:** one table. Rows: models × datasets. Columns: scratch, LiDAR init, shuffled, longer scratch. Mean ± std.

---

## Phase 2 — RQ2: where and how does it help?

### E2.1 Error-type breakdown (evaluation only, no training)
- **Question (Q2.1):** Is the gain recall, ranking or localisation?
- **Do:** recall at the official IoU; per-frame TP counts (v0: 358 more / 338 fewer / 2,262 same in Clear); oracle re-ranking (AP if scores were perfectly ordered); matched-box errors x / y / z / size / yaw.
- **v0 hint:** recall barely changed, AP rose → ranking.
- **If ranking:** LiDAR teaches the radar model to *judge* objects → later method: score / heatmap distillation. **If recall:** LiDAR teaches it to *see* → density / feature methods.

### E2.2 Slices (evaluation only)
- **Question (Q2.2):** Which objects gain? Distance, points per box, standing vs moving, weather, lighting.
- **v0 hint:** standing vehicles 0.026 → 0.042 AP (LiDAR 0.878). Bigger gains in fog and heavy snow.
- **Weather check:** bootstrap CIs; compare weather splits within the same distance / density bins. If the weather effect disappears, it was scene composition.

### E2.3 Channel interface (Q2.4)
- IF-0, IF-1, IF-2, IF-3 (see 06), each × 3, VoxelNeXt / DSERT-RoLL.
- **Expect:** IF-1 or IF-3 > IF-0. Standing cars may benefit once Doppler no longer fights the LiDAR weights.

### E2.4 Transfer scope (Q2.3)
- Encoder-only vs full (C3); early vs late blocks (C4); freeze first N blocks.
- **Expect:** early geometry layers carry most of the gain.

### E2.5 Label fractions (Q2.5)
- 10 % and 100 % first (scratch and LiDAR init, × 3), then 25 / 50 %. VoD + DSERT-RoLL, one model each.
- **Expect:** the gap grows as labels shrink.

**Output of Phase 2:** the evidence that picks the method. See gate G2 in 10_timeline_and_gates.md.

---

## Phase 3 — Method (chosen at gate G2, not now)

Candidates, each tied to a Phase 2 outcome:

| If Phase 2 shows… | Candidate |
|---|---|
| Gain is ranking | Score / heatmap distillation from the LiDAR teacher |
| Gain is in sparse / far objects | Density curriculum (LEROjD-style thinning) on top of LiDAR init |
| Separate channel path matters | Modality-aware transfer (geometry from LiDAR, Doppler / power learned fresh) as the method |
| Gain grows with fewer labels | Frame it as label-efficient radar pretraining; add unlabelled radar |
| Gain disappears under controls | Analysis paper: when and why LiDAR transfer fails |

Must be compared against LEROjD and LEROjD++ on VoD, and should combine with them (init + MSTM).
