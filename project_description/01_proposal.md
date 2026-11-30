# 01 · Proposal

## 1. What problem does the question address?

Radar-only 3D detection is weak because radar training data is scarce.

- 4D radar is cheap, works in bad weather and measures speed directly (Doppler).
- But labelled 4D radar datasets are small. VoD has 8,693 frames. DSERT-RoLL has about 22k.
- Radar point clouds are also sparse and noisy. Detectors trained from scratch on them stay far behind LiDAR.
  On DSERT-RoLL, radar-only VoxelNeXt reaches 25 Vehicle AP in clear weather; LiDAR reaches about 86.
- Every radar dataset with labels also records LiDAR. LiDAR detectors are mature and pretrained weights exist.

So the problem is: **radar encoders start from nothing, while a closely related sensor already has good encoders.**

## 2. Why is a solution needed despite existing approaches?

People already use LiDAR to help radar. But none of them answers our question.

| Line of work | What it does | Why it does not answer RQ1/RQ2 |
|---|---|---|
| LEROjD (ECCV 2024), LEROjD++ (RadarConf 2026) | Multi-stage training: LiDAR, then thinned LiDAR, then radar. LEROjD++ adds RCS / v_r pseudo-features and learned thinning | One dataset (VoD), mainly one model (PointPillars), mAP only. Plain LiDAR init is one baseline row, never explained. Plain init lost 1.8 mAP at short range |
| Distillation: SCKD (AAAI 2025), RadarDistill (CVPR 2024) | A LiDAR (or fusion) teacher guides a radar student during training | Needs a teacher and paired data at training time. RadarDistill also starts from LiDAR weights but never isolates that effect |
| Densification / denoising: CORENet, R2LDM, 4D-RaDiff | LiDAR supervises cleaner or denser radar points | Changes the input, not the encoder. Car gains are small |
| Pseudo-radar pretraining: CLLAP | Turns LiDAR into pseudo-radar and pretrains radar-camera fusion | Radar-camera fusion, not radar-only |
| Cross-modal MAE (TU Dortmund, IEEE Access 2026) | Masked radar reconstructs LiDAR, then fine-tune | Self-supervised, same group, VoD-centred |

The gap:

- **Nobody isolates LiDAR initialisation.** It is used inside other methods, but its own effect is unknown.
- **Nobody explains it.** No paper says *where* the gain comes from (which objects, which error type, which layers).
- **Nobody tests it broadly.** No study covers several datasets, several detectors and adverse weather.
- **Nobody reports label efficiency.** No LiDAR→radar paper shows a label-fraction curve.
- **Nobody controls for "it's just a better starting point".** Random-but-well-scaled weights or longer training could explain the gain.

## 3. How does it help the community move towards a radar-pretrained encoder?

A radar foundation encoder needs to know what can be borrowed from LiDAR and what must be learned from radar.

- If LiDAR weights carry real, reusable knowledge, radar pretraining can **start from LiDAR** instead of from zero.
- The label-fraction curve tells you **how many radar labels LiDAR init saves.**
- The layer and channel analysis tells you **which parts to transfer, which to freeze and which to learn fresh** (geometry vs Doppler / power).
- It is cheap: no teacher at training time, no new architecture. Anyone with a LiDAR checkpoint can use it.

## 4a. Why does this matter in the scarce-radar setting? Model change or training technique?

Radar data is scarce, so **every method that saves labels matters more than in LiDAR.**

Two ways to improve radar detection:

| | New model (architecture) | Better way to train / pass in the data (technique) |
|---|---|---|
| Example | SMURF, MAFF-Net, AS-Det | LEROjD, distillation, LiDAR init |
| Helps | One detector | Any detector that shares the input interface |
| Shelf life | Until the next architecture | Carries over to new architectures |
| Fits a "foundation encoder" goal | Weakly | Directly: it is about reusable weights |

**Our pick: a training technique, with only minimal interface changes.**
LEROjD++ argues the same: its selling point is that it works without architectural changes.
An architecture change is fine when transfer needs it, for example giving Doppler its own input weights.
But the claim must stay "this is how to transfer", not "this is a new detector".

## 4b. How did others approach LiDAR → radar transfer, and why is our work needed?

- LEROjD found that **plain LiDAR init can hurt** (−1.8 mAP short range). The field then moved to curricula and distillation.
- So the simplest, cheapest option was dropped **before anyone understood why it fails or succeeds.**
- Our v0 runs show a gain on DSERT-RoLL. But the inputs were mismatched. So the honest answer to RQ1 is still open.

Our work is needed because:

1. It answers RQ1 **properly**: fixed inputs, published baselines matched, 3 seeds, 2+ models, 2+ datasets, controls.
2. It answers RQ2 with **evidence, not guesses**: which channels, which layers, which data regime.
3. It gives **the first breakdown** of transfer by error type (recall vs ranking vs localisation), by object state (standing vs moving) and by weather.
4. Its findings decide **which method is worth building** (Phase 3), instead of picking one blindly.

## 5. Working claim (to be tested, may change)

> LiDAR initialisation transfers geometry (shape) knowledge to radar. It mainly improves score ranking, not recall, and it helps most when radar labels are scarce. It fails where radar loses geometry, such as standing cars. Giving radar-only channels (Doppler, power) their own path makes the transfer reliable.

Each part of this sentence is one experiment in [07_experiments.md](07_experiments.md). If an experiment says no, the claim changes.
