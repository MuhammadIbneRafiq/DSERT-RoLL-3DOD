# Project description: LiDAR → radar transfer for 3D object detection

SPS internship, Muhammad Ibne Rafiq. Supervisors: Daan de Geus, Hamza Alsharif (SPS), Mykola Pechenizkiy (M&CS).
Version: 25 Nov 2026. Target: ICCV submission, 7 March 2027.

## The question in one line

Do learned LiDAR point-cloud detection features transfer to radar point-cloud detection, and how do we use them well?

- **RQ1.** Does a radar detector initialised from LiDAR-pretrained weights beat the same architecture trained from scratch on the same radar data?
- **RQ2.** How can the representations in LiDAR-pretrained weights be used effectively to train radar encoders?

## Where we are

- First results (v0) show a small gain: +3.3 Vehicle AP on the DSERT-RoLL paper model, +1.4 on VoxelNeXt, +0.6 mAP on TruckScenes.
- **v0 has an input bug.** Raw Doppler went into the slot the LiDAR weights learned as intensity. Radar power was not used. Doppler was not ego-compensated.
- **v0 is not comparable yet.** Our VoxelNeXt radar-from-scratch scores below the DSERT-RoLL paper's own radar-only VoxelNeXt numbers.
- So the next step is not a method. It is: fix the input, match published baselines, then answer RQ1 cleanly.

## Files

| File | What it answers |
|---|---|
| [01_proposal.md](01_proposal.md) | The problem, why a solution is needed, who benefits, what is new vs the literature |
| [02_questions_and_plan_map.md](02_questions_and_plan_map.md) | How every planned item and known problem maps to RQ1 / RQ2 |
| [03_datasets.md](03_datasets.md) | VoD, DSERT-RoLL, MAN TruckScenes: what they are and why each is in |
| [04_models.md](04_models.md) | PointPillars, VoxelNeXt, HEDNet: where they were used and how to defend the choice |
| [05_benchmarks_and_metrics.md](05_benchmarks_and_metrics.md) | Metrics per dataset and the published numbers we must match |
| [06_radar_input_channels.md](06_radar_input_channels.md) | The channel bug, RCS vs power, ego compensation, the channel plan |
| [07_experiments.md](07_experiments.md) | Experiment cards: question, runs, expected result, "if yes / if no" |
| [08_controls.md](08_controls.md) | Shuffled LiDAR weights, longer scratch, full transfer, label fractions |
| [09_literature_review_plan.md](09_literature_review_plan.md) | When the lit review happens and how to judge relevance |
| [10_timeline_and_gates.md](10_timeline_and_gates.md) | Week-by-week plan with decision gates, including when methods start |
| [11_contribution_and_misconceptions.md](11_contribution_and_misconceptions.md) | What counts as a contribution; "big architecture change" myth; ranking vs recall |
| [12_questions_for_supervisors.md](12_questions_for_supervisors.md) | Decisions to take to Daan and Hamza |
| [run_matrix.csv](run_matrix.csv) | Every planned run, with seeds, compute and status |

## The rule for every run

Before a run, write one line: "If the result is X, I do A. If it is Y, I do B."
If you cannot write that line, do not start the run.
