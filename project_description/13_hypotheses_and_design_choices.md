# 13 · Hypotheses, controls and design choices (keep these in mind while writing)

## How the questions lead to a problem, then a solution

1. **Trust it (Phase 0).** Right radar inputs; published scratch numbers matched. *Breaks if* inputs are wrong or the baseline is weak.
2. **Does it work? (RQ1).** LiDAR init vs scratch, with controls and 3 seeds. *Breaks if* there are no controls or only one seed.
3. **Where and how? (RQ2).** Error types, slices, channel interface, label fractions. *Breaks if* slices are too small to trust.
4. **The problem (gate G2).** Name the failure, e.g. ranking or standing cars. *Breaks if* steps 1–3 were run wrong.
5. **The solution (Phase 3).** One method aimed at that failure, tested on 2 models × 2 datasets. *Breaks if* it is chosen before step 4.

Each step is only as good as the one before it. A method built on a wrong diagnosis fixes the wrong problem.

## Hypotheses

| | Hypothesis | Why we think so | Test | If false, we… |
|---|---|---|---|---|
| H1 | LiDAR init beats scratch once the radar input is right | v0 gain +1.4 to +3.3 Vehicle AP | E1.1–E1.3, 3 seeds | report that the first gain was an input artefact |
| H2 | The gain is LiDAR knowledge, not starting scale or extra training | Not tested yet | C1 shuffled weights, C2 longer scratch | reframe it as an optimisation effect |
| H3 | The gain comes from ranking, not recall | Per-frame counts barely changed (358 more / 338 fewer) while AP rose | E2.1 oracle re-ranking, recall | look at density and features instead |
| H4 | Geometry transfers; Doppler and power need their own path | Doppler means something different from intensity | E2.3 IF-0 … IF-3 | keep plain initialisation |
| H5 | The gain grows as radar labels shrink | ImageNet and radar SSL results | C5 label fractions | drop the label-efficiency claim |
| H6 | Standing cars improve once Doppler is compensated and has its own path | Standing cars 0.026 → 0.042 AP in v0 | E2.2 + E2.3 | target standing cars with the method |

## Controls: the doubt each one removes

| Control | The doubt | The result tells us |
|---|---|---|
| C1 Shuffled LiDAR weights | Is the gain independent of the model's starting scale, or is it the LiDAR information itself? | Matches LiDAR init → scale, not knowledge |
| C2 Longer scratch (40 epochs) | LiDAR init trains 20 + 20 epochs; scratch only 20 | Gap closes → it was extra training |
| C3 Full vs encoder-only | v0 copied only the encoder (226 of 385 tensors) | Which part holds the knowledge |
| C4 Early vs late blocks | We don't know which depth holds what transfers | Which depth carries it |
| C5 Label fractions | One data size hides how many labels LiDAR saves | How many radar labels LiDAR replaces |

## Design choices: what each one protects against

| Choice | Without it… | So that… |
|---|---|---|
| Fix the radar input first | Doppler sits in the intensity slot; the mismatch is in every number | RQ1 is answered on a fair input |
| Match published scratch numbers (G1) | A weak baseline inflates any gain | Gains are measured over a trusted baseline |
| Zero-init the new channels (IF-1) | Copied intensity weights may misread Doppler and power | Only shared geometry is transferred |
| 3 seeds, mean ± std | Seeds differ by up to ±4 AP per weather | We know if a gain is real |
| 2 models × 2 datasets | One setup can be a fluke of that model or data | The claim is general |
| Diagnose before choosing a method | We may fix the wrong failure | The method targets the measured problem |

## Literature placement

- Slide "How has LiDAR been used…": only LiDAR → radar work that trains the radar encoder (LiDAR initialisation, distillation, cross-modal pretraining). Densification is left out: it changes the radar input, not the encoder.
- Label-fraction literature (He et al. 2019, R-MAE, Image2Point, Schwarzer et al. 2025) goes on the label-fraction slide and in the method section, as the basis for the experiment design. It is not LiDAR → radar work.
