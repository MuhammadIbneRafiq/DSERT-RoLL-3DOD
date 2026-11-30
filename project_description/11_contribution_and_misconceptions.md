# 11 · What counts as a contribution (and three misconceptions)

## Misconception 1: "A contribution must be a big architectural change"

Not true. Size of the change ≠ size of the contribution.

What reviewers actually judge:

1. **Is the claim new?** Nobody showed it before.
2. **Is it useful?** People building radar detectors would change what they do.
3. **Is it general?** It holds on several datasets and models.
4. **Is it convincing?** Seeds, controls, published baselines matched.

Examples:
- A one-line change (zero-init the Doppler weights) that is explained, works on 3 detectors and 2 datasets, and saves half the radar labels → **big** contribution.
- A new 5-module architecture that gains +0.5 mAP on one dataset → **small** contribution.
- "Rethinking ImageNet Pre-training" changed no architecture; it is a famous paper because of its controls and its clear claim.

What the earlier advice meant by "one clear claim + evidence + a fix that works": the paper needs a *story* (finding → explanation → fix), not necessarily a new network.

How to tell if your change is "big enough":
- Write the abstract as if it worked. Does the first sentence of the results sound surprising or useful?
- Would LEROjD's authors want to adopt it? If yes, it is big enough.

## Misconception 2: "The gain should get larger as radar data increases"

- Both lines (scratch and LiDAR init) go **up** with more radar data.
- The **gap** between them usually goes **down**: with lots of data, scratch catches up.
- A gap that stays large with few labels is exactly the "radar foundation encoder" argument.

## Misconception 3: "AP is just counts, so ranking can't matter"

- Precision and recall are counts, but counted **at a score cut-off**.
- AP sweeps all cut-offs, from the highest score down. So the order of boxes matters.
- Example: 3 real cars, 4 boxes (3 correct, 1 junk). Junk ranked last → AP 1.0. Junk ranked first → AP ≈ 0.64. Same boxes, same IoU labels.
- v0: fine-tuning finds about the same cars (358 frames more, 338 fewer, 2,262 same in Clear) but AP rises. So the gain is likely **ranking**. E2.1 tests this.

## On "could the gain come from just starting at random-ish weights?"

Yes, possible. That is what control C1 (shuffled LiDAR weights) tests. If shuffled weights give the same gain, the LiDAR knowledge is not what helps.

## On "pedestrians and cyclists are near zero — is that a limitation of the transfer?"

It is a limitation of DSERT-RoLL radar (too few points per pedestrian), not of the transfer. On VoD, radar PointPillars reaches about 38 Pedestrian and 67 Cyclist AP, so VoD is where we measure those classes.
