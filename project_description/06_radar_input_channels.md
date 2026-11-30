# 06 · Radar input channels

## What went wrong in v0 (confirmed in the training logs)

- The LiDAR model's input is x, y, z + **intensity** (raw Livox intensity, no transform).
- The radar runs fed x, y, z + **raw Doppler** into that same 4th slot.
- Radar **power** was never used.
- Doppler was **not ego-compensated**. A parked car looks like it moves at minus your own speed.
- So the copied first-layer weights expected "reflectivity" and got "speed in m/s". Different meaning, different scale.

## What each channel means

| Channel | Sensor | Meaning | Closest LiDAR analogue |
|---|---|---|---|
| x, y, z | both | Position | Same. This is what transfers |
| intensity / reflectance | LiDAR | How much laser light comes back (surface reflectivity, angle) | — |
| RCS | radar (VoD, TruckScenes) | Radar cross section. Calibrated reflectivity of the target, roughly range-independent | Loosely intensity (both "how reflective") |
| power | radar (DSERT-RoLL) | Received signal power. Falls with range, so it is not RCS | Loosely intensity, after range correction |
| v_r (Doppler) | radar | Radial speed relative to the sensor | **None** |
| v_r compensated | radar | Radial speed with ego motion removed. Parked ≈ 0 | **None** |

LEROjD++ makes the same point: RCS has no direct physical relation to LiDAR intensity (a black corner reflector has high RCS but low LiDAR intensity). So even power/RCS → intensity slot is a guess to be tested, not a given.

## RCS vs power

- VoD and TruckScenes give **RCS**. DSERT-RoLL (RETINA-4FN) gives **power** (to confirm, see step 0).
- Power depends on range. A rough RCS proxy is power corrected for range: `power_dB + 40·log10(range)` (radar equation, R⁴).
- Test both on DSERT-RoLL scratch: raw power vs range-corrected power. Keep the better one.

## Ego compensation (DSERT-RoLL)

1. Check first: is the stored Doppler already compensated? Take static background points (far from all boxes). If their Doppler ≈ −v_ego · cos(azimuth), it is raw.
2. Ego velocity from consecutive frame poses in `label.pkl` (pose / timestamp).
3. `v_r_comp = v_r + v_ego · cos(azimuth)` in the radar frame (sign depends on the sensor convention; verify on static points: after compensation they should sit near 0).
4. Sanity plot: histogram of v_r_comp for background points (peak at 0) and for labelled moving cars.

## Channel plan (scratch first, then transfer)

**Step 0. Inspect.** Run `detection/tools/analysis/channel_stats.py --sensors livox radar` on DSERT-RoLL. Record the radar field names and value ranges.

**Step 1. Pick the radar input on scratch runs only** (VoxelNeXt, DSERT-RoLL, 1 seed each, then 3 seeds for the winner):

| ID | Radar input |
|---|---|
| CH-a | x, y, z |
| CH-b | x, y, z, v_r (raw) — this is v0 |
| CH-c | x, y, z, v_r_comp |
| CH-d | x, y, z, v_r_comp, power |
| CH-e | x, y, z, v_r_comp, range-corrected power |

Winner = **the frozen radar input** for every later run. Also compare with the paper's VoxelNeXt radar numbers.

**Step 2. How the extra channels enter a LiDAR-initialised network** (RQ2, Q2.4):

| ID | First layer | LiDAR weights go to |
|---|---|---|
| IF-0 | Same shape as LiDAR; radar 4th channel replaces intensity (v0 style) | all inputs |
| IF-1 | Copy x, y, z weights; **zero-init** the columns for Doppler and power | x, y, z only |
| IF-2 | Copy x, y, z weights; power gets the intensity weights; Doppler zero-init | x, y, z, power |
| IF-3 | Two stems: geometry stem from LiDAR, radar-feature stem from scratch, summed before the backbone | geometry stem |

Zero-init means the network starts as "LiDAR model on x, y, z" and learns to use Doppler and power gradually.

**Implementation note.** Adding channels changes the first layer's shape. Our loader then skips that tensor ("shape mismatch") and leaves it at random init. IF-1/IF-2 need a small loader change: build the new tensor, copy the matching columns, zero the rest.

## TruckScenes and VoD

- VoD: use x, y, z, RCS, v_r_compensated (+ time for 5-sweep accumulation), as is standard.
- TruckScenes: x, y, z, rcs, compensated vrel (check the devkit convention).
- LiDAR pretraining stays x, y, z, intensity in all cases. Only the radar side changes.
