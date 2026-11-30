# 12 · Questions for Daan and Hamza

1. **Main benchmark.** OK to make VoD the main benchmark (comparability with LEROjD / LEROjD++), with DSERT-RoLL for adverse weather and standing cars?
2. **Models.** PointPillars + VoxelNeXt + HEDNet. Is HEDNet worth the compute, given it is close to VoxelNeXt in design?
3. **v0 results.** Treat all v0 radar runs as superseded (wrong channels), and keep them only as an input-ablation note?
4. **Gate G1.** Our VoxelNeXt radar scratch is below the DSERT-RoLL paper's numbers (heavy snow 18.4 vs 32.8). Any known config difference (sweeps, epochs, channels)?
5. **When to start methods.** Proposed gate G2 around 23 January, after Phase 1 + 2. Agree?
6. **Venue.** ICCV (7 March) if G2 and G3 pass; what is the fallback?
7. **Compute.** Snellius for LiDAR pretraining and 40-epoch controls, Kaggle for 3-seed radar runs. Enough?
8. **Pedestrians / cyclists.** Measure them on VoD only, and report Vehicle only on DSERT-RoLL?
