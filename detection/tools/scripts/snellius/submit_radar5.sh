#!/bin/bash
#
# Radar with 5 input channels (x, y, z, power, doppler) on DSERT-RoLL, VoxelNeXt (cfgs/det_model_cfgs/dsert/
# voxelnext_radar5.yaml). Three arms, one sbatch job per run, seeds paired with the LiDAR pretraining runs:
#
#   vnx5_radar_s<N>           radar from scratch, 5 channels
#   vnx5_radar_ft_shared_s<N> from vnx_livox_s<N>: x,y,z weights copied, power takes the intensity weights,
#                             doppler weights start at zero          (--input_channel_map 0,1,2,3,-1)
#   vnx5_radar_ft_sep_s<N>    from vnx_livox_s<N>: x,y,z weights copied, power and doppler weights start at zero,
#                             the intensity weights are dropped      (--input_channel_map 0,1,2,-1,-1)
#
# Both fine-tunes start from the checkpoint recorded in vnx_livox_s<N>/best_checkpoint.json (the one the earlier
# vnx_radar_ft_from_livox_s<N> run used); if that file is missing, finetune_from_best.sbatch selects it as before.
# Encoder only (PRETRAINED_SCOPE=encoder): head starts fresh, as in every earlier fine-tune.
#
# Run from the repository root on a login node, after making the scaling constants once:
#
#   DATA_ROOT=$HOME/data/dsert_roll SMOKE=1 bash detection/tools/scripts/snellius/submit_radar5.sh   # seed 1, ~1% data
#   DATA_ROOT=$HOME/data/dsert_roll bash detection/tools/scripts/snellius/submit_radar5.sh           # 9 full runs
#   ONLY="shared sep" SEEDS="2" ...                                                                  # a subset
#
# Other settings pass through to the job scripts (AMP, WANDB_PROJECT, ...). TIME / FT_TIME: per-job time limits.

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$(pwd)}"
SNELLIUS_DIR="$REPO_ROOT/detection/tools/scripts/snellius"
[ -f "$SNELLIUS_DIR/train_single_sensor.sbatch" ] || { echo "Run from the repository root" >&2; exit 1; }
: "${DATA_ROOT:?set DATA_ROOT to the DSERT-RoLL root}"
export DATA_ROOT REPO_ROOT

CFG=cfgs/det_model_cfgs/dsert/voxelnext_radar5.yaml
SOURCE_CFG=cfgs/det_model_cfgs/dsert/voxelnext.yaml
NORM=cfgs/det_dataset_cfgs/dsert_radar5_norm.json
ONLY="${ONLY:-scratch shared sep}"
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
    SEEDS="${SEEDS:-1}"; TIME="${TIME:-02:00:00}"; FT_TIME="${FT_TIME:-02:00:00}"
else
    # Livox VoxelNeXt took ~2 h for 20 epochs; radar is far sparser. 12 h is margin, and a timed-out run resumes when
    # resubmitted with the same tag. Snellius reserves time limit x 192 SBU/h per job while it runs.
    SEEDS="${SEEDS:-1 2 3}"; TIME="${TIME:-12:00:00}"; FT_TIME="${FT_TIME:-12:00:00}"
fi
want() { [[ " $ONLY " == *" $1 "* ]]; }

# ---- checks before anything is submitted -------------------------------------------------------------------------
[ -f "$REPO_ROOT/detection/tools/$NORM" ] || {
    echo "ERROR: detection/tools/$NORM missing. Make it first (CPU, login node, ~10-20 min):" >&2
    echo "  cd detection/tools && python analysis/compute_channel_norm.py --data_root \$DATA_ROOT --out $NORM" >&2
    exit 1; }
echo "==> scaling constants ($NORM):"
python3 - "$REPO_ROOT/detection/tools/$NORM" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print('    created %s from %s train frames' % (d['created'], d['frames_sampled']))
for f, n in d['fields'].items():
    print("    %-8s (v - %.4g) / %.4g * %.4g + %.4g   (%s)" % (f, n['mean'], n['std'], n['target_std'], n['target_mean'], n['target']))
EOF
SRC_RUNS="$REPO_ROOT/detection/output/det_model_cfgs/dsert/voxelnext"
if want shared || want sep; then
    for s in $SEEDS; do
        [ -f "$SRC_RUNS/vnx_livox_s$s/ckpt/checkpoint_epoch_20.pth" ] || {
            echo "ERROR: $SRC_RUNS/vnx_livox_s$s/ckpt/checkpoint_epoch_20.pth missing (LiDAR pretraining, seed $s)" >&2
            exit 1; }
        if [ -f "$SRC_RUNS/vnx_livox_s$s/best_checkpoint.json" ]; then
            echo "==> vnx_livox_s$s: start from $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('epoch', d['best_epoch'])" "$SRC_RUNS/vnx_livox_s$s/best_checkpoint.json") (best_checkpoint.json)"
        else
            echo "==> vnx_livox_s$s: no best_checkpoint.json; the job evaluates epochs 16-20 and picks the best first"
        fi
    done
fi

# ---- submit ------------------------------------------------------------------------------------------------------
for s in $SEEDS; do
    if want scratch; then
        tag="vnx5_radar_s$s"
        j=$(sbatch --parsable --time="$TIME" --job-name="$tag" \
            --export=ALL,CFG="$CFG",SENSOR=radar,TAG="$tag",SEED="$s",SMOKE="$SMOKE" \
            "$SNELLIUS_DIR/train_single_sensor.sbatch")
        echo "submitted $tag: job $j"
    fi
    for arm in shared sep; do
        want "$arm" || continue
        if [ "$arm" = shared ]; then map="0,1,2,3,-1"; else map="0,1,2,-1,-1"; fi
        tag="vnx5_radar_ft_${arm}_s$s"
        # INPUT_CHANNEL_MAP contains commas, so it goes through the environment (--export=ALL), not --export=K=V.
        j=$(INPUT_CHANNEL_MAP="$map" sbatch --parsable --time="$FT_TIME" --job-name="$tag" \
            --export=ALL,CFG="$CFG",SOURCE_CFG="$SOURCE_CFG",SOURCE_TAG="vnx_livox_s$s",SOURCE_SENSOR=livox,TARGET_TAG="$tag",TARGET_SENSOR=radar,SEED="$s",SMOKE="$SMOKE",PRETRAINED_SCOPE=encoder \
            "$SNELLIUS_DIR/finetune_from_best.sbatch")
        echo "submitted $tag (channel map $map): job $j"
    done
done
echo "outputs: detection/output/det_model_cfgs/dsert/voxelnext_radar5/<tag>$([ "$SMOKE" = 1 ] && echo _smoke)/"
