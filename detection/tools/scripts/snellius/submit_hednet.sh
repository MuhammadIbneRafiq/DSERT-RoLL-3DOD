#!/bin/bash
#
# Submit the HEDNet experiments (cfgs/det_model_cfgs/dsert/hednet.yaml), one sbatch job each, with the same job
# scripts as the VoxelNeXt runs. Per seed N:
#
#   hed_livox_sN                LiDAR (Livox) from scratch      -> compare with the paper's HEDNet L row
#   hed_radar_sN                radar from scratch              -> compare with the paper's HEDNet 4R row
#   hed_radar_ft_from_livox_sN  radar, initialised from hed_livox_sN (finetune_from_best.sbatch: waits for
#                               hed_livox_sN, evaluates its epochs 16-20 on val, starts from the best one, as the
#                               VoxelNeXt fine-tunes did). Encoder only: VFE + whole backbone copied, head fresh.
#
# Run from the repository root on a login node:
#
#   sbatch detection/tools/scripts/snellius/check_hednet.sbatch                                  # once, first
#   DATA_ROOT=$HOME/data/dsert_roll SMOKE=1 bash detection/tools/scripts/snellius/submit_hednet.sh  # ~1% data, 2 epochs
#   DATA_ROOT=$HOME/data/dsert_roll bash detection/tools/scripts/snellius/submit_hednet.sh          # 9 full runs
#   ONLY="livox radar" SEEDS="2" ...                                                               # a subset
#
# Other settings pass through to train_single_sensor.sbatch (COMPILE, PRETRAINED_SCOPE, INPUT_FEATURE, ...).
# AMP defaults to none here (full fp32, TF32 matmuls), as the authors train HEDNet (their train.py uses mixed precision
# only with --use_amp, which their configs and README do not set). The first hed_*_s1 runs used the job scripts' fp16
# default: the loss went NaN right after the LR peak (step 2560 LiDAR, 5215 radar) and both scored AP 0.
# TIME / FT_TIME: per-job time limits. Snellius reserves time limit x 192 SBU/h per running job and returns what is
# unused; a run that times out resumes from its newest checkpoint when resubmitted with the same tag.

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$(pwd)}"
SNELLIUS_DIR="$REPO_ROOT/detection/tools/scripts/snellius"
[ -f "$SNELLIUS_DIR/train_single_sensor.sbatch" ] || { echo "Run from the repository root" >&2; exit 1; }
: "${DATA_ROOT:?set DATA_ROOT to the DSERT-RoLL root}"
export DATA_ROOT REPO_ROOT
export AMP="${AMP:-none}"

CFG=cfgs/det_model_cfgs/dsert/hednet.yaml
ONLY="${ONLY:-livox radar ft}"
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
    SEEDS="${SEEDS:-1}"; TIME="${TIME:-02:00:00}"
else
    # VoxelNeXt Livox took ~2 h for 20 epochs; HEDNet has a finer grid (0.08 m) and a dense 2D part, so expect a few
    # times that. Read the real s/it from the smoke run and lower TIME if it is far below.
    SEEDS="${SEEDS:-1 2 3}"; TIME="${TIME:-12:00:00}"
fi
FT_TIME="${FT_TIME:-14:00:00}"   # the fine-tune job first evaluates hed_livox_sN epochs 16-20, then trains

want() { [[ " $ONLY " == *" $1 "* ]]; }
echo "==> mixed precision: AMP=$AMP"

for s in $SEEDS; do
    livox_tag="hed_livox_s$s" radar_tag="hed_radar_s$s" ft_tag="hed_radar_ft_from_livox_s$s"
    livox_job=""
    if want livox; then
        livox_job=$(sbatch --parsable --time="$TIME" --job-name="$livox_tag" \
            --export=ALL,CFG="$CFG",SENSOR=livox,TAG="$livox_tag",SEED="$s",SMOKE="$SMOKE" \
            "$SNELLIUS_DIR/train_single_sensor.sbatch")
        echo "submitted $livox_tag: job $livox_job"
    fi
    if want radar; then
        j=$(sbatch --parsable --time="$TIME" --job-name="$radar_tag" \
            --export=ALL,CFG="$CFG",SENSOR=radar,TAG="$radar_tag",SEED="$s",SMOKE="$SMOKE" \
            "$SNELLIUS_DIR/train_single_sensor.sbatch")
        echo "submitted $radar_tag: job $j"
    fi
    if want ft; then
        if [ "$SMOKE" = "1" ]; then
            echo "skipped $ft_tag in SMOKE mode (finetune_from_best needs a finished 20-epoch LiDAR run)"
            continue
        fi
        dep=()
        [ -n "$livox_job" ] && dep=(--dependency=afterany:"$livox_job")
        j=$(sbatch --parsable --time="$FT_TIME" --job-name="$ft_tag" "${dep[@]}" \
            --export=ALL,CFG="$CFG",SOURCE_TAG="$livox_tag",SOURCE_SENSOR=livox,TARGET_TAG="$ft_tag",TARGET_SENSOR=radar,SEED="$s",PRETRAINED_SCOPE=encoder \
            "$SNELLIUS_DIR/finetune_from_best.sbatch")
        echo "submitted $ft_tag: job $j${livox_job:+ (starts after $livox_job ends; stops if its epoch 20 is missing)}"
    fi
done
echo "outputs: detection/output/det_model_cfgs/dsert/hednet/<tag>$([ "$SMOKE" = 1 ] && echo _smoke)/"
