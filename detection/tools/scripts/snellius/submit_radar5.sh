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
# Ego-motion compensated Doppler (DOPPLER=doppler_comp): the same 5-channel setup with doppler_comp in place of the
# raw doppler, on the root made by make_doppler_comp.sbatch (cfgs/det_model_cfgs/dsert/voxelnext_radar5c.yaml,
# cfgs/det_dataset_cfgs/dsert_radar5c_norm.json, tags vnx5c_*). Arms: scratch and shared (the LiDAR intensity weights
# take the scaled power). Make the scaling constants once, then smoke, then the full runs:
#
#   cd detection/tools && python analysis/compute_channel_norm.py --data_root $HOME/data/dsert_roll_dopcomp \
#       --livox_data_root $HOME/data/dsert_roll --radar_fields power+doppler_comp \
#       --out cfgs/det_dataset_cfgs/dsert_radar5c_norm.json && cd ../..
#   DOPPLER=doppler_comp DATA_ROOT=$HOME/data/dsert_roll_dopcomp SMOKE=1 bash detection/tools/scripts/snellius/submit_radar5.sh
#   DOPPLER=doppler_comp DATA_ROOT=$HOME/data/dsert_roll_dopcomp bash detection/tools/scripts/snellius/submit_radar5.sh
#
# Then check each job's log: "radar points: feature channels ['power', 'doppler_comp'] (model input x, y, z + 2)" and
# one "feature scaling" line for power AND one for doppler_comp.
#
# HEDNet (MODEL=hednet): the same arms and checks with hednet_radar5[c].yaml, per-point scaling constants
# (hednet_radar5[c]_norm.json, compute_channel_norm.py --statistic point --cfg_file cfgs/det_model_cfgs/dsert/hednet.yaml),
# fine-tunes from hed_livox_s<N> with the VFE map 0,1,2,3,-1,4,5,6,7,8,9 (shared) / 0,1,2,-1,-1,4,5,6,7,8,9 (sep), tags
# hed5_* / hed5c_*, fp32 (AMP=none, as submit_hednet.sh).
#
# LIVOX_DATA_ROOT (default $HOME/data/dsert_roll): where a fine-tune evaluates the LiDAR epochs when the LiDAR run has no
# best_checkpoint.json yet (the doppler_comp root holds no Livox files).
#
# Other settings pass through to the job scripts (AMP, WANDB_PROJECT, ...). TIME / FT_TIME: per-job time limits.

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$(pwd)}"
SNELLIUS_DIR="$REPO_ROOT/detection/tools/scripts/snellius"
[ -f "$SNELLIUS_DIR/train_single_sensor.sbatch" ] || { echo "Run from the repository root" >&2; exit 1; }
: "${DATA_ROOT:?set DATA_ROOT to the DSERT-RoLL root}"
export DATA_ROOT REPO_ROOT

MODEL="${MODEL:-voxelnext}"
DOPPLER="${DOPPLER:-doppler}"
case "$DOPPLER" in
    doppler)      C="";  ONLY="${ONLY:-scratch shared sep}" ;;
    doppler_comp) C="c"; ONLY="${ONLY:-scratch shared}" ;;
    *) echo "ERROR: DOPPLER must be doppler or doppler_comp, not '$DOPPLER'" >&2; exit 1 ;;
esac
case "$MODEL" in
    voxelnext)    # MeanVFE has no weights; the first conv's input is [x, y, z, 4th channel] (LiDAR) / [x, y, z, power, doppler]
        SOURCE_CFG=cfgs/det_model_cfgs/dsert/voxelnext.yaml; CFG=cfgs/det_model_cfgs/dsert/voxelnext_radar5$C.yaml
        NORM=cfgs/det_dataset_cfgs/dsert_radar5${C}_norm.json; STAT=voxel; PREFIX=vnx5$C; SRC=vnx_livox
        MAP_SHARED="0,1,2,3,-1"; MAP_SEP="0,1,2,-1,-1" ;;
    hednet)       # DynamicVoxelVFE input: [x, y, z, features, 3 cluster offsets, 3 voxel-centre offsets]
        SOURCE_CFG=cfgs/det_model_cfgs/dsert/hednet.yaml; CFG=cfgs/det_model_cfgs/dsert/hednet_radar5$C.yaml
        NORM=cfgs/det_dataset_cfgs/hednet_radar5${C}_norm.json; STAT=point; PREFIX=hed5$C; SRC=hed_livox
        MAP_SHARED="0,1,2,3,-1,4,5,6,7,8,9"; MAP_SEP="0,1,2,-1,-1,4,5,6,7,8,9"
        export AMP="${AMP:-none}" ;;     # HEDNet trains in fp32 (fp16 went NaN, see submit_hednet.sh)
    *) echo "ERROR: MODEL must be voxelnext or hednet, not '$MODEL'" >&2; exit 1 ;;
esac
LIVOX_DATA_ROOT="${LIVOX_DATA_ROOT:-$HOME/data/dsert_roll}"
echo "==> $MODEL, radar x, y, z, power, $DOPPLER ($CFG), arms: $ONLY, AMP=${AMP:-job default}"
# The jobs get this shell's environment (--export=ALL), and INPUT_FEATURE would replace the config's whole feature list
# (that is how the 4-channel vnxc_* runs of 2026-12-16 lost power). The channels come from CFG only.
[ -z "${INPUT_FEATURE:-}" ] || { echo "ERROR: INPUT_FEATURE=$INPUT_FEATURE is set; unset it (the channels come from $CFG)" >&2; exit 1; }
[ -z "${INPUT_CHANNEL_MAP:-}" ] || { echo "ERROR: INPUT_CHANNEL_MAP is set; unset it (this script sets it per arm)" >&2; exit 1; }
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
    if [ "$DOPPLER" = doppler_comp ]; then
        echo "  cd detection/tools && python analysis/compute_channel_norm.py --data_root \$DATA_ROOT --livox_data_root $LIVOX_DATA_ROOT --radar_fields power+doppler_comp --statistic $STAT --cfg_file $SOURCE_CFG --out $NORM" >&2
    else
        echo "  cd detection/tools && python analysis/compute_channel_norm.py --data_root \$DATA_ROOT --statistic $STAT --cfg_file $SOURCE_CFG --out $NORM" >&2
    fi
    exit 1; }
echo "==> scaling constants ($NORM):"
# Every field the config loads must be in the file (a field it does not list would stay unscaled), power must be
# matched to Livox intensity, and for doppler_comp the file must come from this DATA_ROOT.
python3 - "$REPO_ROOT/detection/tools/$NORM" "$DOPPLER" "$DATA_ROOT" "$STAT" <<'EOF'
import json, os, sys
d = json.load(open(sys.argv[1])); doppler, data_root, stat = sys.argv[2], sys.argv[3], sys.argv[4]
print('    created %s from %s train frames' % (d['created'], d['frames_sampled']))
for f, n in d['fields'].items():
    print("    %-12s (v - %.4g) / %.4g * %.4g + %.4g   (%s)" % (f, n['mean'], n['std'], n['target_std'], n['target_mean'], n['target']))
bad = [f for f in ('power', doppler) if f not in d['fields']]
if bad:
    sys.exit('ERROR: %s does not list %s; remake it with --radar_fields power+%s' % (sys.argv[1], bad, doppler))
if d['fields']['power'].get('target') != 'livox intensity':
    sys.exit('ERROR: power is not scaled to Livox intensity in %s' % sys.argv[1])
if d.get('statistic_kind', 'voxel') != stat:    # files from before --statistic are per-voxel
    sys.exit('ERROR: %s holds per-%s statistics; this model needs per-%s (--statistic %s)'
             % (sys.argv[1], d.get('statistic_kind', 'voxel'), stat, stat))
if doppler == 'doppler_comp':
    made_on = (d.get('data_root') or {}).get('radar')
    if not made_on or os.path.realpath(made_on) != os.path.realpath(data_root):
        sys.exit('ERROR: %s was made on radar root %s, not DATA_ROOT=%s' % (sys.argv[1], made_on, data_root))
EOF
SRC_RUNS="$REPO_ROOT/detection/output/det_model_cfgs/dsert/$(basename "$SOURCE_CFG" .yaml)"
declare -A AFTER=()   # seed -> job id of its LiDAR run still in the queue; the fine-tune waits for it
if want shared || want sep; then
    for s in $SEEDS; do
        if [ ! -f "$SRC_RUNS/${SRC}_s$s/ckpt/checkpoint_epoch_20.pth" ]; then
            # LiDAR pretraining not finished: wait for its queued/running job (finetune_from_best.sbatch still stops
            # at once if that job ends without epoch 20).
            q=$(squeue -h -u "$USER" -n "${SRC}_s$s" -o %i 2>/dev/null | head -1 || true)
            [ -n "$q" ] || { echo "ERROR: $SRC_RUNS/${SRC}_s$s/ckpt/checkpoint_epoch_20.pth missing and no job named ${SRC}_s$s in the queue (LiDAR pretraining, seed $s)" >&2; exit 1; }
            AFTER[$s]=$q
            echo "==> ${SRC}_s$s: still in the queue as job $q; its fine-tunes start after it ends, then evaluate its epochs on $LIVOX_DATA_ROOT and pick the best"
            continue
        fi
        if [ -f "$SRC_RUNS/${SRC}_s$s/best_checkpoint.json" ]; then
            echo "==> ${SRC}_s$s: start from $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('epoch', d['best_epoch'])" "$SRC_RUNS/${SRC}_s$s/best_checkpoint.json") (best_checkpoint.json)"
        else
            [ -d "$LIVOX_DATA_ROOT" ] || { echo "ERROR: LIVOX_DATA_ROOT=$LIVOX_DATA_ROOT is not a folder" >&2; exit 1; }
            echo "==> ${SRC}_s$s: no best_checkpoint.json; the fine-tune job first evaluates its saved epochs on $LIVOX_DATA_ROOT and picks the best (adds time)"
        fi
    done
fi

# ---- submit ------------------------------------------------------------------------------------------------------
for s in $SEEDS; do
    if want scratch; then
        tag="${PREFIX}_radar_s$s"
        j=$(sbatch --parsable --time="$TIME" --job-name="$tag" \
            --export=ALL,CFG="$CFG",SENSOR=radar,TAG="$tag",SEED="$s",SMOKE="$SMOKE" \
            "$SNELLIUS_DIR/train_single_sensor.sbatch")
        echo "submitted $tag: job $j"
    fi
    for arm in shared sep; do
        want "$arm" || continue
        if [ "$arm" = shared ]; then map="$MAP_SHARED"; else map="$MAP_SEP"; fi
        tag="${PREFIX}_radar_ft_${arm}_s$s"
        # INPUT_CHANNEL_MAP contains commas, so it goes through the environment (--export=ALL), not --export=K=V.
        dep=(); [ -n "${AFTER[$s]:-}" ] && dep=(--dependency=afterany:"${AFTER[$s]}")
        j=$(INPUT_CHANNEL_MAP="$map" sbatch --parsable --time="$FT_TIME" --job-name="$tag" "${dep[@]}" \
            --export=ALL,CFG="$CFG",SOURCE_CFG="$SOURCE_CFG",SOURCE_TAG="${SRC}_s$s",SOURCE_SENSOR=livox,SOURCE_DATA_ROOT="$LIVOX_DATA_ROOT",TARGET_TAG="$tag",TARGET_SENSOR=radar,SEED="$s",SMOKE="$SMOKE",PRETRAINED_SCOPE=encoder \
            "$SNELLIUS_DIR/finetune_from_best.sbatch")
        echo "submitted $tag (channel map $map): job $j${AFTER[$s]:+ (waits for job ${AFTER[$s]})}"
    done
done
echo "outputs: detection/output/det_model_cfgs/dsert/$(basename "$CFG" .yaml)/<tag>$([ "$SMOKE" = 1 ] && echo _smoke)/"
