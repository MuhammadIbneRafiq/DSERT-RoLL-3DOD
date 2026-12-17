#!/bin/bash
#
# One-time (CPU only): build a DSERT-RoLL data root whose radar files carry an ego-motion compensated Doppler field,
# doppler_comp, next to the unchanged x, y, z, power, doppler (detection/tools/make_radar_doppler_comp.py; method and
# sources at the top of that file). The source data is only read. The new root holds ImageSets/, every drive's
# label.pkl and RADAR_Tilted/, nothing else, so it only serves radar runs:
#
#   sbatch --export=ALL,DATA_ROOT=$HOME/data/dsert_roll,OUT_ROOT=$HOME/data/dsert_roll_dopcomp \
#       detection/tools/scripts/snellius/make_doppler_comp.sbatch
#   then train radar on the 5-channel setup (cfgs/det_model_cfgs/dsert/voxelnext_radar5.yaml, submit_radar5.sh) with
#   SENSOR.FEATURE power+doppler_comp and a FEATURE_NORM file recomputed for it. Do NOT use INPUT_FEATURE=doppler_comp
#   alone: it replaces the whole feature list (x, y, z, doppler_comp only: no power, no normalisation). The vnxc_*
#   runs of 2026-12-16 were trained that way by mistake.
#
# Test on one drive first: add ,DRIVES=2025_04_15_07_10_51 (space-separated names) or ,SMALLEST=1 to --export.
# The log has one line per drive (how many radar points read as standing still before (raw) and after) and ends with
# a SUMMARY: every frame in every label.pkl written with doppler_comp (else RESULT: FAILED and the job fails), and a
# WARNING list of drives where the compensation looks weak (fewer than 80% of points standing, or > 10% of frames on
# the pose fallback). Check it with:  grep -A30 "SUMMARY" slurm-dsert-dopcomp-<jobid>.out
# Keep OUT_ROOT in home or project space (not /scratch-*, which deletes files after 14 / 6 days).
#
#SBATCH --job-name=dsert-dopcomp
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$SLURM_SUBMIT_DIR}"
DATA_ROOT="${DATA_ROOT:?set DATA_ROOT to the DSERT-RoLL root (the folder containing ImageSets/ and processed_data/)}"
OUT_ROOT="${OUT_ROOT:?set OUT_ROOT to the new data root to write}"
DRIVES="${DRIVES:-}"        # empty = every drive
SMALLEST="${SMALLEST:-0}"   # 1 = only the drive with the fewest radar frames (a test)
EGO="${EGO:-doppler}"       # doppler | pose: where the radar's own velocity comes from

SNELLIUS_DIR="$REPO_ROOT/detection/tools/scripts/snellius"
[ -f "$SNELLIUS_DIR/snellius_env.sh" ] || { echo "Submit from the repository root (REPO_ROOT=$REPO_ROOT)" >&2; exit 1; }
[ -d "$DATA_ROOT/processed_data" ] || { echo "ERROR: $DATA_ROOT/processed_data not found (wrong DATA_ROOT?)" >&2; exit 1; }
# shellcheck disable=SC1091
source "$SNELLIUS_DIR/snellius_env.sh"
activate_env
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4

ARGS=(--src "$DATA_ROOT" --out "$OUT_ROOT" --ego "$EGO")
[ -n "$DRIVES" ] && ARGS+=(--drive $DRIVES)
[ "$SMALLEST" = "1" ] && ARGS+=(--smallest)
python "$REPO_ROOT/detection/tools/make_radar_doppler_comp.py" "${ARGS[@]}"
echo "==> done: $(find "$OUT_ROOT/processed_data" -name '*.npy' | wc -l) radar files under $OUT_ROOT ($(du -sh "$OUT_ROOT" | cut -f1))"
