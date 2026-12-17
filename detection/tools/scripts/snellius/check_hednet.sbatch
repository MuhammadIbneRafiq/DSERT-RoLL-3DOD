#!/bin/bash
#
# Two checks of the HEDNet port before any real run, on 1 H100, no dataset needed (about 15-30 min):
#
#   [1/2] gpu_selftest.py on hednet.yaml: a few fp16 training steps (with torch.compile, as in training) and one
#         inference pass on random points at batch 4. Shows the model runs in this environment (the smoke run checks
#         batch 16 on real data).
#   [2/2] check_hednet_vs_upstream.py: our HEDNet vs the authors' code (commit below), same weights and inputs,
#         comparing VFE output, backbone BEV map, head outputs, training targets, every loss term and the final boxes.
#
# The authors' code is not installed into the environment. Its source is cloned to HEDNET_REF once, and only its
# iou3d_nms CUDA op is compiled, in place inside that folder. If the compute node cannot reach GitHub, clone on a
# login node:  git clone https://github.com/zhanggang001/HEDNet $HOME/.cache/hednet_ref
#
# Submit from the repository root:
#   sbatch detection/tools/scripts/snellius/check_hednet.sbatch
# The last lines of slurm-hednet-check-<jobid>.out say PASSED or FAILED for each check.
#
#SBATCH --job-name=hednet-check
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:59:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$SLURM_SUBMIT_DIR}"
SNELLIUS_DIR="$REPO_ROOT/detection/tools/scripts/snellius"
[ -f "$SNELLIUS_DIR/snellius_env.sh" ] || { echo "Submit from the repository root (REPO_ROOT=$REPO_ROOT)" >&2; exit 1; }
# shellcheck disable=SC1091
source "$SNELLIUS_DIR/snellius_env.sh"

# The HEDNet commit the port was made from (master as of 2026-12-16).
HEDNET_COMMIT="${HEDNET_COMMIT:-8694e7f07e860416bd99dbf46f952b3e6b6c0c6f}"
HEDNET_REF="${HEDNET_REF:-$HOME/.cache/hednet_ref}"
CFG="${CFG:-cfgs/det_model_cfgs/dsert/hednet.yaml}"
echo "==> config: $CFG"

load_cuda_module
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-16}"
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export PYTHONWARNINGS='ignore:`torch.cuda.amp.custom_:FutureWarning'
export TF_CPP_MIN_LOG_LEVEL=2
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}"

# ---- HEDNet source + its iou3d_nms op ------------------------------------------------------------------------
if [ ! -d "$HEDNET_REF/.git" ]; then
    echo "==> cloning HEDNet to $HEDNET_REF"
    git clone -q https://github.com/zhanggang001/HEDNet "$HEDNET_REF" || {
        echo "ERROR: clone failed (no internet on this node?). On a login node run:" >&2
        echo "  git clone https://github.com/zhanggang001/HEDNet $HEDNET_REF" >&2
        exit 1; }
fi
git -C "$HEDNET_REF" -c advice.detachedHead=false checkout -q "$HEDNET_COMMIT"
echo "==> HEDNet at $(git -C "$HEDNET_REF" rev-parse HEAD)"

IOU_DIR="$HEDNET_REF/pcdet/ops/iou3d_nms"
if ! compgen -G "$IOU_DIR/iou3d_nms_cuda*.so" > /dev/null; then
    echo "==> building HEDNet's iou3d_nms op in $IOU_DIR"
    BUILD_PY="${TMPDIR:-/tmp}/build_ref_iou3d_$$.py"
    cat > "$BUILD_PY" <<'EOF'
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(name='hednet_ref_iou3d_nms', cmdclass={'build_ext': BuildExtension},
      ext_modules=[CUDAExtension('iou3d_nms_cuda', ['src/iou3d_cpu.cpp', 'src/iou3d_nms_api.cpp',
                                                    'src/iou3d_nms.cpp', 'src/iou3d_nms_kernel.cu'])])
EOF
    ( cd "$IOU_DIR" && python "$BUILD_PY" build_ext --inplace > "$IOU_DIR/build.log" 2>&1 ) || {
        echo "ERROR: build failed, see $IOU_DIR/build.log" >&2; tail -30 "$IOU_DIR/build.log" >&2; exit 1; }
    rm -f "$BUILD_PY"
fi

cd "$REPO_ROOT/detection/tools"
set +e
echo
echo "==> [1/2] GPU self-test of HEDNet (random points, batch 4, fp16, torch.compile)"
python gpu_selftest.py --cfg_file "$CFG" --amp fp16 --compile --batch_size 4 --steps 6
SELFTEST=$?
echo
echo "==> [2/2] our HEDNet vs the authors'"
python check_hednet_vs_upstream.py --cfg "$CFG" --ref_root "$HEDNET_REF" --trials 3
EQUIV=$?
set -e

echo
echo "==> self-test:              $([ $SELFTEST = 0 ] && echo PASSED || echo "FAILED (exit $SELFTEST)")"
echo "==> matches authors' HEDNet: $([ $EQUIV = 0 ] && echo PASSED || echo "FAILED (exit $EQUIV)")"
[ $SELFTEST = 0 ] && [ $EQUIV = 0 ]
