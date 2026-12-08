#!/bin/bash -l
# Stage inputs with network access, then submit one A100 training + evaluation job.
set -euo pipefail
account="${1:?Usage: ./compute_canada/submit.sh YOUR_SLURM_ACCOUNT}"
if [[ $# != 1 ]]; then echo "Supply just your Alliance Slurm allocation name." >&2; exit 2; fi
repo="$(cd "$(dirname "$0")/.." && pwd -P)"
work="${CONSFORMER_WORKDIR:-${SCRATCH:?Set SCRATCH or CONSFORMER_WORKDIR}/consformer-sudoku}"
mkdir -p "$work"/{images,cache,runs,logs}
work="$(cd "$work" && pwd -P)"
if ! command -v apptainer >/dev/null; then module load apptainer; fi
export APPTAINER_CACHEDIR="$work/images/oci-cache"
export APPTAINER_TMPDIR="$work/images/build-tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
sif="$work/images/pytorch-2.5.1-cu124-c8268a92.sif"
(
  flock 9
  if [[ ! -s "$sif" ]]; then
    build="$(mktemp -d "$work/images/build.XXXXXXXX")"
    trap 'rm -rf -- "$build"' EXIT
    apptainer pull "$build/pytorch.sif" 'docker://docker.io/pytorch/pytorch@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755'
    mv "$build/pytorch.sif" "$sif"
  fi
  cd "$repo"
  # This data preparation uses only the Python standard library on the login node.
  python3 - "$work/cache" <<'PY'
import sys
from pathlib import Path
from data_files import stage
stage(Path(sys.argv[1]))
PY
) 9>"$work/.stage.lock"
# Submit with a persistent scratch working directory, including for logs.
cd "$work"
sbatch --account="$account" --job-name=consformer-sudoku --nodes=1 --ntasks=1 \
  --gpus-per-node=a100:1 --cpus-per-task=4 --mem=32G \
  --time="${CONSFORMER_WALLTIME:-2-00:00:00}" \
  --output="$work/logs/%x-%j.out" --error="$work/logs/%x-%j.err" \
  "$repo/compute_canada/train.sbatch" "$repo" "$work" "$sif" "${CONSFORMER_RESUME:-}"
