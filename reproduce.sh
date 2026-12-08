#!/usr/bin/env bash
# Launch inside the immutable PyTorch/CUDA image used for the recorded run.
set -euo pipefail
cd "$(dirname "$0")"
store="${CONSFORMER_WORKDIR:-$PWD/work}"
mkdir -p "$store"
store="$(cd "$store" && pwd)"
image='pytorch/pytorch@sha256:c8268a92a69bd500f8be0e665b2630ee006dadaf7bfbc24249141b15ff622755'
exec docker run --rm --gpus all --shm-size=2g --user "$(id -u):$(id -g)" \
  --env PYTHONDONTWRITEBYTECODE=1 --env OMP_NUM_THREADS=1 \
  --mount "type=bind,src=$PWD,dst=/src,readonly" \
  --mount "type=bind,src=$store,dst=/work" -w /work "$image" \
  python /src/run.py "$@"
