#!/bin/bash -l
set -euo pipefail
repo="$1"
work="$2"
sif="$3"
previous="${4:-}"
if ! command -v apptainer >/dev/null; then module load apptainer; fi
export APPTAINERENV_CONSFORMER_OFFLINE=1
export APPTAINERENV_PYTHONDONTWRITEBYTECODE=1
export APPTAINERENV_OMP_NUM_THREADS=1
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
container=(apptainer exec --nv --cleanenv --bind "$repo:/src:ro" --bind "$work:/work" --pwd /work "$sif")
"${container[@]}" /opt/conda/bin/python - <<'PY'
import torch
if torch.cuda.device_count()!=1 or "A100" not in torch.cuda.get_device_name(0):
    raise SystemExit("Expected exactly one Slurm-allocated A100 visible inside Apptainer")
print("Training and evaluating on",torch.cuda.get_device_name(0),"with",torch.__version__,flush=True)
PY
if [[ -n "$previous" ]]; then
  if [[ ! "$previous" =~ ^[0-9]+$ ]]; then echo "CONSFORMER_RESUME must be the original numeric job ID" >&2; exit 2; fi
  out=(--resume "/work/runs/$previous")
else
  out=(--output "/work/runs/${SLURM_JOB_ID:?}")
fi
exec "${container[@]}" /opt/conda/bin/python /src/run.py train --cache /work/cache "${out[@]}" \
  --microbatch "${CONSFORMER_MICROBATCH:-128}" --eval-batch "${CONSFORMER_EVAL_BATCH:-250}"
