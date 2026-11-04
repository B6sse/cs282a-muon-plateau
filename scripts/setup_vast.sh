#!/usr/bin/env bash
# One-time setup on a rented Linux GPU machine (Vast.ai, RunPod, ...).
# Run from the repo root:   bash scripts/setup_vast.sh
#
# Picks a PyTorch build that matches the host's driver ("Max CUDA" on the Vast.ai card):
#   driver supports CUDA 12.x  -> cu126 wheels
#   driver supports CUDA 13.x  -> cu130 wheels
# Vast.ai's PyTorch templates already ship a working torch; in that case the script keeps it.
set -euo pipefail

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "nvidia-smi not found (CPU machine?)"

if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "== torch already works: $(python3 -c 'import torch; print(torch.__version__, torch.version.cuda)') =="
else
  CUDA_MAJOR=$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9]*' | grep -o '[0-9]*$' || echo 12)
  if [ "$CUDA_MAJOR" -ge 13 ]; then IDX=cu130; else IDX=cu126; fi
  echo "== installing torch for $IDX =="
  pip install --upgrade torch --index-url "https://download.pytorch.org/whl/$IDX"
fi

echo "== python packages =="
pip install -r requirements.txt

echo "== checks =="
python3 - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(),
      "devices", torch.cuda.device_count())
assert hasattr(torch.optim, "Muon"), "torch.optim.Muon missing: need PyTorch >= 2.9"
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i))
EOF
python3 -m pytest tests/test_muon.py -q -k "param_groups or factory" 2>&1 | tail -2

echo
echo "Next:  python scripts/run_grid.py grids/timing.yaml --gpus 0   # 2 x 1000 steps, prints sec/step in the logs"
echo "Then:  bash scripts/report_timing.sh"
