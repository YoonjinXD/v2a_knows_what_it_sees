#!/bin/bash
# Step 0: a virtual environment in .venv with PyTorch and this package (Python >= 3.10).
#   bash method_b/pipeline/00_setup.sh
# PyTorch comes from PyPI; for a specific CUDA build, set TORCH_INDEX_URL, e.g.
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash method_b/pipeline/00_setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
"${PYTHON:-python3}" -m venv .venv
.venv/bin/pip install --upgrade pip
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    # torchvision from the same index: timm pulls it in otherwise, built for another CUDA version
    .venv/bin/pip install torch torchaudio torchvision --index-url "$TORCH_INDEX_URL"
fi
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mps', torch.backends.mps.is_available())"
echo "Next: bash method_b/pipeline/01_download_data.sh"
