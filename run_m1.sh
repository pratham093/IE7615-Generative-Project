#!/bin/bash
# Linux version of run_m1.bat: sets up .venv, runs both Milestone 1 notebooks, packs M1_results.zip.
set -eo pipefail
cd "$(dirname "$0")"

PY=$(command -v python3.11 || command -v python3.12 || command -v python3.10 || command -v python3)
[ -x .venv/bin/python ] || "$PY" -m venv .venv
VPY=.venv/bin/python

"$VPY" -m pip install --upgrade pip > /dev/null
"$VPY" -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
"$VPY" -m pip install -r requirements.txt jupyterlab nbconvert ipykernel
"$VPY" -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found'); sys.exit(0 if ok else 1)"

for nb in 01_coco_subset 02_text_to_embedding; do
    echo "running notebooks/$nb.ipynb"
    "$VPY" -m jupyter nbconvert --to notebook --execute --allow-errors --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 --output "${nb}_executed.ipynb" "notebooks/$nb.ipynb"
done
"$VPY" scripts/pack_results.py m1
echo "Finished. Send M1_results.zip back to Pratham."
