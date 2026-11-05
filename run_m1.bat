@echo off
setlocal
cd /d "%~dp0"
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

set PY=
for %%V in (3.11 3.12 3.10) do (
  if not defined PY (
    py -%%V --version >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python --version >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3.10 to 3.12 was not found. Install Python 3.11 from python.org, tick "Add python.exe to PATH", then run this file again.
  goto :fail
)

if not exist .venv\Scripts\python.exe (
  echo Creating the Python environment with %PY%
  %PY% -m venv .venv || goto :fail
)
set VPY=.venv\Scripts\python.exe

echo Installing PyTorch and the libraries. The first time this downloads about 3 GB.
%VPY% -m pip install --upgrade pip >nul
%VPY% -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126 || goto :fail
%VPY% -m pip install -r requirements.txt jupyterlab nbconvert ipykernel || goto :fail

%VPY% -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found'); sys.exit(0 if ok else 1)" || (
  echo PyTorch cannot see an NVIDIA GPU. Update the NVIDIA driver from nvidia.com and run this file again.
  goto :fail
)

echo.
echo Running notebook 01, the dataset. This is the long part and the window stays quiet while it works.
%VPY% -m jupyter nbconvert --to notebook --execute --allow-errors --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 --output 01_coco_subset_executed.ipynb notebooks\01_coco_subset.ipynb || goto :fail
echo Running notebook 02, the text embeddings and the five test images.
%VPY% -m jupyter nbconvert --to notebook --execute --allow-errors --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 --output 02_text_to_embedding_executed.ipynb notebooks\02_text_to_embedding.ipynb || goto :fail
%VPY% scripts\pack_results.py m1 || goto :fail

echo.
echo Finished. Send M1_results.zip from this folder back to Pratham.
pause
exit /b 0

:fail
echo.
echo Something went wrong. Send a screenshot of this window to Pratham.
pause
exit /b 1
