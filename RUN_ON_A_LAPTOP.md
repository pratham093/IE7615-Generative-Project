# Running Milestone 1 on a laptop GPU

Thanks for lending the GPU. One script sets everything up, runs the two notebooks and packs the results into a single zip for me.

## What the laptop needs

| Item | Requirement |
|---|---|
| System | Windows 10/11 or Linux |
| GPU | NVIDIA with at least 8 GB of memory, recent driver from nvidia.com |
| Python | 3.11 from python.org (3.10 or 3.12 also work); on Windows tick "Add python.exe to PATH" in the installer |
| Disk | about 15 GB free |
| Internet | needed the whole time; the first run downloads PyTorch, about 1 GB of COCO images and about 5 GB of models |

## Steps

1. Unzip the folder to a short path such as `C:\ie7615`. Long Windows paths can break the model downloads.
2. On Windows, double-click `run_m1.bat`. If Windows warns about a downloaded file, choose More info and then Run anyway. On Linux, open a terminal in the folder and run `bash run_m1.sh`.
3. Leave it running. The window stays quiet while each notebook works, which is normal. Expect it to take an hour or more, mostly downloads.
4. When it says "Finished", send me `M1_results.zip` from the same folder.

If it stops with an error, send me a screenshot of the window. Running it again is safe, because the environment, the dataset and the cached files from the first run are reused.

Everything the script creates stays inside this folder (`.venv`, `work`). Deleting the folder afterwards removes all of it.
