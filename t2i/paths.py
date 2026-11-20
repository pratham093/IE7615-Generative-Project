import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def store_dir():
    """Where outputs live: T2I_STORE if set (Google Drive on Colab), else work/ in the repository."""
    return Path(os.environ.get("T2I_STORE", REPO / "work"))


def work_dir():
    """A fast local copy of the dataset: T2I_WORK if set, else the store."""
    return Path(os.environ.get("T2I_WORK", store_dir()))


def ensure_dataset(store=None, work=None):
    """Unpack the dataset archive written by notebook 01 when the image folder is missing; returns its path."""
    store, work = Path(store or store_dir()), Path(work or work_dir())
    data = work / "coco_t2i"
    if not (data / "metadata.jsonl").exists():
        archive = store / "coco_t2i.zip"
        if not archive.exists():
            raise FileNotFoundError(f"{archive} not found: run notebooks/01_coco_subset.ipynb first")
        shutil.unpack_archive(archive, data)
    return data
