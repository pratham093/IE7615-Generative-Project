"""Zip what a milestone run produced so it can be sent back: executed notebooks and the results folder.

    python scripts/pack_results.py m1
"""
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    milestone = sys.argv[1] if len(sys.argv) > 1 else "m1"
    store = Path(os.environ.get("T2I_STORE", REPO / "work"))
    results = store / "results" / milestone
    out = REPO / f"{milestone.upper()}_results.zip"

    entries = [(nb, Path("notebooks") / nb.name) for nb in sorted((REPO / "notebooks").glob("*_executed.ipynb"))]
    if results.is_dir():
        entries += [(f, Path("results") / milestone / f.relative_to(results))
                    for f in sorted(results.rglob("*")) if f.is_file()]
    if not entries:
        sys.exit("nothing to pack: no executed notebooks and no results folder")

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arc.as_posix())
    print(f"{out} ({out.stat().st_size / 2**20:.1f} MB, {len(entries)} files)")


if __name__ == "__main__":
    main()
