"""Write one JSON file per Milestone 2 run into configs/m2.

    python scripts/make_configs.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.paths import REPO
from t2i.runs import m2_configs


def main():
    out = REPO / "configs" / "m2"
    out.mkdir(parents=True, exist_ok=True)
    for cfg in m2_configs():
        (out / f"{cfg['name']}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"{len(m2_configs())} configs in {out}")


if __name__ == "__main__":
    main()
