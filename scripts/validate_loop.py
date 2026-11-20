"""Check our guidance loop against diffusers' StableDiffusionPipeline in fp32 and save the table.

    python scripts/validate_loop.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.paths import ensure_dataset, store_dir
from t2i.prompts import build_prompt_sets
from t2i.utils import read_jsonl
from t2i.validate import validate_loop


def main():
    store, data = store_dir(), ensure_dataset()
    subset = build_prompt_sets(read_jsonl(data / "metadata.jsonl"))["subset250"]
    rows = validate_loop([p["prompt"] for p in subset], [p["seed"] for p in subset])
    out = store / "results" / "m2" / "loop_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"largest latent difference {max(r['max_abs_latent_diff'] for r in rows):.3g} -> {out}")


if __name__ == "__main__":
    main()
