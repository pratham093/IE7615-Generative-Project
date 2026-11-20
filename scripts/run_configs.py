"""Generate images for one or more run configs. Finished images are skipped, so jobs can be split and resumed.

    python scripts/run_configs.py configs/m2/baseline.json configs/m2/w*.json
    python scripts/run_configs.py --group guidance schedule
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.conditioning import ModelBank
from t2i.paths import REPO, ensure_dataset, store_dir
from t2i.prompts import build_prompt_sets, load_prompt_set, save_prompt_sets
from t2i.runs import generate_run, load_configs
from t2i.utils import read_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="*")
    p.add_argument("--group", nargs="*", help="run every config in configs/m2 with these groups")
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()

    store = store_dir()
    data = ensure_dataset()
    prompt_dir = store / "prompts"
    if not (prompt_dir / "subset250.json").exists():
        save_prompt_sets(build_prompt_sets(read_jsonl(data / "metadata.jsonl")), prompt_dir)
    cfgs = [json.loads(Path(c).read_text()) for c in args.configs]
    if args.group:
        cfgs += [c for c in load_configs(REPO / "configs" / "m2") if c["group"] in args.group]
    if not cfgs:
        sys.exit("no configs given")
    bank = ModelBank(store)
    for cfg in cfgs:
        prompts = load_prompt_set(prompt_dir, cfg["prompt_set"])
        print(generate_run(cfg, prompts, bank, store / "gen", batch_size=args.batch_size))


if __name__ == "__main__":
    main()
