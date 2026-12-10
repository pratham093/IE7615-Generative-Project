"""Run the live demo outside a notebook, for example on Explorer:

    python scripts/live_demo.py --share

Reads the trained weights from <store>/train/<variant>/final.pt, logs every request to <store>/results/m4/demo and
prints how long one five-image comparison takes on this GPU before the app starts.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from t2i.conditioning import ModelBank
from t2i.demo import LiveDemo, build_ui
from t2i.metrics import ClipScore
from t2i.paths import store_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="also print a public gradio.live link")
    p.add_argument("--no-score", action="store_true", help="skip the CLIP scorer")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--browser", action="store_true", help="open the app in the browser once it is ready")
    p.add_argument("--ready-file", help="written once every model has loaded, so later starts can run offline")
    args = p.parse_args()

    store = store_dir()
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    bank = ModelBank(store, device="cuda")
    for variant in ("clip_adapter", "bert_adapter", "lora"):
        print(f"{variant}: trained for {bank.trained(variant)['step']} steps", flush=True)
    scorer = None if args.no_score else ClipScore("cuda")
    demo = LiveDemo(bank, scorer, log_dir=store / "results" / "m4" / "demo")
    demo.warm_up()
    start = time.time()
    *_, (_, status) = demo.compare("A koala holding a cup of tea in a eucalyptus tree")
    print(f"one comparison of five images at 25 steps: {time.time() - start:.1f} s", flush=True)
    print(status, flush=True)
    if args.ready_file:
        Path(args.ready_file).write_text("models downloaded\n")
    build_ui(demo).queue(max_size=16).launch(share=args.share, server_name="0.0.0.0", server_port=args.port,
                                             show_error=True, inbrowser=args.browser)


if __name__ == "__main__":
    main()
