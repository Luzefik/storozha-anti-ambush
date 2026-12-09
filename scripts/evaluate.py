#!/usr/bin/env python
"""Score weights on whole videos with the shared evaluator.

python scripts/evaluate.py runs/colab/*/weights/best.pt --videos new --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zfpv.config import load_config
from zfpv.data.videos import load_catalog, select
from zfpv.eval.run import macro, score_videos
from zfpv.eval.yolo_adapter import YoloDetector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--videos", default="new", help="new, train, val, test or names a,b,c")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_config(overrides=args.override)
    catalog = load_catalog(cfg)
    names = select(catalog, args.videos)
    unseen = [n for n in names if n not in cfg["new_videos"]["seen_in_training"]] or names
    out = Path(cfg["paths"]["results_dir"]) / "metrics" / f"eval-{args.videos}.json"

    for weights in args.weights:
        det = YoloDetector(weights, args.imgsz or cfg["infer"]["imgsz"], args.device)
        per_video = score_videos(det, [catalog[n] for n in names], cfg)
        summary = macro(per_video, unseen)
        store = json.loads(out.read_text()) if out.exists() else {}
        store[det.name] = {
            "stride": cfg["infer"]["stride"],
            "macro": summary,
            "per_video": per_video,
        }
        out.write_text(json.dumps(store, indent=2, allow_nan=False) + "\n")
        print(det.name, {k: x and round(x, 3) for k, x in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
