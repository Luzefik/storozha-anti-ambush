#!/usr/bin/env python
"""Score weights on whole videos with the shared evaluator.

python scripts/evaluate.py runs/colab/*/weights/best.pt --videos new --device cpu
python scripts/evaluate.py gdino:IDEA-Research/grounding-dino-tiny   # zero-shot, no training
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from zfpv.config import load_config
from zfpv.data.videos import load_catalog, select
from zfpv.eval.ensemble import EnsembleDetector
from zfpv.eval.run import macro, score_videos
from zfpv.eval.sahi import TiledDetector
from zfpv.eval.tracker import TrackSmoother
from zfpv.train.fit import load_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "weights", nargs="+", help="best.pt, fit_torch folder, gdino:<hub id>; a+b: ensemble"
    )
    parser.add_argument("--videos", default="new", help="new, train, val, test or names a,b,c")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sahi", action="store_true", help="also predict on tiles")
    parser.add_argument("--track", action="store_true", help="smooth scores over time")
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_config(overrides=args.override)
    catalog = load_catalog(cfg)
    names = select(catalog, args.videos)
    unseen = [n for n in names if n not in cfg["new_videos"]["seen_in_training"]] or names
    out = Path(cfg["paths"]["results_dir"]) / "metrics" / f"eval-{args.videos}.json"

    tracker = TrackSmoother(cfg["infer"]["track_window"]) if args.track else None
    for weights in args.weights:
        parts = [load_detector(w, cfg, args.device, args.imgsz) for w in weights.split("+")]
        det = parts[0] if len(parts) == 1 else EnsembleDetector(parts)
        if args.sahi:
            det = TiledDetector(det, cfg["infer"]["sahi_tile"], cfg["infer"]["sahi_overlap"])
        name = det.name + ("+track" if tracker else "")
        videos = [catalog[n] for n in names]
        per_video, records = score_videos(det, videos, cfg, tracker, keep := {})
        boxes = Path("runs/eval") / f"{args.videos}-predictions" / f"{name}.json"
        boxes.parent.mkdir(parents=True, exist_ok=True)
        boxes.write_text(json.dumps(keep))  # every box, to rework results without a GPU
        raw = Path("runs/eval") / args.videos / f"{name}.json"  # for scripts/compare.py
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps({n: records[n] for n in unseen}))
        summary = macro(per_video, unseen)
        store = json.loads(out.read_text()) if out.exists() else {}
        store[name] = {
            "stride": cfg["infer"]["stride"],
            "macro": summary,
            "per_video": per_video,
        }
        out.write_text(json.dumps(store, indent=2, allow_nan=False) + "\n")
        print(name, {k: x and round(x, 3) for k, x in summary.items()}, flush=True)


if __name__ == "__main__":
    main()
