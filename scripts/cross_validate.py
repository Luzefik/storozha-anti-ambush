#!/usr/bin/env python
"""Cross-validate experiments from config/experiments.yaml by video. Resumable.

python scripts/cross_validate.py y26s-freeze y26s-freeze-domain
python scripts/cross_validate.py --dry-run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from zfpv.config import load_config
from zfpv.data.folds import build_dataset, make_folds, training_frames
from zfpv.data.videos import load_catalog
from zfpv.eval.run import macro, score_videos
from zfpv.eval.yolo_adapter import YoloDetector
from zfpv.train.fit import fit
from zfpv.utils import env_info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*")
    parser.add_argument("--dry-run", action="store_true", help="print the folds and exit")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_config(overrides=args.override)
    cv = cfg["cv"]
    experiments = yaml.safe_load(Path("config/experiments.yaml").read_text())
    if unknown := set(args.experiments) - set(experiments):
        parser.error(f"unknown experiments {sorted(unknown)}, have {list(experiments)}")

    # the test videos never enter cross-validation
    catalog = {n: v for n, v in load_catalog(cfg).items() if v.split != "test"}
    folds = make_folds(list(catalog.values()), cv["k"], cv["same_footage"])
    if args.dry_run:
        for k, fold in enumerate(folds):
            n = sum(
                len(training_frames(v, cv["stride_pos"], cv["stride_neg"]))
                for name, v in catalog.items()
                if name not in fold
            )
            print(f"fold {k}: held out {', '.join(fold)} | {n} training frames")
        return

    for exp in args.experiments:
        spec = experiments[exp]
        per_video: dict[str, dict] = {}
        for k, fold in enumerate(folds):
            name = f"{exp}-fold{k}"
            done = Path(cfg["train"]["project"]) / name / "scores.json"
            if not done.exists():
                train = [v for n, v in catalog.items() if n not in fold]
                last = fit(cfg, name, build_dataset(cfg, name, train), **spec)
                det = YoloDetector(last, cfg["infer"]["imgsz"], cfg["train"]["device"])
                scores = score_videos(det, [catalog[n] for n in fold], cfg)
                done.write_text(json.dumps(scores, indent=2, allow_nan=False))
            per_video |= json.loads(done.read_text())
        result = {
            "experiment": spec,
            "folds": folds,
            "macro_all": macro(per_video, list(per_video)),
            "macro_new": macro(per_video, [n for n in per_video if catalog[n].split == "new"]),
            "per_video": per_video,
            "env": env_info(),
        }
        out = Path(cfg["paths"]["results_dir"]) / "metrics" / f"cv-{exp}.json"
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(exp, result["macro_all"], flush=True)


if __name__ == "__main__":
    main()
