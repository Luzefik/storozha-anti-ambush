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
from zfpv.eval.ensemble import EnsembleDetector
from zfpv.eval.run import macro, score_videos
from zfpv.eval.sahi import TiledDetector
from zfpv.eval.tracker import TrackSmoother
from zfpv.train.fit import check_same_run, fit_any, load_detector, trained_weights
from zfpv.train.gpu import require_free
from zfpv.utils import env_info, save_json


DATA_OPTIONS = ("balance", "hard", "tiles", "paste")  # see zfpv.data.extra.extend


def make_detector(cfg: dict, name: str, spec: dict, opts: dict, train: list, k: int):
    """Train this fold unless it is trained already, and load it."""

    def finished(exp: str) -> Path:
        if (path := trained_weights(cfg, f"{exp}-fold{k}")) is None:
            raise SystemExit(f"{name} needs {exp} to be trained first")
        return path

    device = cfg["train"]["device"]
    if spec["arch"] == "ensemble":
        require_free(device, 8)
        return EnsembleDetector([load_detector(finished(m), cfg, device) for m in spec["members"]])
    weights = trained_weights(cfg, name)
    if weights is None:
        require_free(device, cfg["train"]["min_free_gb"])
        miner = finished(opts["hard"]["from"]) if opts.get("hard") else None
        weights = fit_any(cfg, name, build_dataset(cfg, name, train, opts, miner), **spec)
    require_free(device, 4)
    return load_detector(weights, cfg, device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*")
    parser.add_argument("--sahi", action="store_true", help="also predict on tiles")
    parser.add_argument("--track", action="store_true", help="rescore with the tracker")
    parser.add_argument(
        "--predictions", action="store_true", help="score again where boxes were not saved"
    )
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

    tracker = TrackSmoother(cfg["infer"]["track_window"]) if args.track else None
    tag = ("+sahi" if args.sahi else "") + ("+track" if tracker else "")
    for exp in args.experiments:
        spec = dict(experiments[exp])
        # "zfpv": the dataset before it was extended, "all" (default): after
        sources = spec.pop("data", "all")
        opts = {key: spec.pop(key) for key in DATA_OPTIONS if key in spec}
        run_cfg = cfg | {"seed": spec.pop("seed", cfg["seed"])}
        per_video: dict[str, dict] = {}
        for k, fold in enumerate(folds):
            name = f"{exp}-fold{k}"
            done = Path(cfg["train"]["project"]) / name / f"scores{tag}.json"
            train = [v for n, v in catalog.items() if n not in fold]
            if sources == "zfpv":
                train = [v for v in train if v.split != "new"]
            check_same_run(run_cfg, name, experiments[exp], train)
            boxes = done.with_name(f"predictions{tag}.json")
            if not done.exists() or (args.predictions and not boxes.exists()):
                det = make_detector(run_cfg, name, spec, opts, train, k)
                if args.sahi:
                    det = TiledDetector(
                        det, cfg["infer"]["sahi_tile"], cfg["infer"]["sahi_overlap"]
                    )
                held_out = [catalog[n] for n in fold]
                scores, records = score_videos(det, held_out, cfg, tracker, keep := {})
                save_json(boxes, keep)
                save_json(done.with_name(f"records{tag}.json"), records)
                save_json(done, scores)  # last: it marks the fold as finished
            per_video |= json.loads(done.read_text())
        result = {
            "experiment": experiments[exp],
            "folds": folds,
            "macro_all": macro(per_video, list(per_video)),
            "macro_new": macro(per_video, [n for n in per_video if catalog[n].split == "new"]),
            "per_video": per_video,
            "env": env_info(),
        }
        out = Path(cfg["paths"]["results_dir"]) / "metrics" / f"cv-{exp}{tag}.json"
        save_json(out, result)
        print(exp + tag, result["macro_all"], flush=True)


if __name__ == "__main__":
    main()
