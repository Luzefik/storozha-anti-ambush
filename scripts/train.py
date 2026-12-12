#!/usr/bin/env python
"""Final model: one experiment trained on every video except test.

python scripts/train.py y26s-freeze-domain
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from zfpv.config import load_config
from zfpv.data.folds import build_dataset
from zfpv.data.videos import load_catalog
from zfpv.train.fit import check_same_run, fit_any, trained_weights

DATA_OPTIONS = ("balance", "tiles", "paste")  # hard frames would need a final miner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--override", nargs="*", default=[], help="e.g. train.epochs=1")
    args = parser.parse_args()

    cfg = load_config(overrides=args.override)
    spec = yaml.safe_load(Path("config/experiments.yaml").read_text())[args.experiment]
    if spec["arch"] == "ensemble":
        parser.error("an ensemble is not trained: train its members, then evaluate.py a+b")
    sources = spec.pop("data", "all")
    opts = {key: spec.pop(key) for key in DATA_OPTIONS if key in spec}
    cfg["seed"] = spec.pop("seed", cfg["seed"])
    train = [v for v in load_catalog(cfg).values() if v.split != "test"]
    if sources == "zfpv":
        train = [v for v in train if v.split != "new"]
    name = f"{args.experiment}-final"
    check_same_run(
        cfg,
        name,
        yaml.safe_load(Path("config/experiments.yaml").read_text())[args.experiment],
        train,
    )
    if trained_weights(cfg, name) is None:
        fit_any(cfg, name, build_dataset(cfg, name, train, opts), **spec)
    print(trained_weights(cfg, name))


if __name__ == "__main__":
    main()
