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
from zfpv.train.fit import check_same_run, fit_any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--override", nargs="*", default=[], help="e.g. train.epochs=1")
    args = parser.parse_args()

    cfg = load_config(overrides=args.override)
    spec = yaml.safe_load(Path("config/experiments.yaml").read_text())[args.experiment]
    sources = spec.pop("data", "all")
    train = [v for v in load_catalog(cfg).values() if v.split != "test"]
    if sources == "zfpv":
        train = [v for v in train if v.split != "new"]
    name = f"{args.experiment}-final"
    check_same_run(cfg, name, spec, train)
    print(fit_any(cfg, name, build_dataset(cfg, name, train), **spec))


if __name__ == "__main__":
    main()
