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
from zfpv.train.fit import fit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--override", nargs="*", default=[], help="e.g. train.epochs=1")
    args = parser.parse_args()

    cfg = load_config(overrides=args.override)
    spec = yaml.safe_load(Path("config/experiments.yaml").read_text())[args.experiment]
    train = [v for v in load_catalog(cfg).values() if v.split != "test"]
    name = f"{args.experiment}-final"
    print(fit(cfg, name, build_dataset(cfg, name, train), **spec))


if __name__ == "__main__":
    main()
