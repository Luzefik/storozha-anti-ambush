"""One training run."""

from __future__ import annotations

import gc
import os
from pathlib import Path

from zfpv.train.augment import preset
from zfpv.train.gpu import require_free


def fit(cfg: dict, name: str, data_yaml: Path, weights: str, augment: str, **extra) -> Path:
    """Train and return last.pt.

    last.pt after a fixed number of epochs, not best.pt: picking the epoch on the held-out
    videos is peeking and inflates the score (the Colab runs did that).
    """
    params = dict(cfg["train"]) | extra
    require_free(params["device"], params.pop("min_free_gb"))
    project = Path(params.pop("project")).resolve()

    # own settings file: other projects on this machine share the default one
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
    import torch
    from ultralytics import YOLO, settings

    settings.update({"sync": False})  # no usage reporting
    model = YOLO(weights)
    model.train(
        data=str(Path(data_yaml).resolve()),
        project=str(project),
        name=name,
        exist_ok=True,
        val=False,
        plots=False,
        seed=cfg["seed"],
        **params,
        **preset(augment),
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return project / name / "weights" / "last.pt"
