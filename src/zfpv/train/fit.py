"""One training run."""

from __future__ import annotations

import gc
import json
import os
import shutil
from pathlib import Path

from zfpv.train.augment import preset
from zfpv.train.gpu import require_free
from zfpv.utils import save_atomic, save_json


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
    folder = project / name / "weights"
    last, snapshot = folder / "last.pt", folder / "resume.pt"
    resume = {}
    if snapshot.exists():
        epochs_done = torch.load(snapshot, map_location="cpu", weights_only=False)["epoch"] + 1
        if epochs_done >= params["epochs"]:  # interrupted after the last epoch
            save_atomic(last, lambda tmp: shutil.copyfile(snapshot, tmp))
            return last
        print(f"{name}: resuming after epoch {epochs_done}", flush=True)
        resume = {"resume": str(snapshot), "save_dir": str(project / name)}

    model = YOLO(str(snapshot) if resume else weights)
    # Ultralytics overwrites last.pt in place, so a power cut can destroy it: keep our own copy
    model.add_callback(
        "on_model_save",
        lambda trainer: save_atomic(snapshot, lambda tmp: shutil.copyfile(trainer.last, tmp)),
    )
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
        **resume,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return last


def fit_any(cfg: dict, name: str, data_yaml: Path, arch: str, **spec) -> Path:
    """Train one entry of config/experiments.yaml, whatever its architecture."""
    if arch == "yolo":
        last = fit(cfg, name, data_yaml, **spec)
        os.sync()
        last.with_name("done").touch()  # last.pt also exists after a crash mid-training
        last.with_name("resume.pt").unlink(missing_ok=True)
        return last
    require_free(cfg["train"]["device"], cfg["train"]["min_free_gb"])
    from zfpv.train.torch_fit import fit_torch

    return fit_torch(cfg, name, data_yaml, arch, **spec)


def check_same_run(cfg: dict, name: str, spec: dict, train: list) -> None:
    """Refuse to continue a run that was started with other settings.

    Otherwise old and new folds would be silently averaged into one score.
    """
    skip = {"device", "min_free_gb", "project", "workers"}
    signature = {
        "spec": spec,
        "train": {k: v for k, v in cfg["train"].items() if k not in skip},
        "torch_train": cfg["torch_train"],
        "cv": cfg["cv"],
        "infer": cfg["infer"],
        "crop_black_bars": cfg["crop_black_bars"],
        "seed": cfg["seed"],
        "videos": sorted([v.name, v.n_frames, len(v.boxes)] for v in train),
    }
    signature = json.loads(json.dumps(signature))
    file = Path(cfg["train"]["project"]) / name / "run.json"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        save_json(file, signature)
    elif json.loads(file.read_text()) != signature:
        raise SystemExit(f"{file.parent} was started with other settings: move it away first")


def trained_weights(cfg: dict, name: str) -> Path | None:
    """Weights of a finished run (fit_torch folder or last.pt), None if it has to be trained."""
    folder = Path(cfg["train"]["project"]) / name / "weights"
    if (folder / "zfpv.json").exists():
        return folder
    return folder / "last.pt" if (folder / "done").exists() else None


def load_detector(weights: Path, cfg: dict, device: str, imgsz: int | None = None):
    """The right adapter for a checkpoint: a folder from fit_torch or an Ultralytics .pt."""
    if str(weights).startswith("gdino:"):
        from zfpv.eval.grounding_dino import GroundingDinoDetector

        return GroundingDinoDetector(str(weights).removeprefix("gdino:"), device)
    if Path(weights).is_dir():
        from zfpv.train.torch_fit import TorchDetector

        return TorchDetector(weights, device)
    from zfpv.eval.yolo_adapter import YoloDetector

    return YoloDetector(weights, imgsz or cfg["infer"]["imgsz"], device)
