#!/usr/bin/env python
"""Grad-CAM pictures for YOLO weights, and how often the model looks at the drone.

python scripts/gradcam.py runs/colab/*/weights/best.pt --videos new

Pictures contain licensed frames: they go to runs/gradcam (gitignored), never commit them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from zfpv.config import load_config
from zfpv.data.videos import load_catalog, select
from zfpv.eval.gradcam import YoloGradCam, focus, overlay
from zfpv.eval.yolo_adapter import YoloDetector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--videos", default="new", help="new, train, val, test or names a,b,c")
    parser.add_argument("--per-video", type=int, default=3, help="frames with a drone per video")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()
    if bad := [str(w) for w in args.weights if w.suffix != ".pt"]:
        parser.error(f"Grad-CAM supports YOLO .pt weights only, got {bad}")

    cfg = load_config(overrides=args.override)
    catalog = load_catalog(cfg)
    names = select(catalog, args.videos)
    imgsz = cfg["infer"]["imgsz"]
    out = Path(cfg["paths"]["results_dir"]) / "metrics" / f"gradcam-{args.videos}.json"
    for weights in args.weights:
        cam_of = YoloGradCam(weights, imgsz, args.device)
        detector = YoloDetector(weights, imgsz, args.device)
        folder = Path("runs/gradcam") / args.videos / detector.name
        folder.mkdir(parents=True, exist_ok=True)
        per_video = {}
        for v in (catalog[n] for n in names):
            frames = [i for i in v.frames() if i in v.boxes]
            if not frames:
                continue
            # middles of equal parts, so never the first or last frame of an appearance
            part = len(frames) / args.per_video
            picks = sorted({frames[int((j + 0.5) * part)] for j in range(args.per_video)})
            rows = []
            for i, image in v.read(picks):
                image = np.ascontiguousarray(image)
                cam, score = cam_of(image)
                pred = detector.predict([image])[0]
                pred = pred[pred[:, 4] >= cfg["infer"]["conf_alarm"]]
                rows.append(focus(cam, v.gt(i)) | {"score": score})
                picture = overlay(image, cam, v.gt(i), pred)
                cv2.imwrite(str(folder / f"{v.name}-{i:06d}.jpg"), picture)
            per_video[v.name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        unseen = [n for n in per_video if n not in cfg["new_videos"]["seen_in_training"]]
        unseen = unseen or list(per_video)
        keys = per_video[unseen[0]]
        macro = {k: float(np.mean([per_video[n][k] for n in unseen])) for k in keys}
        store = json.loads(out.read_text()) if out.exists() else {}
        store[detector.name] = {
            "frames_per_video": args.per_video,
            "macro": macro,
            "per_video": per_video,
        }
        out.write_text(json.dumps(store, indent=2) + "\n")
        print(detector.name, {k: round(x, 3) for k, x in macro.items()}, "->", folder, flush=True)


if __name__ == "__main__":
    main()
