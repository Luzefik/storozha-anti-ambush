"""Grad-CAM for YOLO: which pixels made the model say "drone"?

Target: the score of the most confident anchor. Layers: the feature maps entering the
detection head, one heatmap per scale, added up.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


class YoloGradCam:
    def __init__(self, weights: Path, imgsz: int, device: str = "cpu"):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
        from ultralytics import YOLO

        self.imgsz = imgsz
        self._device = f"cuda:{device}" if str(device).isdigit() else device
        self._net = YOLO(str(weights)).model.float().to(self._device).eval()
        # the last module is the detection head, its input is the list of feature maps
        self._net.model[-1].register_forward_pre_hook(self._keep)

    def _keep(self, _module, args):
        self._features = args[0]
        for f in self._features:
            f.retain_grad()

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """BGR frame -> (heatmap of the frame's size in [0, 1], score of the explained box)."""
        import torch

        from zfpv.train.torch_fit import letterbox

        h, w = frame.shape[:2]
        image, r, x, y = letterbox(frame, self.imgsz)
        tensor = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
        # weights may be frozen, gradients flow because the input asks for them
        tensor = tensor.to(self._device).requires_grad_()
        raw = self._net(tensor)[1]
        if "one2one" in raw:
            raw = raw["one2one" if self._net.model[-1].end2end else "one2many"]
        logit = raw["scores"].max()
        logit.backward()
        cam = torch.zeros(1, 1, self.imgsz, self.imgsz, device=self._device)
        for f in self._features:
            weights = f.grad.mean(dim=(2, 3), keepdim=True)
            level = (weights * f.detach()).sum(1, keepdim=True).relu()
            cam += torch.nn.functional.interpolate(
                level, size=(self.imgsz, self.imgsz), mode="bilinear"
            )
        cam = cam[0, 0].cpu().numpy()
        # undo the letterbox
        cam = cam[y : y + round(h * r), x : x + round(w * r)]
        cam = np.clip(cv2.resize(cam, (w, h)), 0, None)
        return cam / max(cam.max(), 1e-12), float(logit.detach().sigmoid())


def focus(cam: np.ndarray, boxes: np.ndarray, pad: float = 0.5) -> dict:
    """How much of the heat is on the drone.

    empty: no heat at all, nothing in the features argued for a drone.
    peak_on_drone: the hottest pixel is on it (the "pointing game").
    energy_on_drone: share of all heat on it; area_share is what a blind model would get.
    Boxes grow by `pad` of their size on every side, since a feature cell is >= 8 px wide.
    """
    h, w = cam.shape
    mask = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        dx, dy = pad * (x2 - x1), pad * (y2 - y1)
        x_lo, y_lo = max(0, int(x1 - dx)), max(0, int(y1 - dy))
        mask[y_lo : int(np.ceil(y2 + dy)), x_lo : int(np.ceil(x2 + dx))] = True
    return {
        "empty": bool(cam.max() <= 0),
        "peak_on_drone": bool(mask.flat[cam.argmax()]) and bool(cam.max() > 0),
        "energy_on_drone": float(cam[mask].sum() / max(cam.sum(), 1e-12)),
        "area_share": float(mask.mean()),
    }


def overlay(frame: np.ndarray, cam: np.ndarray, boxes: np.ndarray, pred: np.ndarray):
    """Frame with the true (green) and predicted (red) boxes, next to the heatmap."""
    heat = cv2.applyColorMap((255 * cam).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.addWeighted(frame, 0.55, heat, 0.45, 0)
    plain = frame.copy()
    for img in (plain, heat):
        for x1, y1, x2, y2 in boxes.astype(int):
            cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 255, 0), 2)
    for x1, y1, x2, y2, score in pred:
        corner = (int(x1), max(15, int(y1) - 8))
        cv2.rectangle(plain, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(plain, f"{score:.2f}", corner, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return np.hstack([plain, heat])
