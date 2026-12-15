"""Training loop and detector for models outside Ultralytics.

hf: any transformers object detector (RF-DETR, D-FINE, DEIMv2, RT-DETRv2)
fasterrcnn: torchvision Faster R-CNN R50-FPN v2

All take the same letterboxed square and the same augmentation, so a difference in score
comes from the model.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from zfpv.train.augment import preset
from zfpv.utils import save_atomic, save_json, set_seed


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """-> (size x size image, scale, x offset, y offset)."""
    h, w = image.shape[:2]
    r = size / max(h, w)
    nh, nw = min(size, round(h * r)), min(size, round(w * r))
    x, y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[y : y + nh, x : x + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, x, y


def random_view(image, boxes, rng: random.Random):
    """Flip, zoom and shift. Keeps a box when at least 40% of it stays in view."""
    h, w = image.shape[:2]
    if rng.random() < 0.5:
        image = image[:, ::-1]
        if len(boxes):
            boxes = np.column_stack([w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]])
    s = math.exp(rng.uniform(math.log(0.5), math.log(1.6)))
    tx, ty = rng.uniform(0, 1) * (w - w * s), rng.uniform(0, 1) * (h - h * s)
    image = cv2.warpAffine(
        np.ascontiguousarray(image),
        np.float32([[s, 0, tx], [0, s, ty]]),
        (w, h),
        borderValue=(114, 114, 114),
    )
    if len(boxes):
        moved = boxes * s + [tx, ty, tx, ty]
        clipped = np.clip(moved, 0, [w, h, w, h])
        area = np.prod(moved[:, 2:] - moved[:, :2], axis=1)
        seen = np.prod(clipped[:, 2:] - clipped[:, :2], axis=1)
        # both corners can clip to the same edge, so check each side too
        ok = (clipped[:, 2:] - clipped[:, :2] > 1).all(axis=1) & (seen >= 0.4 * area)
        boxes = clipped[ok]
    return image, boxes


class YoloListDataset(Dataset):
    """Frames and labels written by zfpv.data.folds.build_dataset."""

    def __init__(self, list_file: Path, size: int, augment: str, seed: int):
        self.paths = Path(list_file).read_text().split("\n")[:-1]
        self.size, self.seed, self.epoch = size, seed, 0
        self.pixel = None
        if transforms := preset(augment).get("augmentations"):
            import albumentations as A

            self.pixel = A.Compose(transforms)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = Path(self.paths[i])
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        label = Path(str(path.parent).replace("/images/", "/labels/")) / f"{path.stem}.txt"
        rows = np.array(label.read_text().split(), float).reshape(-1, 5)
        cxcywh = rows[:, 1:] * [w, h, w, h]
        boxes = np.hstack([cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2])
        image, boxes = random_view(image, boxes, random.Random(f"{self.seed}-{self.epoch}-{i}"))
        if self.pixel:
            image = self.pixel(image=image)["image"]
        image, r, x, y = letterbox(image, self.size)
        boxes = (boxes * r + [x, y, x, y]).astype(np.float32).reshape(-1, 4)
        rgb = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).float() / 255
        return rgb, torch.from_numpy(boxes)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


class HFModel(torch.nn.Module):
    def __init__(self, source: str):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.net = AutoModelForObjectDetection.from_pretrained(
            source, id2label={0: "drone"}, label2id={"drone": 0}, ignore_mismatched_sizes=True
        )
        proc = AutoImageProcessor.from_pretrained(source)
        norm = bool(proc.do_normalize)
        mean = proc.image_mean if norm else [0.0, 0.0, 0.0]
        std = proc.image_std if norm else [1.0, 1.0, 1.0]
        self.register_buffer("mean", torch.tensor(mean).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(3, 1, 1), persistent=False)
        self.processor = proc

    def loss(self, images, boxes):
        size = images.shape[-1]
        labels = []
        for b in boxes:
            xy, wh = (b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]
            classes = torch.zeros(len(b), dtype=torch.long, device=b.device)
            labels.append({"class_labels": classes, "boxes": torch.cat([xy, wh], 1) / size})
        return self.net(pixel_values=(images - self.mean) / self.std, labels=labels).loss

    def detect(self, images):
        """-> [(K, 5) xyxy + score in input pixels]."""
        out = self.net(pixel_values=(images - self.mean) / self.std)
        size = images.shape[-1]
        score = out.logits.float().sigmoid().amax(-1)
        cxcywh = out.pred_boxes.float() * size
        xyxy = torch.cat(
            [cxcywh[..., :2] - cxcywh[..., 2:] / 2, cxcywh[..., :2] + cxcywh[..., 2:] / 2], -1
        )
        return [torch.cat([b, s[:, None]], 1) for b, s in zip(xyxy, score)]

    def save(self, folder: Path):
        self.net.save_pretrained(folder)
        self.processor.save_pretrained(folder)

    def backbone_parameters(self):
        return {id(p) for n, p in self.net.named_parameters() if "backbone" in n}


class FasterRCNN(torch.nn.Module):
    def __init__(self, source: str, size: int):
        super().__init__()
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        pretrained = not Path(source).is_dir()
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
        # low score threshold: the evaluator needs the whole precision-recall curve
        self.net = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            weights_backbone=None,
            min_size=size,
            max_size=size,
            box_score_thresh=0.001,
        )
        head = self.net.roi_heads.box_predictor
        self.net.roi_heads.box_predictor = FastRCNNPredictor(head.cls_score.in_features, 2)
        if not pretrained:
            state = torch.load(Path(source) / "model.pt", map_location="cpu", weights_only=True)
            self.net.load_state_dict(state)

    def loss(self, images, boxes):
        ones = [torch.ones(len(b), dtype=torch.long, device=b.device) for b in boxes]
        targets = [{"boxes": b, "labels": o} for b, o in zip(boxes, ones)]
        return sum(self.net(list(images), targets).values())

    def detect(self, images):
        return [torch.cat([o["boxes"], o["scores"][:, None]], 1) for o in self.net(list(images))]

    def save(self, folder: Path):
        torch.save(self.net.state_dict(), folder / "model.pt")

    def backbone_parameters(self):
        return {id(p) for n, p in self.net.named_parameters() if n.startswith("backbone.body")}


def build(arch: str, source: str, size: int) -> torch.nn.Module:
    if arch == "hf":
        return HFModel(source)
    if arch == "fasterrcnn":
        return FasterRCNN(source, size)
    raise ValueError(f"unknown arch {arch!r}")


def autocast(device: torch.device):
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def fit_torch(
    cfg, name, data_yaml, arch: str, weights: str, augment: str, imgsz: int, batch=None
) -> Path:
    params = cfg["torch_train"]
    device = _device(cfg["train"]["device"])
    set_seed(cfg["seed"])
    model = build(arch, weights, imgsz).to(device)

    slow = model.backbone_parameters()
    groups = [
        {
            "params": [p for p in model.parameters() if p.requires_grad and id(p) in slow],
            "lr": params["lr_backbone"],
        },
        {
            "params": [p for p in model.parameters() if p.requires_grad and id(p) not in slow],
            "lr": params["lr"],
        },
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=params["weight_decay"])
    data = YoloListDataset(Path(data_yaml).parent / "train.txt", imgsz, augment, cfg["seed"])
    workers = cfg["train"]["workers"]
    batch = min(batch or params["batch"], len(data))
    loader = DataLoader(
        data,
        batch,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    total = params["epochs"] * len(loader)
    warmup = min(params["warmup_steps"], max(1, total // 10))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    out = Path(cfg["train"]["project"]) / name / "weights"
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "resume.pt"
    first = 0
    if snapshot.exists():
        state = torch.load(snapshot, map_location="cpu", weights_only=True)
        first = state["epochs_done"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        del state
        print(f"{name}: resuming after epoch {first}", flush=True)
    model.train()
    for epoch in range(first, params["epochs"]):
        set_seed(cfg["seed"] + epoch)  # the same shuffling whether or not it was interrupted
        data.epoch = epoch  # workers are restarted every epoch and see this
        losses = []
        for images, boxes in loader:
            images, boxes = images.to(device), [b.to(device) for b in boxes]
            with autocast(device):
                loss = model.loss(images, boxes)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: loss is {loss.item()} in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1 if arch == "hf" else 10.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        print(f"{name} epoch {epoch + 1}/{params['epochs']} loss {np.mean(losses):.4f}", flush=True)
        state = {
            "epochs_done": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        save_atomic(snapshot, lambda tmp: torch.save(state, tmp))
    model.save(out)
    os.sync()
    # written last: its presence means the weights are complete
    save_json(out / "zfpv.json", {"arch": arch, "imgsz": imgsz})
    snapshot.unlink(missing_ok=True)
    return out


class TorchDetector:
    """zfpv.eval.detector.Detector for a folder saved by fit_torch. Takes BGR frames."""

    def __init__(self, folder: Path, device: str):
        meta = json.loads((Path(folder) / "zfpv.json").read_text())
        self.imgsz = meta["imgsz"]
        self.name = f"{Path(folder).parent.name}@{self.imgsz}"
        self._device = _device(device)
        self._model = build(meta["arch"], str(folder), self.imgsz).to(self._device).eval()

    @torch.inference_mode()
    def predict(self, frames):
        out = []
        for frame in frames:
            h, w = frame.shape[:2]
            image, r, x, y = letterbox(frame, self.imgsz)
            rgb = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).float() / 255
            with autocast(self._device):
                det = self._model.detect(rgb[None].to(self._device))[0]
            det = det.float().cpu().numpy().astype(float)
            det[:, :4] = np.clip((det[:, :4] - [x, y, x, y]) / r, 0, [w, h, w, h])
            out.append(det[det[:, 4] >= 0.001])
        return out


def _device(name: str) -> torch.device:
    return torch.device(f"cuda:{name}" if str(name).isdigit() else name)
