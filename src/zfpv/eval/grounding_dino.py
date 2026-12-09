"""Zero-shot reference: Grounding DINO finds a drone from text, trained on none of our data.

If it beats a trained model on unseen videos, that model has learned scenes, not drones.
"""

from __future__ import annotations

import cv2
import numpy as np

from zfpv.data.tiling import nms

PROMPT = "a drone. a quadcopter."  # fixed beforehand, not tuned on the videos it is scored on


class GroundingDinoDetector:
    def __init__(self, model_id: str, device: str, min_score: float = 0.05):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name = f"{model_id.split('/')[-1]}-zeroshot"
        self._device = f"cuda:{device}" if str(device).isdigit() else device
        self._processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self._model = model.to(self._device).eval()
        self._min_score = min_score

    def predict(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        import torch

        out = []
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inputs = self._processor(images=rgb, text=PROMPT, return_tensors="pt")
            inputs = inputs.to(self._device)
            with torch.inference_mode():
                raw = self._model(**inputs)
            found = self._processor.post_process_grounded_object_detection(
                raw,
                inputs["input_ids"],
                threshold=self._min_score,
                text_threshold=self._min_score,
                target_sizes=[frame.shape[:2]],
            )[0]
            boxes = found["boxes"].cpu().numpy().reshape(-1, 4)
            det = np.column_stack([boxes, found["scores"].cpu().numpy()]).astype(float)
            out.append(nms(det, 0.5))
        return out
