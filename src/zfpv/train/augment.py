"""Augmentation presets for Ultralytics detection training.

Not used because they are silent no-ops for box detection: copy_paste (needs masks),
auto_augment and erasing (classification only). The Colab runs listed them in args.yaml.
"""

from __future__ import annotations


def preset(name: str) -> dict:
    """Keyword arguments for YOLO.train()."""
    if name == "base":
        return {}
    if name != "domain":
        raise ValueError(f"unknown augmentation preset {name!r}")
    import albumentations as A

    # What separates field video from a clean frame: camera shake, messenger compression,
    # dusk, smoke or fog, and grey night / thermal cameras.
    transforms = [
        A.OneOf([A.MotionBlur(blur_limit=(3, 9)), A.GaussianBlur(blur_limit=(3, 5))], p=0.25),
        A.OneOf(
            [A.ImageCompression(quality_range=(25, 70)), A.Downscale(scale_range=(0.4, 0.75))],
            p=0.3,
        ),
        A.OneOf([A.ISONoise(), A.GaussNoise()], p=0.15),
        A.RandomGamma(gamma_limit=(60, 170), p=0.25),
        A.RandomFog(alpha_coef=0.08, p=0.08),
        A.ToGray(p=0.1),
    ]
    return {"augmentations": transforms}
