#!/usr/bin/env python
"""Recompute the headline numbers of the poster and slides from results/metrics/*.json.

python scripts/reproduce.py        # or: make reproduce

Needs neither a GPU nor the gated dataset: it averages the committed per-video scores over
videos, then over seeds, and compares the result with the published numbers. It does not
retrain anything; for that see scripts/night.sh. Exits with an error on a mismatch.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = Path("results/metrics")
FIGURE = Path("results/figures/summary.png")
KEY = "AP@0.5"

# label: (metric files, one per seed; mAP@0.5 published on the poster and in README)
CV = {
    "YOLO26s, freeze 10 (baseline)": (["y26s-freeze", "y26s-freeze-s2", "y26s-freeze-s3"], 0.40),
    "YOLO26s + аугментація": (
        ["y26s-freeze-domain", "y26s-freeze-domain-s2", "y26s-freeze-domain-s3"],
        0.44,
    ),
    "Faster R-CNN R50": (["frcnn-r50"], 0.49),
    "D-FINE-S": (["dfine-s"], 0.49),
    "RF-DETR-M": (["rfdetr-m", "rfdetr-m-s2"], 0.53),
    "Ансамбль RF-DETR-M + YOLO26s": (["ens-rfdetr-y26s", "ens-rfdetr-y26s-s2"], 0.55),
}
# label: (members of the final ensemble, {s} is the seed suffix; published mAP@0.5)
TEST = {
    "Z-FPV-v1 + власні відео": ("rfdetr-m{s}-final@960 + y26s-freeze-domain{s}-final@1280", 0.65),
    "лише Z-FPV-v1": ("rfdetr-m-before{s}-final@960 + y26s-fd-before{s}-final@1280", 0.70),
}

# Palette of the poster and slides
ACCENT, MUTED, INK, SOFT = "#7f1716", "#b3abab", "#1e1e1e", "#6e6e6e"


def mean_over_videos(per_video: dict[str, dict]) -> float:
    """Every video counts the same, whatever its length."""
    values = [v[KEY] for v in per_video.values() if v[KEY] is not None]
    return float(np.mean(values))


def cv_scores() -> dict[str, float]:
    out = {}
    for label, (names, _) in CV.items():
        runs = [json.loads((METRICS / f"cv-{n}.json").read_text()) for n in names]
        out[label] = float(np.mean([mean_over_videos(r["per_video"]) for r in runs]))
    return out


def test_scores() -> dict[str, float]:
    store = json.loads((METRICS / "eval-test.json").read_text())
    return {
        label: float(
            np.mean([mean_over_videos(store[name.format(s=s)]["per_video"]) for s in ("", "-s2")])
        )
        for label, (name, _) in TEST.items()
    }


def draw(cv: dict[str, float], test: dict[str, float]) -> None:
    fig, axes = plt.subplots(
        2, 1, figsize=(8, 4.8), height_ratios=[len(cv), len(test)], layout="constrained"
    )
    panels = [
        (axes[0], cv, "Крос-валідація, 25 відео", "Ансамбль RF-DETR-M + YOLO26s"),
        (axes[1], test, "Фінальний test, 4 відео (ансамбль, навчений на…)", None),
    ]
    for ax, scores, title, accent in panels:
        colors = [ACCENT if accent in (None, k) else MUTED for k in scores]
        bars = ax.barh(list(scores), list(scores.values()), height=0.6, color=colors)
        ax.bar_label(bars, fmt="%.2f", padding=4, color=INK, fontsize=10)
        ax.set_title(title, loc="left", color=ACCENT, fontweight="bold", fontsize=11)
        ax.set_xlim(0, 0.8)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=INK)
        ax.set_xticks([])
    axes[1].set_xlabel("mAP@0.5 (більше краще), середнє за відео й сідами", color=SOFT)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    cv, test = cv_scores(), test_scores()
    wrong = []
    for title, scores, published in (("CV, 25 videos", cv, CV), ("Test, 4 videos", test, TEST)):
        print(f"\n{title}: mAP@0.5")
        for label, value in scores.items():
            expected = published[label][1]
            ok = round(value, 2) == expected
            print(f"  {label:<32} {value:.3f}   published {expected:.2f}   {'ok' if ok else 'NO'}")
            if not ok:
                wrong.append(label)
    draw(cv, test)
    print(f"\nFigure: {FIGURE}")
    if wrong:
        raise SystemExit(f"Published numbers differ for: {', '.join(wrong)}")


if __name__ == "__main__":
    main()
