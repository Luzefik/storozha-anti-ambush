#!/usr/bin/env python
"""Compare models at equal false alarms per minute -> results/comparison-<videos>.md + figure.

python scripts/compare.py --videos new                 # after evaluate.py --videos new
python scripts/compare.py --videos cv --baseline y26s-freeze-before
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from zfpv.config import load_config
from zfpv.eval import operating as op

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_records(videos: str, cfg: dict) -> dict[str, dict]:
    """{model: records}; only complete cross-validations are used."""
    if videos != "cv":
        files = sorted((Path("runs/eval") / videos).glob("*.json"))
        return {f.stem: json.loads(f.read_text()) for f in files}
    out = {}
    project, k = Path(cfg["train"]["project"]), cfg["cv"]["k"]
    for first in sorted(project.glob("*-fold0")):
        exp = first.name.removesuffix("-fold0")
        for tag in ("", "+sahi", "+track", "+sahi+track"):
            files = [project / f"{exp}-fold{i}" / f"records{tag}.json" for i in range(k)]
            if all(f.exists() for f in files):
                out[exp + tag] = {v: r for f in files for v, r in json.loads(f.read_text()).items()}
    return out


def load_metrics(videos: str, model: str, results: Path) -> dict:
    if videos == "cv":
        return json.loads((results / "metrics" / f"cv-{model}.json").read_text())["macro_all"]
    return json.loads((results / "metrics" / f"eval-{videos}.json").read_text())[model]["macro"]


def num(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    return lines + ["| " + " | ".join(r) + " |" for r in rows]


def group_table(title: str, groups: dict[str, dict], order: list[str], keys: list[str]):
    rows = []
    for m in order:
        cells = [groups[m].get(k) for k in keys]
        text = [f"{c['recall']:.2f} (n={c['frames']})" if c else "n/a" for c in cells]
        rows.append([m, *text])
    return ["", f"{title} (frames of all videos pooled):", "", *table(["model", *keys], rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", default="cv")
    parser.add_argument("--baseline")
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(overrides=args.override)
    infer, results = cfg["infer"], Path(cfg["paths"]["results_dir"])
    budget = infer["false_per_minute"]

    records = load_records(args.videos, cfg)
    if not records:
        raise SystemExit(f"nothing to compare for {args.videos!r} yet")
    t = {m: op.threshold_at(r, budget) for m, r in records.items()}
    recall = {m: op.recall_at(r, t[m]) for m, r in records.items()}
    tracks = {m: op.track_recall(r, t[m]) for m, r in records.items()}
    mean = {m: float(np.mean(list(r.values()))) for m, r in recall.items()}
    ci = {m: op.bootstrap_ci(list(r.values())) for m, r in recall.items()}
    order = sorted(records, key=lambda m: -mean[m])
    base = args.baseline if args.baseline in records else order[0]

    rows = []
    for m in order:
        diff = [recall[m][v] - recall[base][v] for v in recall[m]]
        low, high = op.bootstrap_ci(diff)
        versus = "baseline" if m == base else f"{np.mean(diff):+.3f} [{low:+.3f}, {high:+.3f}]"
        k = load_metrics(args.videos, m, results)
        rows.append(
            [
                m,
                f"**{mean[m]:.3f}** [{ci[m][0]:.3f}, {ci[m][1]:.3f}]",
                versus,
                num(float(np.mean(list(tracks[m].values())))),
                *(num(k[x]) for x in ("AP@0.5", "AP@0.5:0.95", "AP@0.25", "precision", "f1")),
            ]
        )
    lines = [
        f"# Model comparison: {args.videos}",
        "",
        f"Recall and track recall at {budget} false alarms per minute (IoU 0.25). Means over "
        f"{len(recall[base])} videos, 95% bootstrap interval over videos. `vs {base}` is the "
        "paired difference: an interval that contains 0 is not evidence of a difference. "
        "Track recall: share of drone appearances found in 3 of 5 consecutive scored frames. "
        "Precision and F1 use confidence 0.25, which is not comparable across architectures.",
        "",
        *table(
            ["model", "recall", f"vs {base}", "track recall", "mAP@0.5", "mAP@0.5:0.95"]
            + ["AP@0.25", "precision", "F1"],
            rows,
        ),
    ]
    edges = infer["size_buckets"]

    def size_of(_, r):
        i = max(j for j, low in enumerate(edges[:-1]) if r["size"] >= low)
        return f">={edges[i]}" if i == len(edges) - 2 else f"{edges[i]}-{edges[i + 1]}"

    sizes = {m: op.recall_by(records[m], t[m], size_of) for m in order}
    keys = [f"{a}-{b}" for a, b in zip(edges, edges[1:])][:-1] + [f">={edges[-2]}"]
    lines += group_table("Recall by drone size, px at model input", sizes, order, keys)

    def occlusion_of(_, r):
        return "occluded" if r["occluded"] else "visible"

    occ = {m: op.recall_by(records[m], t[m], occlusion_of) for m in order}
    lines += group_table("Recall by occlusion", occ, order, ["visible", "occluded"])
    videos = list(recall[base])
    per = [[m, *(num(recall[m].get(v)) for v in videos)] for m in order]
    lines += ["", "Recall per video:", "", *table(["model", *videos], per)]
    (results / f"comparison-{args.videos}.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(order) + 1.2))
    x = [mean[m] for m in order]
    low = [max(0, mean[m] - ci[m][0]) for m in order]
    high = [max(0, ci[m][1] - mean[m]) for m in order]
    ax.errorbar(x, range(len(order)), xerr=[low, high], fmt="o", color="#2a78d6", capsize=3)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"Recall at {budget} false alarms per minute (mean over videos, 95% interval)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    (results / "figures").mkdir(exist_ok=True)
    fig.savefig(results / "figures" / f"comparison-{args.videos}.png", dpi=130)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
