# storozha-anti-ambush

Vision-based detection of grounded "waiter" FPV drones (*ждуни*) from a ground camera,
in hard conditions: night, small objects, motion blur, partial occlusion.

UCU, course "Artificial Intelligence", semester project, 2026. Built from
[`ucu-ai-course/project-template`](https://github.com/ucu-ai-course/project-template).

![lint](https://github.com/Luzefik/storozha-anti-ambush/actions/workflows/lint.yml/badge.svg)

## Team


## Problem and motivation

Grounded FPV drones fly to a spot, land, and wait for a target with minimal power draw.
They are motionless, often camouflaged, low-contrast, and many are fibre-optic
controlled, so electronic warfare does not see them: visual observation is often the
only channel before the attack. Given a frame from a ground camera, decide whether a
grounded drone is present and return its bounding box.

**Main question:** does targeted expansion of the dataset improve detection on unseen
videos and at night? Secondary: is RGB enough at night, what detection distance is
practical, and does IR help. Full proposal:
[`docs/proposal/`](docs/proposal/).

## Data

- **Z-FPV-v1:** 20 videos, 7196 frames, one class, COCO boxes from CVAT. It is gated and
  **research-use-only**: nothing derived from the frames is ever committed.
- **Our own videos:** `vid1` to `vid10`, 9 of them annotated.
- **Split by video.** 25 videos are used for cross-validation. 4 Z-FPV-v1 videos are kept
  for a single final test.

Data card, licence terms, split table and checksums: [`data/README.md`](data/README.md).

## Approach

1. **Audit** of Z-FPV-v1 (`results/audit/`): box sizes, day/night, empty frames, colour per
   video. Boxes are small: the median is ~41 px on train, ~8.5 px on val and ~17 px on test.
2. **Shared evaluator** for every model library.
   - Main number: recall at **2 false alarms per minute**. Consecutive frames with a false
     box count as one alarm, and boxes match at IoU 0.25.
   - Also reported: AP@0.5, AP@0.25 and track recall.
   - Intervals come from a bootstrap over videos.
3. **Cross-validation by video:** 4 folds, fixed epochs, last weights, leaders repeated over
   seeds. The first single-split runs (EXP-001 to EXP-004) showed that one split is too
   noisy to rank models.
4. **Twelve detectors and two rounds of changes:** YOLO26/11/v8, RF-DETR-M, D-FINE-S,
   Faster R-CNN, plus augmentation, balancing, pasted drones, tiles, SAHI, a tracker and
   ensembles.
5. **Effect of our videos:** the same recipes trained with and without them, compared per
   video.
6. **One final test**, pre-registered in `config/final.yaml`.

## Results

Full report: **[`docs/report.md`](docs/report.md)**. Every run, including the failed ones:
[`results/experiments.md`](results/experiments.md).

**Cross-validation** (25 videos). The full table, with breakdowns by size, occlusion and
video, is in [`results/comparison-cv.md`](results/comparison-cv.md).

| model | seeds | recall at 2 FA/min | mAP@0.5 | AP@0.25 | ms / frame |
|---|---|---|---|---|---|
| YOLO26s, frozen backbone | 3 | 0.268 | 0.40 | 0.47 | ~10 |
| YOLO26s + stronger augmentation | 3 | 0.324 | 0.44 | 0.52 | ~10 |
| RF-DETR-M | 2 | 0.118 | 0.53 | 0.63 | ~25 |
| Faster R-CNN R50 | 1 | 0.298 | 0.49 | 0.59 | ~37 |
| **ensemble RF-DETR-M + YOLO26s** | 2 | **0.334** | **0.55** | **0.65** | ~40 |

**Final test**, run once on `video-10`, `video-14`, `video-23` and `video-24`. Each row is a
mean over 2 seeds; details in [`results/final-test.md`](results/final-test.md).

| ensemble trained on | recall at threshold 0.513 | false alarms / min | mAP@0.5 | AP@0.25 |
|---|---|---|---|---|
| all non-test videos | 0.166 | 0.00 | 0.653 | 0.713 |
| Z-FPV-v1 only | 0.279 | 0.00 | 0.699 | 0.735 |

![CV comparison](results/figures/comparison-cv.png)

Findings:

- **The detector transfers to unseen videos:** mAP@0.5 is 0.65 to 0.70 on the test,
  against 0.75 in cross-validation on the same kind of footage (Z-FPV-v1 videos).
- **Since the midterm**, mAP@0.5 on the same 4 val videos rose from 0.24 to 0.69.
  The metric computation changed too, so this shows direction, not an exact gain.
- **The alarm threshold carried over from cross-validation is too strict on the test.**
  It gave no false alarms there, but recall was only 0.17 to 0.28. The threshold should be
  set per camera, on footage of that scene without drones.
- **Our videos did not help yet** ([`results/video-impact.md`](results/video-impact.md)).
  - For the ensemble, recall moved by -0.046 [-0.079, -0.013] on Z-FPV-v1 videos and by
    -0.031 [-0.056, -0.009] on our own.
  - Likely causes: unannotated drones, a different box convention on close-ups (median IoU
    of matched boxes 0.43 against 0.81), and only 8 very different videos.
- **Small and occluded drones are the open problem.**
  - Drones under 16 px: recall 0.09. Drones of 96 px or more: 0.48.
  - Occluded drones: 0.01.
- **A second seed moves recall by up to 0.075.** Only effects that survive repetition are
  kept.

## Quick start

```bash
make setup                                                  # .venv with CUDA torch
.venv/bin/python scripts/download_data.py                   # Z-FPV-v1, gated, HF_TOKEN in .env
make eval-new                                               # score existing weights (CPU)
.venv/bin/python scripts/cross_validate.py --dry-run        # show the folds
.venv/bin/python scripts/cross_validate.py y26s-freeze      # cross-validate by video (GPU)
.venv/bin/python scripts/train.py y26s-freeze               # final model on all but test
```

Unattended run of every experiment, resumable after a power cut (an interrupted fold goes on
from its last full epoch, no internet needed):

```bash
bash scripts/night.sh start       # also: status, stop, --smoke (CPU rehearsal)
.venv/bin/python scripts/compare.py --videos cv --baseline y26s-freeze-before
.venv/bin/python scripts/evaluate.py WEIGHTS --videos new --sahi --track
.venv/bin/python scripts/evaluate.py gdino:IDEA-Research/grounding-dino-tiny   # zero-shot
.venv/bin/python scripts/gradcam.py WEIGHTS --videos new     # pictures stay in runs/
```

Experiments are listed in `config/experiments.yaml`. Training runs locally on one 24 GB
GPU (RTX 5090 Laptop) and refuses to start while another job holds it
(`train.min_free_gb`). EXP-001 to EXP-010 were trained on Colab; the notebook is kept as a
record and does not run locally.

## Repository structure

```
src/zfpv/data/      frames, coco_to_yolo, split, folds, audit, tiling, extra (hard frames, pasted drones)
src/zfpv/train/     augmentation presets, shared-GPU guard
src/zfpv/eval/      Detector interface (one adapter per library), shared evaluator, operating
                    point, ensemble, tracker, SAHI
scripts/            download_data.py, prepare_data.py, cross_validate.py, train.py, evaluate.py: thin CLIs over src/
config/             default.yaml + splits/video_split_manifest.csv (the split is config)
notebooks/          NN-topic-initials.ipynb, one owner each (see notebooks/README.md)
results/            experiments.md, comparison-cv.md, video-impact.md, final-test.md,
                    metrics/*.json, figures/ (committed, small)
data/               gitignored except data card + checksums
models/             gitignored; weights stay private (see models/README.md)
tests/              leakage guards and conversion tests (no gated data needed)
docs/               report.md, plan.md, proposal, poster, slides, CONTRIBUTING.md
```

## Reproducibility

- **Setup:** splits and folds come from the config, seeds are fixed (42, 43, 44), and every
  run records its training videos in `run.json`.
- **Commands:**
  - `bash scripts/night.sh start` retrains everything in `config/queue.txt`;
  - `scripts/compare.py`, `scripts/video_impact.py` and `scripts/final_report.py` rebuild
    the tables from saved predictions, without a GPU.
- **Hardware:** one RTX 5090 Laptop (24 GB).


## AI usage

## Contribution statement

| Member | Contribution | Responsible for |
|---|---|---|
| Andrii Kulbaba | 50% | TODO |
| Oleksandr Lykhanskyi | 50% | TODO |

## License and citation

| | License |
|---|---|
| Code | MIT, see [`LICENSE`](LICENSE) |
| Data | Z-FPV-v1 terms (research-use-only, gated), see [`data/README.md`](data/README.md) |
| Trained models | Not published; inherit the data terms |
| Text / poster / slides | CC BY 4.0 |
