# Experiment log

Every run that produced a number goes here, including the ones that failed.
Same structure as an `exp:` commit body.

## Template

### EXP-000: <short name> (<date>, <who>)

- **Hypothesis:** what you expect and why.
- **Setup:** model, size, `imgsz`, pretrained weights, epochs, seed, git commit,
  config overrides, hardware.
- **Result:** numbers from `results/metrics/<run-id>.json` (shared evaluator only),
  overall and day/night, with the video-level uncertainty.
- **Conclusion:** what changes because of this result.

---

## Shared notes for EXP-001 … EXP-004

- **Evaluator: provisional.** All numbers below come from Ultralytics' own `val` printout
  (`results.csv` of each run), not from the shared evaluator: `zfpv.eval.metrics.evaluate`
  is still `NotImplementedError`. They are fine for comparing runs with each other, not
  for the final report. Day/night and per-video breakdowns need the shared evaluator.
- **Eval split:** the `val` videos of `config/splits/video_split_manifest.csv`
  (`video-20`, `video-6`, `video-18`, night `video-8`; 1127 frames). The `test` videos have
  not been touched.
- **Two numbers per run.** `best` = the epoch Ultralytics keeps as `best.pt`, chosen on the
  same val set, so it is optimistic. `last10` = mean over the last 10 epochs, which is
  what the model sustains. The val curve jumps by ±0.2 mAP between neighbouring epochs
  (`results.csv` of each run), so `last10` is the number to compare.
- **Code:** commit `20e0cf6` (branch `feat/project-scaffold`; no commits since).
  Hardware: Colab GPU (T4 on 2026-10-17; GPU type of later sessions not recorded).
- **Duplicates.** With `seed=42` and `deterministic=True`, restarting the same config on
  the same GPU type reproduces it epoch by epoch. Restarted copies are listed under
  `duplicate_of` in `results/tables/runs_all.csv` and counted once.
- Tables: `results/tables/experiments_summary.{csv,md}`, `results/tables/runs_all.csv`,
  `results/tables/cv_yolo11s_640.csv`. Metrics: `results/metrics/EXP-00N.json`.
  Figures: `results/figures/exp_best_vs_last10.png`, `results/figures/cv_yolo11s_640_folds.png`.
  Regenerated from the Ultralytics run folders by a one-off script (kept outside the repo).

### EXP-001: YOLO26n @640, baseline (2026-10-17 … 10-20, AK)

- **Hypothesis:** an off-the-shelf small YOLO on default settings gives a usable first
  number and shows where it fails.
- **Setup:** `yolo26n.pt` (COCO-pretrained), `imgsz=640`, `epochs=100`, `patience=20`,
  `batch=-1` (auto), `seed=42`, `cache=ram`, default augmentation (`scale=0.5`,
  `mosaic=1.0`). Runs: `yolo26n-640`, `-2`, `-4` (3 independent); `-3` crashed before epoch 1.
- **Result (val, mean ± std over 3 runs):** best mAP50 **0.50 ± 0.04**, best recall
  0.50 ± 0.03; **last10 mAP50 0.16 ± 0.06**, last10 mAP50-95 0.06 ± 0.03.
  Every run peaks at epoch 5–7 and early-stops at 25–27. ~1.9 min/epoch.
- **Conclusion:** the model fits the train videos (train loss falls steadily) but does not
  transfer to the val videos (val cls loss rises): overfitting plus a size shift. Audit:
  median box ~41 px on train vs ~8.5 px on val (`results/audit/per_split.csv`). The single
  "0.56" is a lucky epoch, not the model's level. Next: larger input (EXP-003).

### EXP-002: RT-DETR-l @640 (2026-10-20, AK)

- **Hypothesis:** a transformer detector generalises better across videos than a small CNN.
- **Setup:** `rtdetr-l.pt`, `imgsz=640`, `batch=8`, otherwise as EXP-001 (`cache=False`).
  Runs: `rtdetr-l-640`, `-4` (2 independent); `-2`, `-3` crashed before epoch 1.
- **Result (val, mean ± std over 2 runs):** best mAP50 **0.48 ± 0.02**;
  **last10 mAP50 0.22 ± 0.01**, last10 mAP50-95 0.09. Best epoch 4 in both, early stop at 24.
  **~10.6 min/epoch, 5–6× slower than YOLO26n.**
- **Conclusion:** not better than YOLO26n within the noise, and far more expensive to train
  and to run on a Jetson. Dropped as the main line; a lighter transformer (RF-DETR-S,
  RT-DETR-R18) is the fairer comparison (see "Planned").

### EXP-003: YOLO26n @1280 (2026-10-17 … 10-20, AK)

- **Hypothesis:** the val drones are ~8 px; at 640 they shrink to a few pixels. Doubling the
  input size should raise recall on small objects.
- **Setup:** as EXP-001 but `imgsz=1280`, `cache=disk`. Independent runs: `yolo26n-1280-3`,
  `-6`, `-7`. `yolo26n-1280`, `-2`, `-4`, `-8` reproduce `-3` epoch by epoch, and `-5`
  reproduces `-7` (restarts of the same config).
- **Result (val, mean ± std over 3 runs):** best mAP50 0.51 ± 0.06, best recall 0.46 ± 0.06;
  **last10 mAP50 0.24 ± 0.03** (vs 0.16 at 640), last10 mAP50-95 0.10 ± 0.02 (vs 0.06).
  ~2.9 min/epoch (≈1.5× of 640, not 4×). Still peaks early (epoch 1–15).
- **Conclusion:** the larger input helps the sustained metric (+0.08 mAP50) and is cheap
  enough to become the default. Overfitting remains; `scale` augmentation was never raised
  (all runs `scale=0.5`). Next: `scale=0.9`, and compare 640 vs 1280 under CV, not on one split.

### EXP-004: YOLO11s @640, 4-fold cross-validation by video (2026-10-20, AK)

- **Hypothesis:** with 4 val videos, one split cannot tell configurations apart; CV by
  video shows how much the number depends on which videos are held out.
- **Setup:** pool = train + val videos (16), test untouched. 4 folds by video, night videos
  spread first, then day videos by size, round-robin (notebook `model-evaluations`).
  `yolo11s.pt`, `imgsz=640`, `epochs=50`, `patience=15`, `batch=-1`, `seed=42`, `cache=ram`.
  ~0.9 min/epoch.
- **Result:**

  | fold | val videos | best mAP50 | last10 mAP50 | last10 recall |
  |---|---|---|---|---|
  | 0 | 25 (night), 18, 6, 20 | 0.45 | 0.25 | 0.27 |
  | 1 | 8 (night), 9 (likely thermal), 3, 22 | 0.73 | 0.41 | 0.37 |
  | 2 | 2 (portrait), 21, 17, 12 | 0.57 | 0.40 | 0.41 |
  | 3 | 15, 26, 7, 11 | 0.33 | 0.24 | 0.26 |
  | **mean ± std** | | **0.52 ± 0.15** | **0.33 ± 0.08** | 0.33 ± 0.06 |

- **Conclusion:** the spread between folds (0.33 → 0.73) is larger than any difference
  between models in EXP-001…003. Single-split comparisons on this dataset are not
  reliable; every comparison from now on runs on these 4 folds. Not directly comparable to
  EXP-001…003 (different model and different val videos). Fold 3 (low-colour `video-7`,
  `video-26`) is the weakest: first target for error analysis. Fold 1 (night + thermal) is
  the best: check whether those videos are simply easier (larger boxes).

### EXP-013: Colab models on our own annotated videos (2026-12-09)

- **Hypothesis:** the Colab models (EXP-005, 007 to 010) transfer to footage they never saw.
- **Setup:** `scripts/evaluate.py --videos new`, 1280 px, every 10th frame, shared evaluator.
  `vid2` shows the same footage as Z-FPV-v1 train `video-17`, so it is left out of the mean.
  113 of 4877 boxes sit on no drone and are ignored (`new_videos.ignore` in the config).
- **Result** (mean over 8 videos; recall and false alarms at confidence 0.25, IoU 0.25):

  | run | AP@0.5 | AP@0.25 | recall | false alarms |
  |---|---|---|---|---|
  | exp005-yolo26n-1280-scale09 | 0.001 | 0.005 | 0.020 | 0.234 |
  | exp007-yolov8s-p2-1280 | 0.029 | 0.045 | 0.050 | 0.560 |
  | exp008-yolo26s-1280 | 0.012 | 0.034 | 0.042 | 0.139 |
  | exp009-yolo26n-1280-freeze10 | 0.032 | 0.062 | 0.100 | 0.311 |
  | exp010-yolo11n-1280 | 0.004 | 0.123 | 0.106 | 0.034 |

- **Conclusion:** rejected. Every model scores 1.00 on the leaked `vid2` and almost nothing
  elsewhere: they memorised the training videos. Model size is not the bottleneck, variety
  of footage is. On Z-FPV-v1 val a different model wins on each of the 4 videos, so EXP-005
  to EXP-010 cannot be ranked. `freeze=10` held its score best (last10 mAP50 0.39 against
  0.12 to 0.26) and becomes the default.

### EXP-014: twelve detectors, cross-validated by video (2026-12-10 … 12-11)

- **Hypothesis:** a fair comparison (same folds, fixed epochs, shared evaluator) ranks the
  architectures; adding our own videos to training helps.
- **Setup:** `scripts/cross_validate.py`, 4 folds over 25 videos (`vid2` with `video-17`),
  test videos untouched. YOLO 30 epochs at 1280, torch models 15 epochs at 960, seed 42,
  RTX 5090 laptop. Main number: recall at 2 false alarms per minute (threshold pooled over
  videos), then mAP@0.5. Full table: `results/comparison-cv.md`.
- **Result:** RF-DETR-M has the best mAP@0.5 (0.525) and F1 but recall 0.119; YOLO26s with
  stronger augmentation the best recall (0.348). Drones under 32 px are almost never found.
- **Conclusion:** RF-DETR loses recall only on two videos: `vid7` (an antenna) and `vid3`
  (boxes over the whole frame). Without them its recall would be 0.50, so its false alarms
  are few but confident.

### EXP-015: second round, ensembles and training-set changes (2026-12-11 … 12-12)

- **Hypothesis:** ensembles, augmentation, balancing, pasted small drones and tiles raise
  recall at a fixed false-alarm rate.
- **Setup:** as EXP-014, one change per run (`config/experiments.yaml`, `docs/plan.md`).
  Leaders repeated with seeds 43 and 44; numbers below are means over seeds.
- **Result** (recall at 2 false alarms per minute, mAP@0.5; paired 95% interval over videos):

  | change | seeds | recall | mAP@0.5 |
  |---|---|---|---|
  | YOLO26s + augmentation vs without | 3 | +0.056 [+0.015, +0.103] | +0.042 [0.000, +0.088] |
  | ensemble RF-DETR + YOLO26s vs YOLO26s + augmentation | 2 | +0.009 [-0.033, +0.050] | **+0.105 [+0.052, +0.163]** |
  | RF-DETR + pasted drones vs RF-DETR | 2 | +0.032 [-0.005, +0.076] | +0.022 [-0.021, +0.063] |
  | RF-DETR + pasted drones + augmentation vs RF-DETR | 1 | +0.045 [+0.002, +0.099] | +0.009 |
  | YOLO26s trained with vs without our videos | 2 to 3 | +0.002 [-0.048, +0.060] | -0.043 [-0.099, +0.014] |
  | YOLO26s + pasted drones | 1 | 0.034 (collapse) | -0.011 |
  | balance, tiles, augmentation for D-FINE / Faster R-CNN | 1 | no gain, or worse | no gain |

- **Conclusion:** a second seed alone moved recall by up to 0.075, as much as most single-run
  effects, so only effects that survive repetition count. The ensemble RF-DETR + YOLO26s is
  the best candidate (recall 0.334, mAP@0.5 0.550, about 40 ms per frame). Pasted drones
  make YOLO fire on on-screen interface marks (`video-15`). Hard frames are on hold: many
  confident "false alarms" are drones nobody annotated (`video-2` frames 1055 to 1450), see
  `runs/label-check/`.

### EXP-016: effect of our own videos, paired with Z-FPV-v1-only runs (2026-12-12)

- **Hypothesis:** adding our 9 videos to training helps on both old and new footage.
- **Setup:** the same recipes trained without our videos (`*-before`), same folds, 2 seeds
  each; paired difference per video, 95% bootstrap interval over videos; `vid2` left out
  (same footage as `video-17`). Full table: `results/video-impact.md`.
- **Result** (with minus without, recall at 2 false alarms per minute):

  | model | old videos (n=16) | our videos (n=8) |
  |---|---|---|
  | YOLO26s | -0.053 [-0.108, -0.001] | +0.053 [-0.015, +0.171] |
  | YOLO26s + augmentation | +0.039 [-0.001, +0.093] | +0.003 [-0.021, +0.030] |
  | RF-DETR-M | +0.009 [-0.051, +0.076] | -0.011 [-0.033, +0.000] |
  | ensemble | -0.046 [-0.079, -0.013] | -0.031 [-0.056, -0.009] |

  AP@0.5 and AP@0.25 differences all have intervals containing 0.
- **Conclusion:** no evidence that our videos help; for the ensemble they slightly lower
  recall on both domains. Likely causes: incomplete labels (`video-2`, `video-7`,
  `video-22`), a different box convention on close-ups (our boxes include propellers and
  arms: median IoU of matched boxes 0.43 on our videos against 0.81 on Z-FPV-v1, no time
  shift), and only 8 very different videos (on-screen interface, top views, close-ups).
  AP@0.5 understates our videos; IoU 0.25 metrics fit them better. Repeat after the labels
  are fixed.

### EXP-017: final test, run once (2026-12-12)

- **Hypothesis:** the ensemble chosen on cross-validation (EXP-015) holds up on the unseen
  test videos at the pre-registered threshold.
- **Setup:** `config/final.yaml`, fixed before the test: RF-DETR-M + YOLO26s with
  augmentation, trained on every non-test video (`scripts/train.py`), seeds 42 and 43,
  threshold 0.513; compared with the same recipe trained on Z-FPV-v1 only. Test videos
  `video-10`, `video-14`, `video-23`, `video-24`: 54 s, 139 scored frames with a drone.
  Full table: `results/final-test.md` (`scripts/final_report.py`).
- **Result** (means over seeds and videos):

  | model | recall at 0.513 | per seed | false alarms / min | mAP@0.5 | AP@0.25 |
  |---|---|---|---|---|---|
  | with our videos | 0.166 | 0.213 / 0.118 | 0.00 | 0.653 | 0.713 |
  | with our videos, tracker | 0.159 | 0.243 / 0.075 | 0.00 | 0.661 | 0.721 |
  | Z-FPV-v1 only | 0.279 | 0.098 / 0.459 | 0.00 | 0.699 | 0.735 |
  | Z-FPV-v1 only, tracker | 0.281 | 0.120 / 0.441 | 0.00 | 0.693 | 0.732 |

- **Conclusion:** the detector itself transfers. mAP@0.5 is 0.65 to 0.70 on the test,
  against 0.75 in cross-validation on the 16 Z-FPV-v1 videos, the comparable figure because
  the test videos are all Z-FPV-v1. The 0.55 over all 25 videos includes our harder ones. The threshold from cross-validation is too strict here:
  no false alarm at all, and recall only 0.17 to 0.28. Recall at this threshold is unstable
  (0.10 against 0.46 between two seeds of the same recipe), because many drone scores sit
  just around it. The test is under a minute of video, so one false alarm is already about
  1 per minute, and the two recipes cannot be told apart on it. Not part of the protocol,
  looked at after the test: at threshold 0.3 the first ensemble finds 0.58 of drones with
  about 3 false alarms per minute. A threshold should be set per camera on footage without
  drones, not carried over from other videos.

## Planned

All on the EXP-004 folds, same seed and epochs, compared on `last10` mean ± std.

| id | change | why |
|---|---|---|
| EXP-005 | YOLO26n @640 vs @1280, CV | first fair test of the size hypothesis |
| EXP-006 | best of EXP-005 + `scale=0.9` | train on drones shrunk to val/test size |
| EXP-007 | YOLOv8s-P2 @1280 | extra stride-4 head built for tiny objects |
| EXP-008 | YOLO11s / YOLO26s @1280 | model capacity (n → s) |
| EXP-009 | RF-DETR-S (or RT-DETR-R18) | fair-sized transformer comparison |
| EXP-010 | Faster R-CNN FPN (torchvision) | two-stage reference for small objects |
| EXP-011 | best model + SAHI tiles | proposal item 2 |
| EXP-012 | shared evaluator on test, once | first reportable numbers, day/night, per video |
