# Detecting grounded "waiter" FPV drones from a ground camera: report

UCU, course "Artificial Intelligence", semester project, 2026. State as of 2026-12-12.
Every number here comes from the shared evaluator (`src/zfpv/eval/`) and is traced in
[`results/experiments.md`](../results/experiments.md) (EXP-xxx below).

## 1. Task

A grounded FPV drone lands near a road and waits for a target. It does not move, is often
camouflaged and, if fibre-optic controlled, invisible to radio detection. Task: given the
video of a ground camera, raise an alarm when such a drone is in view and draw its box.

**Main question:** does a targeted expansion of the training data (our own videos) improve
detection on unseen videos? Secondary: which detector family fits, and what limits it
(size, night, occlusion).

## 2. Data

| source | videos | used for |
|---|---|---|
| Z-FPV-v1 (gated, research-use-only) | 20 | 16 for training / cross-validation, 4 held out as the test set |
| our own videos (`vid1` to `vid10`) | 9 annotated | training / cross-validation; `vid5` not annotated yet |

- Split **by video, never by frame**: neighbouring frames are near-duplicates.
- `vid2` is the same footage as Z-FPV-v1 `video-17`; the two always stay in one fold.
- Test videos: `video-10`, `video-14`, `video-23`, `video-24` (night). They were scored
  once, at the end (Section 6).
- Licence: no frame, crop or boxed image is committed; only numbers and plots of numbers.

Audit (`results/audit/`): boxes are small (median 41 px on train, 8.5 px and 17 px on the
original val and test videos), 10% of frames have no drone, video sizes and frame rates
differ.

## 3. Method

**Evaluation.** One evaluator for every model library:

- every 10th frame of each video;
- AP@0.5, AP@0.25 and mAP@0.5:0.95;
- recall at **2 false alarms per minute**: a run of consecutive frames with a false box
  counts as one alarm, as an operator would count it. The threshold is pooled over videos
  and the match uses IoU 0.25;
- "track recall": a drone appearance counts as found when it is detected in 3 of 5
  consecutive scored frames.

Uncertainty comes from a bootstrap over **videos** (the independent unit). Model
comparisons use paired differences per video.

**Cross-validation.** 4 folds by video over the 25 non-test videos, fixed numbers of
epochs, last weights (no checkpoint picked on the validation fold). Early single-split
runs showed why: the val metric jumped by ±0.2 mAP between epochs and the spread between
folds (mAP 0.33 to 0.73) was larger than any difference between models (EXP-001 to
EXP-004).

**Models compared** (EXP-014, EXP-015):

- YOLO26n/s, YOLO11n/s and YOLOv8s at 1280 px, 30 epochs;
- RF-DETR-M, D-FINE-S and Faster R-CNN R50 at 960 px, 15 epochs;
- variations: stronger augmentation, frozen backbone, balanced frames per video, pasted
  small drones with decoys, tiles, SAHI, a temporal track smoother;
- ensembles by weighted box fusion.

The leaders were repeated with 2 to 3 seeds.

**Hardware.** One RTX 5090 laptop GPU. Training is resumable after a power cut
(`scripts/night.sh`).

## 4. Cross-validation results

Recall at 2 false alarms per minute, mean over 25 videos, 95% interval over videos.
Full table, per size, per occlusion and per video: [`results/comparison-cv.md`](../results/comparison-cv.md).

| model | seeds | recall | mAP@0.5 | AP@0.25 | ms / frame |
|---|---|---|---|---|---|
| YOLO26s, frozen backbone | 3 | 0.268 | 0.40 | 0.47 | ~10 |
| YOLO26s + stronger augmentation | 3 | 0.324 | 0.44 | 0.52 | ~10 |
| RF-DETR-M | 2 | 0.118 | 0.53 | 0.63 | ~25 |
| D-FINE-S | 1 | 0.214 | 0.50 | 0.60 | ~27 |
| Faster R-CNN R50 | 1 | 0.298 | 0.49 | 0.59 | ~37 |
| **ensemble RF-DETR-M + YOLO26s (aug.)** | 2 | **0.334** | **0.55** | **0.65** | ~40 |
| same ensemble, trained on Z-FPV-v1 only | 2 | 0.378 | 0.56 | 0.66 | ~40 |

![CV comparison](../results/figures/comparison-cv.png)

Findings:

1. **The ensemble is the best overall.** It keeps the recall of YOLO26s and adds the box
   quality of RF-DETR: mAP@0.5 +0.105 [+0.052, +0.163] over YOLO26s alone (paired). The
   same ensemble trained without our videos scores slightly higher (Section 5).
2. **RF-DETR alone has good boxes but low recall at a fixed false-alarm rate.** Almost all
   of its confident false alarms come from two videos: an antenna (`vid7`) and boxes over
   the whole frame (`vid3`).
3. **Stronger augmentation helps YOLO26s:** +0.056 [+0.015, +0.103] recall over 3 seeds.
   Balancing, tiles, SAHI and pasted drones gave no clear gain; most were single runs. Pasted drones even
   made YOLO26s fire on on-screen interface marks.
4. **Seeds matter.** A second seed moved recall by up to 0.075, as much as most single-run
   effects. Only effects that survived repetition are kept.
5. **Limits** (ensemble, frames pooled):

   | condition | recall |
   |---|---|
   | drone under 16 px at model input | 0.09 |
   | drone 96 px or larger | 0.48 |
   | visible drone | 0.37 |
   | occluded drone | **0.01** |

   Small and partly hidden drones, the realistic case for a waiter drone, are the open
   problem.

### Compared with the midterm

The midterm metrics differ from the ones above, so read the comparison as direction, not
as an exact gain. At the midterm, mAP50 came from Ultralytics and pooled the frames of the
val split. Now, AP@0.5 is averaged per video, and each video is scored by a model that
never saw it. On the same 4 videos (`video-20`, `video-6`, `video-18`, `video-8`):

| | model | mAP@0.5 |
|---|---|---|
| midterm | YOLO26n 1280, mean of the last 10 epochs | 0.24 |
| midterm | RT-DETR-l 640, mean of the last 10 epochs | 0.22 |
| now | YOLO26s + augmentation, 3 seeds | 0.54 |
| now | ensemble RF-DETR-M + YOLO26s, 2 seeds | 0.69 |

The midterm cross-validation used YOLO11s at 640 and reached a mean mAP50 of 0.33 over its
folds. Now the ensemble reaches 0.75 on the same 16 Z-FPV-v1 videos.

## 5. Effect of our own videos (main question)

The same recipes were trained without our videos, on the same folds and seeds, and the
two were compared per video (EXP-016, [`results/video-impact.md`](../results/video-impact.md)).
The table shows the difference with minus without, in recall at 2 false alarms per minute.

| model | Z-FPV-v1 videos (n=16) | our videos (n=8) |
|---|---|---|
| YOLO26s | -0.053 [-0.108, -0.001] | +0.053 [-0.015, +0.171] |
| YOLO26s + augmentation | +0.039 [-0.001, +0.093] | +0.003 [-0.021, +0.030] |
| RF-DETR-M | +0.009 [-0.051, +0.076] | -0.011 [-0.033, +0.000] |
| ensemble | -0.046 [-0.079, -0.013] | -0.031 [-0.056, -0.009] |

**Answer so far: no.** Our videos did not improve detection, and for the ensemble they
lowered recall slightly on both domains. We see three reasons, which point to data
quality rather than to the idea:

- **Incomplete labels.** Some frames show a drone with no box: `video-2` frames 1055
  to 1450, `video-7` frame 204, `video-22` frames 54 to 72. A model that finds these drones
  is punished in training and in scoring.
- **A different box convention.** On close-ups our boxes include the arms and propellers,
  while Z-FPV-v1 boxes are tight on the body. Matched boxes overlap with a median IoU of
  only 0.43 on our videos, against 0.81 on Z-FPV-v1, with no time shift. AP@0.5
  understates our videos, so IoU 0.25 metrics are the fairer ones there.
- **Few, very different videos.** There are only 8 of them, with on-screen interfaces,
  top-down views and close-ups.

## 6. Final test (run once)

Fixed before the test in [`config/final.yaml`](../config/final.yaml):

- the ensemble RF-DETR-M + YOLO26s with augmentation, trained on every non-test video;
- seeds 42 and 43;
- alarm threshold 0.513, the 2-false-alarms-per-minute threshold from cross-validation;
- the same recipe trained on Z-FPV-v1 only as the comparison.

Results are in EXP-017 and [`results/final-test.md`](../results/final-test.md).

| model | recall at 0.513 | false alarms / min | mAP@0.5 | AP@0.25 |
|---|---|---|---|---|
| with our videos | 0.166 | 0.00 | 0.653 | 0.713 |
| Z-FPV-v1 only | 0.279 | 0.00 | 0.699 | 0.735 |

The tracker changes little. Each row is a mean over 2 seeds.

- **The detector transfers.** On the test, mAP@0.5 is 0.65 to 0.70. In cross-validation
  the same ensemble scores 0.75 on the 16 Z-FPV-v1 videos, the comparable figure because
  every test video is from Z-FPV-v1. Unseen videos cost only a little.
- **The carried-over threshold is too strict.** On the test it gave no false alarm at all,
  and found only 17 to 28% of the drones. We looked at other thresholds only after the
  test, so this is outside the protocol: at a threshold of 0.3 the first ensemble finds 58%
  of the drones with about 3 false alarms per minute. A threshold should be set per camera,
  on footage of that scene without drones.
- **The test is too small to rank the two recipes.** It has 54 s of video and 139 scored
  frames with a drone, so a single false alarm already counts as about 1 per minute. Recall
  at the threshold also differed between two seeds of one recipe: 0.10 against 0.46.

## 7. Conclusions

1. Under fair, video-level evaluation, an **ensemble of RF-DETR-M and YOLO26s** is the best
   detector we found, at about 40 ms per frame. Its mAP@0.5 is:
   - 0.55 in cross-validation over all 25 videos;
   - 0.75 in cross-validation on the 16 Z-FPV-v1 videos;
   - 0.65 to 0.70 on the unseen test videos.
2. **Adding our videos did not help yet.** The cause is label quality and consistency, not
   evidence against expanding the data.
3. Drones that are **small (under 16 px) or occluded** are almost never found.
4. **Single runs and single splits mislead** on a dataset of about 30 videos: fold spread
   and seed spread are as large as most method effects.

## 8. Limitations and next steps

- Fix the labels under one convention: a box around the whole drone, propellers included.
  Start with `video-2` and annotate `vid5`. Then repeat EXP-016.
- Record drone-free footage of the same scenes, to set the alarm threshold per camera and to
  mine hard negatives safely. Hard-negative mining was paused, because many of its
  confident "false alarms" were unannotated drones.
- Add more test videos, including our own, so that recipes can be told apart at the end.
- Detecting small and occluded drones may need a higher input resolution or tiling trained
  together with the model. Temporal context beyond the track smoother may also help.

## Reproduce

```bash
bash scripts/night.sh start                       # every experiment in config/queue.txt
.venv/bin/python scripts/compare.py --videos cv   # results/comparison-cv.md
.venv/bin/python scripts/video_impact.py          # results/video-impact.md
.venv/bin/python scripts/final_report.py          # results/final-test.md
```

The weights are not published. They inherit the Z-FPV-v1 terms.
