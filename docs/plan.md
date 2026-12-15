# Plan: round 2 of experiments

Started 2026-12-11. Results: `results/experiments.md`, `results/comparison-cv.md`.

## Where round 1 left us

| problem | evidence |
|---|---|
| false alarms | RF-DETR has the best mAP@0.5 (0.525) but recall 0.119 at 2 false alarms per minute |
| small drones | under 32 px almost never found, by any model |
| unseen places | best mAP@0.5 on the new videos is about 0.11 |
| too little footage | 25 videos, so most differences are within the noise |

## Rules

- Decided before looking at results: the main number is **recall at 2 false alarms per
  minute**, the second one **mAP@0.5**. Both with a paired interval over videos.
- One change per experiment. Combine only what helped on its own.
- The more variants are tried on the same folds, the more the best one is luck. The best
  2 or 3 are therefore trained again with a second seed before anything is claimed.
- Test videos stay untouched until one final model is chosen, then are used **once**.
- Hard frames are mined with the model of the same fold, never from held-out videos.

## Steps

1. **Ensembles** of finished models: nothing to train.
2. **Stronger augmentation** for RF-DETR, D-FINE, Faster R-CNN (it lifted YOLO26s from 0.236 to 0.348).
3. **Hard frames**: add frames where the model raised false alarms. Control: as many random frames.
4. **Balance**: the same number of frames from every video.
5. **Small drones**: pasted small drones (with unlabelled decoys), training on tiles.
6. **Second seed** for the baseline, the before/after question and the leaders.
7. **Combine** what helped, choose the final model.
8. **Final test**, once, then the report.

Run: `bash scripts/night.sh start`; the order is in `config/queue.txt`.

## What only the team can add

- Videos without a drone, from the same camera and places as those with one.
- vid5 is not annotated; vid8 marks every box as occluded.

## Round 3 (from 2026-12-12)

Round 2 showed that a second seed of the same model moves recall by about 0.07
(y26s-freeze-domain: 0.348, then 0.273). The interval over videos does not include that.

1. **Repeat** every result worth reporting with 2 to 3 seeds; report the mean over seeds.
2. **Ensembles** from the second-seed models, and with RF-DETR + pasted drones.
3. **Pasted drones, more natural** (noise and blur of the background), for YOLO too:
   now YOLO learns to fire on the paste itself (video-15 interface marks).
4. **Corrected annotations** (team): then hard frames, and retrain the leaders.
5. **Choose one model** by mean over seeds, recall at 2 false alarms per minute first.
6. **Final test** once, then report and slides.
