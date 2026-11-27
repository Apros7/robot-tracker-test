# Handover 2026-10-25: several objects, sharper camera, picking anywhere in the reach

What changed in the root code today. Nothing in `prioritization/` was touched. Read `AGENTS.md` first: it has the details, constants and reasons. This file says what state things are in and what to do next.

**Status on the rig:** the operator ran `belt_pick.py` with everything below and reports that it works. No pick log was kept, so there are no numbers: picks per minute, misses, and the move-time lines (see 4).

**Nothing is committed.** `git status` shows today's and yesterday's work as modified or untracked. Commit it before you start.

## How to run it

Same as yesterday (`handover24.10.md`, "How to start belt_pick.py"):

```
cd ~/robot-tracker-test && .venv/bin/python live.py --source 0 --host 0.0.0.0   # terminal 1, wait for "model ... ready"
cd ~/robot-tracker-test && python3 belt_pick.py                                  # terminal 2, system python3
```

`live.py` now prints `camera 2048x1536, autofocus 0, focus 20` at start. If it doesn't, the camera is not in the mode the rest assumes.

Tests: `.venv/bin/python -m unittest test_belt_tracker.py test_live.py test_calibration.py test_robot_calibration.py` (72, all pass).

## 1. Several objects at once (`belt_tracker.py`)

- Every detection moving at least `MOVE_MM_S` (60 mm/s) gets its own track and prediction. Still ones get none. A track that stops loses its prediction.
- One belt speed is fitted over all tracks (`shared_slope`).
- Matching is greedy, nearest pairs first. Two cases are weak and untested on the rig:
  - a new object arriving within 40 mm of where a coasting track is predicted is taken as that track;
  - two objects crossing each other.
- `/pick` lists all of them, earliest first.

## 2. Camera at 2048×1536, detector on full resolution (`live.py`)

- The webcam opens as MJPEG at `CAMERA_SIZE` (2048×1536, `--camera-size`), with autofocus off and focus 20, on every start. The old "focus is lost after a reboot" problem is gone.
- Everything except the detector still works on a 640×480 view: page, crop, calibration, tracker, `/point`. Only the detector gets the sharp crop. Because of that, `settings.json` and `robot_cal.json` were kept, and `camera_cal_id` is unchanged (`02516b6203`).
- **Why:** measured on a recording (section 5), YOLOE found 94 % of knives and 82 % of forks, against 67 % and 59 % before. Spoons were 100 % in both.
- **Timestamps:** frames are now stamped before JPEG decoding (`LatestFrame._run`: `grab()`, stamp, then `retrieve()`). Decoding takes 22–37 ms at this size. Stamping after it made the robot late by about 10 mm, which the operator noticed.
- The camera gives 14.9 fps in every mode, including the old one, so the higher resolution adds no frame delay. The loop runs at about 10 fps with a 67 ms detector.

## 3. The class name is still unreliable

- The robot picks every class, so this doesn't matter for picking today.
- YOLOE calls a knife "knife" about 49 % of the time and a fork "fork" 34 %.
- Other prompt words ("metal fork", "table fork") and a bigger `imgsz` (1024, 1280) were tried, and they made it worse. Forks were named correctly 0–8 % of the time. Don't retry those.
- If sorting by class is ever needed, it takes fine-tuning (see 5).

## 4. Picking anywhere in the reach, and straight on to the next object (`belt_pick.py`)

The operator asked for this, and it's `prioritization/PORTING.md` steps 4 and 5, written against the root code.

- **`Picker.plan_hover`:** from where the robot is, the earliest belt x inside the reach that it can be `HOVER_MM` above before the object gets there, at the object's y.
- **`Picker.run` / `choose`:** after a drop, the robot goes straight to the next object it can catch. It goes to the waiting point only when none is catchable.
- **`belt_tracker.PAST_PICK_MM`** is now 350, so crossed objects stay in `/pick` while still in the reach (it ends about 280 mm past the tracker's pick line on this rig). Their `t_pick` is in the past.
- **The move time is a placeholder:** `MOVE_FIXED_S` 0.15 s + distance / `MOVE_MM_S` 500, plus `SETTLE_S` 0.05. Each pick prints `to hover over belt x …: estimated … s, took … s`. Collect those lines and tune the two constants. If "took" is regularly longer, the robot falls back to the `late by …` jump (`CATCH_S`).
- **Not done:** choosing a better order between objects (step 8, `prioritization/prioritize.py`). The robot takes them in arrival order.

## 5. Detection measurement (`detection_eval/`, `recordings/`)

**The data**
- `recordings/2026-10-25_knives_forks/` (not committed, 690 MB in all) holds 2825 frames at 2048×1536 and 15 fps, with the belt at 70 %. Objects are on the belt in frames 1963–2389. Knives, forks and spoons are at many angles, up to four at once.
- `gt.json` has the ground truth: outlines from the difference to the empty belt, with glare removed (`ground_truth.py`), and the class labelled by eye per object. That gives 421 whole objects plus 272 empty frames.

**The scripts**
- `record.py` records more clips (stop `live.py` first).
- `zero_shot.py` scores YOLOE setups. Results are in `zero_shot.json` and in AGENTS.md "Detection".
- `evaluate.py` does the scoring for both.

**The fine-tuning, which is not finished**
- `make_dataset.py` (done; `dataset/`, split by object into two folds), then `train.py`, then `finetuned.py` for the scores, then `render.py` for a side-by-side video.
- Training was stopped at about epoch 15 of 40 of fold a, to free the GPU for the robot test. The checkpoint in `dataset/runs/yolo26s-seg_a/` is partial: retrain, don't use it.
- `finetuned.py` and `render.py` have never been run.
- To resume, with `live.py` stopped, from the repo root:
  ```
  cd models && for f in a b; do ../.venv/bin/python ../detection_eval/train.py ../recordings/2026-10-25_knives_forks/dataset $f yolo26s-seg.pt 40 1024; done
  cd .. && .venv/bin/python detection_eval/finetuned.py recordings/2026-10-25_knives_forks yolo26s-seg
  ```
  That takes about 85 min for both folds.
- Limits: batch 2 and validation off, otherwise the 7.6 GB Jetson runs out of memory. Disk has 3.5 GB free and each run writes about 230 MB.
- The dataset is small: 3 forks and 5 knives, reused on a single day. Treat a good score as a first sign, not proof.

## Open points, roughly in order

1. **Pick log** (`PORTING.md` step 1): one CSV line per attempt, so cycle time, misses and the move-time estimate can be measured instead of guessed.
2. **Tune `MOVE_FIXED_S` / `MOVE_MM_S`** from the printed lines, or from `prioritization/measure_motion.py` (step 2).
3. **Choose between objects** (step 8). `/pick` now has everything it needs, including crossed objects.
4. **Touching or overlapping cutlery:** untested. The ground-truth method can't separate touching objects, so those outlines need labelling by hand.
5. **Fine-tuning**, if the class is ever needed (section 5).
6. **`CAMERA_LATENCY_S`** is still 0. The remaining delay (exposure to USB) was never measured.

## For the prioritization work

`prioritization/PORTING.md` was written against yesterday's root code. Re-read the root before porting. Differences:

- **Steps 4 and 5 are done**, but without the planner. They use a simple move-time estimate (section 4); `planner.Motion` from measured data could replace `Picker.move_time`.
- **`next_pick`** is now used only by `belt_follow.py`. `belt_pick.py` uses `Picker.choose`, which is where `prioritize.choose` would go.
- **`/pick`** has more than one object and includes crossed ones (negative `in_s`). There is no `size_mm` in it yet, although the tracker computes it.
- **The gripper:** the drop's opening is now joined, and the pre-close done, in `prepare_gripper`. That runs during the move to the next object, not after the move back to the waiting point.
