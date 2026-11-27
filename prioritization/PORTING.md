# Porting the pickup ideas into the main folder

`prioritization/` is where the ideas were worked out. The main folder (root `belt_pick.py`, `robot_calibration.py`, `live.py`, `belt_tracker.py`) is where they go, **one step at a time**. Each step is small, changes one behaviour, and is checked on the rig before the next. Port the idea into the root code as it is then. Do not copy files from here over root files: this folder's `belt_pick.py` is based on the old `robot-controller` version, and the root one has been rewritten around `RobotCal`.

Written 2026-10-24 against the root code as it was then (`belt_pick.Picker` with `goto(x_mm, y_mm, mm)`, `above()`, `cal.reach(y_mm, RADIUS)`, `cal.drop`, `next_pick()`, `refresh()`). Re-read the root code before each step.

## Before the first step

1. **Root robot calibration done on the rig.** `python3 robot_calibration.py` in the root has written `robot_cal.json`, and root `belt_pick.py` picks on a slow belt. Everything below plans in robot coordinates through `RobotCal`.
2. **Pick line checked after the camera recalibration.** `pick_distance_mm` (523.8 in `settings.json`) was set before the camera scale was corrected by 4 %. Redo it with root `belt_follow.py --calibrate`, or confirm the tape calibration covers it.
3. **Camera focus fixed** (manual focus 20, autofocus off), ideally set by `live.py` at start. Autofocus changes the scale and can lose focus completely.
4. **A baseline.** Run root `belt_pick.py` unchanged at a fixed belt % with a fixed set of objects, and write down picks/min, misses and skips. Every step is compared against this.
5. **Agree on the `/pick` contract.** The robot side relies on `speed_mm_s`, `pick_line_mm` and, per pick, `id`, `t_pick`, `y_mm` and `angle_deg`. Steps 7 and 8 also want `size_mm` and more than one pick.

## Steps

Each step lists: what changes in the root, what it needs, how to check it, and the expected gain. Gains are from `planner.py` with guessed timings (belt 300 mm/s). Today's cycle is about 2.4 s per pick once over the object.

### 1. Log every pick (no behaviour change)
- **Root:** in `Picker.pick()` / `drop()`, append one line per attempt to a CSV: id, y, belt speed, start lateness, and timestamps for hover reached, down, closed, lifted, dropped, released. Record the result (picked / skipped / nothing gripped) and the reason.
- **Check:** the baseline run produces the log.
- **Why first:** every later step is measured with it.

### 2. Measure reach and timing (no behaviour change)
- **Root:** add `measure_motion.py` (from here) and `fit_motion()` (from `planner.py`). It needs the root's `controller.py` and `robot_cal.json`.
- **Run it:** it writes `robot_motion.json` with the measured reach per direction at pick height, accel, per-command time, and gripper close and release times.
- **Check:** `worst_miss_s` is small (under about 30 ms). The reach over the belt is at least the 290 mm `RADIUS`, or note where it's smaller.

### 3. The planner, as a check only (no behaviour change)
- **Root:** add `planner.py` (`Motion`, `Sequence`, `plan_pick`, `travel_of`) and its tests. Pass the root's `RobotCal` straight in: it has `to_robot()` and `along`. `Frame` isn't needed in the root. Build `Motion` from `robot_motion.json` with `radius = RADIUS`. Build `Sequence` from root `belt_pick.py`'s settings: `HOVER_MM`, `DESCEND_S`, measured `close_s`, `CLOSE_EXTRA_S`, `cal.drop`, `DROP_ABOVE_MM`.
- **In `Picker.pick()`:** compute the plan first and log its predicted down time, lifted time and released time next to the real ones from step 1. The robot still behaves as before.
- **Check:** predicted and real phase times agree within about 50 ms. If they don't, fix the model before trusting it.
- **Note:** the root plans in belt x (`x_at`, `t_at`), the planner in robot XY. Convert at the edges: belt x now = `pick_line_mm − speed × (t_pick − now)`.

### 4. Don't go back to the wait pose when something is coming (about −0.5 s per pick)
- **Root:** in `Picker.run()`, after `drop()`, check `/pick` first. If there's a pick, go straight to it, and call `wait_pose()` only when there's none (once, not every loop). This is this folder's `run()` with the `self.waiting` flag.
- **Needs:** nothing new. It works with the one-object tracker too.
- **Check:** the log shows no wait-pose move between back-to-back picks, and the time from release to the next hover gets shorter.

### 5. Skip impossible objects early and hover where the plan says
- **Root:** in `Picker.pick()`, run `plan_pick` from the robot's current XY and when it's free. Skip at once if it can't be done, instead of moving and then printing "past the reach, skipped". Start the hover at the plan's down point instead of `x_in + PICK_INSIDE_MM`; the late-handling loop stays. Also check the end of the follow against the measured reach.
- **Needs:** steps 2 and 3.
- **Check:** fewer "late" and "past the reach" lines, and no wasted moves toward objects it then skips.

### 6. Shorter moves around the pick (about −0.3 s)
- **Root settings, one at a time:**
  - `HOVER_MM` 40 → about 15, with a matching shorter `DESCEND_S`.
  - Lift only as high as needed.
  - `DROP_ABOVE_MM` 40 → about 15.
- **Check:** no finger drags on the belt or the chute (the start check's Z must be good), and the planner's predictions still match.

### 7. Faster gripper (about −0.5 s)
1. Close at full servo speed.
2. Replace the fixed `CLOSE_EXTRA_S` (0.3 s) with "closed" detected from the servo position or load (`~/gripper/gripper_v2_control.py` reads both).
3. Pre-close to the object's width plus a few mm. This needs `size_mm` in `/pick`, a tracker change: `belt_tracker` already computes it in `_remember_angles`.
- **Check:** grip success rate in the log doesn't drop.

### 8. Choose between objects (`prioritize.choose`)
- **Root:** add `prioritize.py`. In `run()`, replace `next_pick()` with `choose(targets_from_pick(data, now, done), speed, cal, motion, seq, robot_xy)`, and pick its target.
- **Needs:** a tracker that follows several objects and sends them all in `/pick`. Ideally also objects already past the pick line but still in reach (today `/pick` only lists x < `PICK_LINE_MM`).
- **Check:** with several objects close together on the belt, picks/min goes up and objects aren't lost.

### 9. Drop chutes beside the belt (about −0.2 s)
- **Root:** a chute on each side of the belt, `cal.drop` becoming one drop spot per side, and the nearer one used. Release while still moving toward it.
- **Needs:** the hardware chutes, and the drop spots added to the root calibration.

### 10. No full stop between moves (investigate)
- Every G01 waits for `Ok`, so the robot stops between moves. Find out whether the Delta X firmware accepts the next line while still moving (a planner buffer). If it does, send descend+follow+lift and lift+drop ahead so they blend. Higher acceleration only helps after this and steps 6–7.

## What stays here
- `reach.py` and `Frame.from_belt_pick`: only for this folder's old `belt_pick.py` model. The root uses `RobotCal`.
- This folder's `belt_pick.py`: a reference for steps 4 and 5 (`run()`, `choose()`, `pick(start_x=…)`), not for copying.
