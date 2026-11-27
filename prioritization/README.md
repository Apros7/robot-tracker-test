# Prioritization

Work on improving pickups. **Only files in this folder may be edited.** The rest of this repo and `~/robot-controller` are read-only. Import from them; do not change them. Document changes here (see `../AGENTS.md` for what to write).

## Files

Copied from `~/robot-controller` on 2026-10-24 so they can be changed here (the originals stay untouched; the `.bak` files there were not copied):
- `belt_pick.py`: the robot's pick loop (Delta X S + finger gripper). **Based on the old `robot-controller` version; the root's `belt_pick.py` has since been rewritten around `RobotCal`. Don't copy this file over the root one; port the ideas (see `PORTING.md`).** Run `python3 belt_pick.py` from this folder with the tracker running. Changed from the original: it picks the object chosen by `prioritize.choose`, and it goes back to the wait pose only when nothing can be picked (see "Choosing the next object").
- `controller.py`: serial driver for the Delta X S and the gripper, imported by `belt_pick.py` and `belt_follow.py`. Only change from the original: `GRIPPER_DIR` goes up two levels so it still finds `~/gripper` (`gripper_v2_control.py`, `gripper_v2_cal.json`).
- `belt_follow.py`: follows predicted objects without picking, and `--calibrate` corrects the tracker's pick distance.
- `reach.py`: see below. Reads the constants from the copies in this folder.
- `planner.py`: belt → robot `Frame`, robot `Motion` (reach + move timing) and pick `Sequence` timing, `plan_pick()` (can this object be picked in time?) and `fit_motion()`. See below. Never talks to the robot.
- `prioritize.py`: `choose()`, which object to pick next. See "Choosing the next object".
- `measure_motion.py`: run on the robot. Measures the gripper close and release times, the reach at the pick height and the move timings, and writes `robot_motion.json`. Takes the belt position and pick height from the root's `robot_cal.json`. See "Measuring the robot".
- `robot_motion.json`: written by `measure_motion.py`, not there until it has been run. Read by `planner.py`, `prioritize.py` and `belt_pick.py`. Named so it can't be confused with the root's `robot_cal.json` (`robot_calibration.py`, belt → robot mapping).
- `PORTING.md`: the plan for bringing these ideas into the main folder one step at a time.
- `test_planner.py`: tests for the frame, reach, trapezoid timing, `fit_motion`, `plan_pick` (against a 1 ms brute-force scan) and `choose`. Run `python3 -m unittest test_planner.py` from this folder.

`planner.py` and `prioritize.py` need numpy. The system `python3` has numpy 1.21 and pyserial, so everything here runs with it. The repo's `.venv` has numpy but not pyserial, so it can run the planner and tests but not the robot scripts.

Because `belt_pick.py` does `import controller`, run it from this folder (or with this folder on `sys.path`) so it uses the copy here, not `~/robot-controller`.

## How picking works today (before this folder)

Two processes communicate over HTTP:

**Tracker:** `../live.py` + `../belt_tracker.py`, on port 8770.
- YOLOE detects cutlery each frame. Detection centres are mapped to belt mm. Masks give `angle_deg` and size via `object_pose()`.
- **Only one object is tracked at a time** (`_match()`). The track starts on the detection that moved fastest since the last frame and is at or above `MOVE_MM_S` (60 mm/s).
- Another object can take the track over only when the tracked belt speed is below `STILL_MM_S` (40 mm/s). On a running belt everything moves together, so the first mover keeps the track.
- The track ends only when it has been unseen for more than `FORGET_AFTER_S` (3 s) **and** has coasted `PAST_PICK_MM` (50 mm) past the pick line, capped at `MAX_COAST_S` (30 s).
- Belt speed is a fit over the one track's samples (`track_slope`). Position is the mean of the samples projected to now (`_reference`), and `y_mm` is the median.
- `/pick` returns `picks` with at most one entry, the tracked object: `id`, `t_pick` (unix s when its centre crosses `PICK_LINE_MM`), `in_s`, `y_mm`, `angle_deg` (mean of the last 15 mask angles, or None if elongation < 1.5), plus `speed_mm_s`.
- Other detections appear only as `previews` on `/stats`, with x, y, `in_s` and angle. The robot never sees them.
- Geometry on the current rig: the camera sees roughly x = −150…300 mm, and the pick line is at x ≈ 671 mm (zero point 148 mm + 524 mm).

**Robot:** `belt_pick.py` (copy in this folder; Delta X S + finger gripper).
- Setup: home, time the gripper close, jog the pick height (Z) and the y = 0 belt edge, and set the conveyor % once.
- Loop: `next_pick(done)` polls `/pick` and takes the **first** pick (sorted by `t_pick`) whose id isn't in `done` and that hasn't reached the line yet. There's no choice between objects beyond that. Ids go into `done` before the attempt, so a missed object is never retried.
- `pick()`:
  - Hover `HOVER_MM` (40) above the belt at robot Y from `y_mm`, rotated to W from `angle_deg`. The hover position is `PICK_INSIDE_MM` (50 mm) inside the upstream edge of the reach (`XY_MAX` 300 mm), or further along the belt if the robot is late (`CATCH_S` 0.4 s).
  - Re-read `t_pick` and speed from `/pick` while waiting.
  - At the object's arrival, descend in `DESCEND_S` (0.25 s) while moving with the belt. Close while following for the close time + `CLOSE_EXTRA_S`, then lift.
  - Skip the object if following it would leave the reach.
  - Pick X: the tracker's pick line is robot X = 0. `X_DIR` = −1, because the belt carries objects toward −X.
- After a grip, `drop()` goes to X0 Y150 and releases, then returns to the wait pose. The robot is busy for the whole pick and drop, and it blocks.

## Consequences

- **Objects close behind each other are lost.** The second object can only be tracked after the first track expires, which takes at least 3 s after the first leaves view. The view is only about 450 mm long, so a second object closer than roughly speed × 3 s + 450 mm leaves view untracked. That's about 1.4 m at 300 mm/s. The robot never hears about it.
- **No prioritization:** first come, first served. No check of whether the robot can make the next pick after the current pick and drop, no value or class ranking, and no retries.
- **Shared speed only:** speed comes from the one track. Without a moving track, the entered speed is used.

## Robot reach on the belt (`reach.py`)

`reach.py` maps the robot's reach into belt mm. It reads the constants from `belt_pick.py` and `controller.py` in this folder as text and never touches the robot. Use `Reach(pick_line, edge_y, y_sign).window(y_mm)` for the belt x range the robot can reach at a given y, and `.pick_window(y_mm, speed, close_s)` for where `belt_pick.py` can *start* a pick.

What is known:
- The reach is a circle: the robot's official XY radius is 300 mm (`XY_MAX`, confirmed by the user), and `belt_pick.py` stays `REACH_MARGIN_MM` (10) inside it, so 290 mm around the robot centre. The real reach at the pick height may be smaller (a Delta reaches less far sideways near the bottom of its working height); `measure_motion.py` measures it.
- **The robot centre is over the belt centre line**, with 11 cm to each belt edge (user, 2026-10-24). So the belt spans robot Y −110.5…+110.5, and `MIDDLE_Y` in this folder's `belt_pick.py` is 0. The original in `~/robot-controller` still says −90.
- Robot X runs along the belt (`X_DIR` = −1), and robot X = 0 is the tracker's pick line (belt x ≈ 671 mm). That puts the circle at about belt x 381…961.
- The camera sees up to belt x ≈ 300, so no camera covers the reach. Picks rely entirely on the prediction.
- `belt_pick.py` follows each object for `DESCEND_S` + close time + `CLOSE_EXTRA_S`, which is about 1.05 s or 315 mm at 300 mm/s. A pick must *start* `PICK_INSIDE_MM` (50) inside the upstream edge and finish inside the downstream edge.

Reach along the belt is 580 mm (1.93 s at 300 mm/s) on the centre line and about 537 mm (1.79 s) at the edges. With today's sequence (follow 315 mm at 300 mm/s), the window to *start* a pick is 215 mm on the centre line and about 172 mm at the edges. The belt is symmetric under the robot, so these numbers don't depend on which edge is y = 0.

Not known yet (measure before trusting the numbers above):
1. **Which belt edge is y = 0 in robot Y** (−110.5 or +110.5, `--y-sign`). This folder's `belt_pick.py` still jogs it at every start. The root's `robot_cal.json` (tape calibration) settles it, and `planner.default_frame` uses that file when it exists.
2. **True reach at the pick height.** A Delta's horizontal reach shrinks near the bottom of its working height, and the pick height (also jogged and not saved) is near the bottom. To measure it, jog outward at the pick height in several directions (±X, ±Y, diagonals) until the firmware refuses or an arm nears its limit, and record the radius per direction. Needs the robot.
3. **Robot X parallel to the belt.** At the pick height, run the fingertips along one belt edge from the upstream to the downstream end of the reach. The distance to the edge should stay constant. Being 1° off gives about 5 mm of y error at the ends of the reach. Needs the robot, with the belt stopped.
4. **Close time:** measured by `belt_pick.py` at start and printed. Pass it as `--close-s`.

## Belt → robot mapping and "can we pick it in time" (`planner.py`)

The reach is computed in robot coordinates. The belt is centred under the robot now, but a `Frame` still handles any offset or twist. The belt is placed in them with a `Frame`: `robot_xy = A @ belt_xy + b`, a rotation (or mirror) plus an offset, with no scaling because both frames are in mm. The reach circle (radius 290 mm) is centred on robot (0, 0), so an off-centre belt would simply get an off-centre slice of it.

- `Frame.from_belt_pick(pick_line, edge_y, y_sign)` is the model `belt_pick.py` uses today. It assumes robot X is exactly parallel to the belt, and needs the jogged belt edge Y.
- `Frame.fit(belt_pts, robot_pts)` fits the frame from pairs of matching points, including any rotation between robot and belt. Check `residuals()` and save it with `.save()` to `robot_frame.json`, which `planner.py` then uses in place of the assumption. Tested on simulated points: a 2° twist and 5 mm offset with 1 mm noise come back to within about 1 mm.
- **How to get the point pairs (not done yet; needs the robot jogged, belt stopped).** The camera (x ≤ 300) and the reach (x ≥ 381) don't overlap, so lay a tape measure flat along the stopped belt, from the camera view into the reach.
  1. The camera gives belt (x, y) of two tape marks it can see. That fixes the tape's line and where every tape reading lies on the belt.
  2. Jog the fingertip onto 3–4 tape marks inside the reach and note robot X, Y. Their belt positions come from the tape readings.
  3. Repeat with the tape near the other belt edge, so the fit sees both directions.
  4. Expect about 2 mm of error at the far end of the reach. This replaces both the jogged belt edge and the X-only pick-line calibration in `belt_follow.py --calibrate`.

`plan_pick(frame, motion, seq, x_mm, y_mm, speed, robot_xy, free_in_s)` decides whether an object currently at belt (x, y) moving at `speed` can be picked, given where the robot is and when it's free. It finds the earliest moment when all of these hold:
- The robot can reach the spot above the object by then.
- The spot is inside the reach.
- The whole follow (descend + close + extra) ends inside the reach.

It returns the pick time, robot XY, **slack** (how much later the robot could set off and still make it), when the robot is lifted, and when and where it's free for the next object (after the drop and release; the wait pose is the caller's decision).

How the search works: the object moves in a straight line in robot XY, so the times it's inside the reach form one interval, computed exactly for the software circle. "The robot can be there by t" only gets easier as t grows, because the robot is faster than the belt. So the feasible picks form one interval. It scans that interval in 20 ms steps and bisects both ends to 1 ms. That takes about 1 ms per plan, which is what makes trying pick orders affordable. Robot moves are timed as straight lines with a trapezoid speed profile, plus a fixed cost per command, because `robot_cmd` waits for `Ok` after every move.

`python planner.py` prints the time per step of one cycle. `--x --y --speed --robot-x --robot-y --free-in` checks one object.

Model inputs are guesses until `robot_motion.json` exists: robot acceleration (5000 mm/s², firmware default unknown), 20 ms per command, gripper close time (0.5 s) and release time (0.3 s), and a reach circle of 290 mm. `motion_from(cal)` / `sequence_from(cal)` load the measured values. `belt_pick.py` also uses the close time it measures at every start.

## Making picks fast

One cycle of today's `belt_pick.py` once the robot is above the object (accel guessed at 5000 mm/s², belt 300 mm/s) takes **2.43 s, at most 25 picks/min**: descend 0.25, close 0.50, extra follow 0.30, lift 0.20, to drop 0.37, release 0.30, back to wait pose 0.51. **1.35 s of that is fixed waiting**, which faster robot moves don't touch. Changing acceleration from 2000 to 20000 mm/s² only changes the cycle from 3.2 to 2.2 s.

The proposal, in order of gain (the "fast" sequence in `planner.py`: 0.79 s, about 76 picks/min, with a drop chute at robot (0, 140), 30 mm past the belt edge at Y 110.5):
1. **Drop close to the belt.** With the robot centred, the current drop (X0 Y150) is already 40 mm past the +Y belt edge. Objects near the −Y edge still travel about 260 mm to it, so a chute on each side (drop on the nearer one) saves time. Also release while still moving, and lift only as high as needed to clear the belt and chute (drop height is `DROP_ABOVE_MM`, 40 mm).
2. **No wait pose.** After the drop, go straight to the next object's intercept point, chosen by `plan_pick`. The original returns to the upstream edge first (0.57 s). **Done** in this folder's `belt_pick.py`: it waits only when nothing can be picked.
3. **Faster close.**
   - Pre-close to the object's measured width plus a few mm. The tracker already has `size_mm` from the mask; `/pick` doesn't send it yet.
   - Close at maximum servo speed.
   - Detect "gripped" from servo position or load instead of a fixed `CLOSE_EXTRA_S` (0.3 s).
   - A suction cup might be faster still for flat cutlery.
4. **Lower hover height** (40 → about 10 mm), so the descend is about 0.08 s instead of 0.25.
5. **Stop the stop-and-go.** Every G01 waits for `Ok`, so the robot comes to rest between moves. Check whether the Delta X firmware accepts the next line while moving, so moves can be sent ahead. If it does, descend-follow-lift and lift-to-drop can each be one smooth motion.
6. **Higher acceleration.** Measure it first; it only helps once 1–5 are done.
7. **Pick as early as possible in the window** (largest slack), so the next object still has room. Then order objects by deadline using `plan_pick`. This needs the tracker to follow more than one object, see "Consequences" above.

## Choosing the next object (`prioritize.py`)

When the robot is free (at the start, and after every drop), `belt_pick.py` calls `Picker.choose()`:
1. `targets_from_pick(/pick payload, now, done)` turns each object into its belt x right now: `pick_line_mm − speed × (t_pick − now)`. Ids already tried are skipped, as in the original.
2. `choose()` runs `plan_pick` for every object from the robot's current XY (`c.pos`), using the frame from the jogged belt edge (`Frame.from_belt_pick`). Objects that can't be picked in time, or are outside the reach, are dropped.
3. The earliest `CANDIDATES` (6) feasible objects are tried in every order, `LOOKAHEAD` (3) deep. Each pick starts from the previous pick's drop, at the time it's released. The order that picks the most objects wins, and among equal counts the one that finishes earliest. Only the first object is acted on; after the drop everything is re-planned, because the tracker's list keeps changing. 10 objects take about 85 ms on this Jetson.
4. `None` means nothing can be picked: the robot goes to the wait pose (once) and polls. Otherwise it goes straight from the drop to where the plan comes down (`start_x` in `pick()`). The original late-handling loop and the reach check still run there, and the reach check now also uses the measured reach (`self.motion.inside`).

Limits:
- **The tracker still sends at most one object**, so the choice is mostly "pick it or not" until the tracker follows several (see "Consequences").
- `/pick` only lists objects upstream of the pick line (x < `PICK_LINE_MM`), although the reach goes about 290 mm past it. Objects already past the line are never offered, even when reachable.
- The planner's lift is `hover_z − pick_z` (`HOVER_MM`, 40 mm), and the drop is at `DROP_X`/`DROP_Y` (X0 Y150), as in `belt_pick.py`. A faster sequence (see "Making picks fast") just changes those `Sequence` values.
- Not run on the robot yet.

## Measuring the robot (`measure_motion.py`)

Run on the rig from this folder: `python3 measure_motion.py` (or `--reach` / `--timing` alone; `--step 15` for finer reach directions). It never starts the conveyor; the belt must be stopped and clear.

1. **Belt:** the pick height (Z plane) and belt centre line come from the root's `robot_cal.json`. Without that file, you jog the pick height once at the robot centre and the belt is taken as centred.
2. **Gripper** (with `--timing` or no flag): three closes from `PRECLOSE` and three releases. Saves `close_s` and `release_s`.
3. **Reach:** for each direction (default every 30°), the robot goes to 100 mm out at 10 mm above the pick height there. You jog it outward slowly (60 mm/s; + / − 10 mm, ] / [ 2 mm) until an arm nears its limit or something is in the way. Enter records the radius, and s skips the direction (for example into the frame). A refused move offers the last accepted radius. `controller.XY_MAX` isn't applied while jogging, so the real limit can be found, capped at 420 mm. Saves `reach_polar` [(deg, mm)]. The planner interpolates between directions and never goes past the 290 mm software limit, because `belt_pick.py` clamps to it.
4. **Timing:** over the belt centre line at hover height, it times straight moves of 10–300 mm along and across the belt (3× each way) and vertical moves of 10–40 mm, from send to `Ok`. `fit_motion` turns those into `accel` and `per_cmd_s` and saves `worst_miss_s`. If that's large, the trapezoid model doesn't fit this robot.

Re-run it when the robot, the gripper or the belt position changes.
