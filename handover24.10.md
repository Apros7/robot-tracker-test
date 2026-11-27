# Handover 2026-10-24: faster drop, safe gripper angle

What changed today in the root robot code (`belt_pick.py`, `controller.py`). Nothing in `prioritization/` was touched. The ideas there still have to be ported into the root code, as `prioritization/PORTING.md` describes. Re-read the root code first: some names PORTING.md relies on have changed (see the end of this file).

## How to start belt_pick.py

Before you start:
- `robot_cal.json` exists (from `python3 robot_calibration.py`).
- Delta X Software and `controller.py` are closed. Only one program can hold the robot's port.
- The robot area is clear.

1. Start the tracker in one terminal (it uses the repo's `.venv`):
   ```
   cd ~/robot-tracker-test && .venv/bin/python live.py --source 0 --host 0.0.0.0
   ```
   The page is at port 8770. `--host 0.0.0.0` lets other machines on the network open it; leave it out to serve this machine only. Wait until it prints `model ... ready`.
2. Start the robot in a second terminal, with the system `python3` (it has `pyserial`; the `.venv` doesn't):
   ```
   cd ~/robot-tracker-test && python3 belt_pick.py
   ```
3. Answer the prompts:
   - **Attachment:** pick the number of the gripper that is mounted (2 = stepper, 3 = servo). For the stepper gripper, also confirm it is fully open.
   - The robot then does **G28**, homes, and turns the gripper perpendicular to the belt (section 1).
   - It tests the gripper and measures how long it takes to close.
   - **"Have the gripper fingers been swapped?":** answer `y` only after a finger change. You then jog Z until the tips touch the belt and press Enter. Otherwise answer `n`.
   - **Start check:** it goes 5 mm above each belt edge it was calibrated on. If that looks off, press Ctrl-C and recalibrate.
   - **Conveyor speed %:** type it. It is set once and not changed again.
4. It picks until you press **Ctrl-C**. That stops the conveyor, opens the gripper and homes the robot.

## 1. G28 on every connect: read this first

**Why:** G28 is the only command that sets where the robot's gripper rotation (W) starts. Our "W 0" is robot W −40 (`W_ZERO` in `controller.py`), which is perpendicular to the belt with the cables untwisted. That only holds when W is counted from where G28 leaves it. The robot may have been power-cycled, moved by hand, or left at some angle by Delta X Software. In any of those cases it counts W from the wrong place, and every turn is off. That happened today: the gripper ended up 40° off. Turning too far can also break the cables (`W_RANGE` = ±90° from neutral).

**How:** `Controller.reference()` in `controller.py` runs every time a program connects: `belt_pick.connect()` (so `belt_pick.py` and `belt_follow.py`) and `controller.main()`.
1. G28, whatever state the robot is in. If the robot refuses it or doesn't answer (60 s timeout), the program exits, because the angle is unknown.
2. Home (`home()`, a G01, so W doesn't turn mid-run).
3. For a finger gripper (attachments 2 and 3), `G01 W-40`, which turns the gripper perpendicular to the belt.

**For you:** don't remove or skip this, and don't connect to the robot by some other route that skips it. If you add a new program that talks to the robot, call `c.reference()` right after creating the `Controller`. The robot moves as soon as it connects, so keep the area clear.

## 2. Faster drop-off (shorter cycle)

All in `belt_pick.py` (`Picker.pick`, `Picker.drop`, `Picker.wait_pose`, `release_fast`):

- **Path:** after the grip the robot goes straight up to the waiting height (`HOVER_MM` = 40 mm above the belt middle, Z −825 now), straight across to the drop spot's X Y at that same height, then straight to the waiting point. Each is one G01, with no travel lift. The Z saved with the drop spot in `robot_cal.json` is ignored now. `DROP_ABOVE_MM` is gone. `Picker.wait_point()` returns the waiting point and its height.
- **Speed:** all three moves run at `DROP_FEED` = 900 (F is mm/s).
- **Opening on the way:** the gripper starts opening in a thread as soon as the move to the drop spot starts. `drop()` returns as soon as the robot gets there, without waiting for the gripper. `wait_pose()` waits for the opening to finish before pre-closing for the next pick. The object is therefore let go during the travel. Check that things still land in the bin.
- **Fast servo opening:** `release_fast` opens the ST3215 servo gripper at `DROP_OPEN` = 0.9 × `SERVO_MAX_SPEED` (3073 counts/s, from the datasheet, unverified). It also sets acceleration `DROP_ACC` = 254 (the maximum; normally 50). Both go back to normal straight after (`SERVO_ACC` = 50 must match `~/gripper`'s `Gripper()`). Acceleration was the real limit: opening 25° took about 0.48 s at 50 and should take about 0.21 s at 254. Both figures are estimates, not measurements.

## 3. Gentler W turns

`Picker.goto_xyz`: a move that turns W more than 1° runs at `W_TURN_FEED` = 0.8 × its F, because the turns were harsh. This assumes the firmware turns W over the same time as the X Y Z move; unverified. If the turns don't feel gentler, the W speed is set in the firmware or Delta X Software. Side effect: the first move of each pick (to above the object) and the return to the waiting point are 20 % slower. If that makes the robot late, it picks further along the belt (the existing check in `Picker.pick`).

## Status and what matters for prioritisation

- Tests pass (`python -m unittest test_belt_tracker.py test_live.py test_calibration.py test_robot_calibration.py`). The new tests are in `test_robot_calibration.py`: `ReferenceTest`, `DropOpenTest`, `DropPathTest`, `OpenEarlyTest` and `TurnFeedTest`.
- The operator reports the faster drop works well on the rig. The exact cycle time was not measured, and neither were the servo speed, the opening time, or the effect of `W_TURN_FEED`. Pick logging (PORTING.md step 1) would give real numbers.
- Differences from what `prioritization/PORTING.md` assumes:
  - The drop height is the waiting height, not `cal.drop` Z + `DROP_ABOVE_MM`.
  - The release overlaps the travel to the drop spot.
  - `wait_pose()` waits for the opening to finish.
  - Moves that turn W are 20 % slower.

  `planner.Sequence` timings built from the old values will be too long for the drop and slightly too short for W-turning moves.
- More background: `AGENTS.md` ("How it works": Drop path, Drop gripper, W turn speed, Gripper rotation) and the README.
