"""Production numbers for the touchscreen's front page: picks, skips and objects detected, per sorting run
(one belt_pick.py started from the screen) and per day. Stdlib only (kiosk.py, system python3).

robot_panel.Panel feeds every line belt_pick.py prints (`line`), and calls `start_run` / `end_run`;
kiosk.py passes live.py's /stats `objects_total` (belt_tracker.promoted_total) to `objects`, which
counts only while a run is going, so "picked share" = picks / objects of the same time.
What belt_pick.py prints and what it counts as:
  "id N: y ... pick line in ..."      an attempt on object N
  "  to drop-off ..."                 picked (the robot threw it out; the gripper can't tell whether
                                      it held the piece, so a grip that missed counts too)
  "id N: <why>, skipped" / "  past the reach, skipped"   skipped, with SKIP_REASONS' short text
Day totals are kept in FILE (line_stats.json) so they survive kiosk restarts, and start again at
midnight. Runs started from a terminal are not seen.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path

FILE = Path(__file__).resolve().parent / "line_stats.json"
RATE_WINDOW_S = 300.0     # pick rate over the last 5 minutes
EVENTS = 30               # activity lines kept for the page
SAVE_EVERY_S = 10.0
ATTEMPT = re.compile(r"^id (\d+): y .* pick line in ")
SKIP = re.compile(r"^id (\d+): (.*), skipped$")
SKIP_REASONS = (          # (text in belt_pick's line, what the screen says)
    ("past the reach", "Out of reach"),
    ("outside the reach", "Out of reach"),
    ("in time", "Too late"),
    ("grip point", "No grip point"),
    ("confidence", "Low confidence"),
    ("wall", "Too close to the edge"),
)


def reason(text: str) -> str:
    for key, short in SKIP_REASONS:
        if key in text:
            return short
    return "Skipped"


def blank_day(day: str) -> dict:
    return {"date": day, "picks": 0, "skipped": 0, "objects": 0, "runs": 0, "sorting_s": 0.0}


class LineStats:
    def __init__(self, path: Path = FILE, clock=time.time):
        self.path, self.clock = Path(path), clock
        try:
            self.day = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.day = blank_day(self._today())
        self.run = None
        self.current = None        # id of the object being picked
        self.last_objects = None   # live.py's objects_total last seen
        self.events = deque(maxlen=EVENTS)
        self.saved_at = 0.0
        self._roll()

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(self.clock()))

    def _roll(self) -> None:
        if self.day.get("date") != self._today():
            self.day = blank_day(self._today())
            self.save(force=True)

    def _event(self, kind: str, text: str) -> None:
        self.events.appendleft({"t": self.clock(), "kind": kind, "text": text})

    def start_run(self) -> None:
        self._roll()
        self.run = {"started": self.clock(), "ended": None, "picks": 0, "skipped": 0, "objects": 0,
                    "pick_times": deque(maxlen=2000), "exit": None}
        self.current = None   # last_objects stays: the idle polls set the baseline
        self.day["runs"] += 1
        self._event("start", "Sorting started")
        self.save(force=True)

    def end_run(self, code=None) -> None:
        if self.run is None or self.run["ended"] is not None:
            return
        self.run["ended"], self.run["exit"] = self.clock(), code
        self.day["sorting_s"] += self.run["ended"] - self.run["started"]
        self._event("stop", "Sorting stopped")
        self.save(force=True)

    def running(self) -> bool:
        return self.run is not None and self.run["ended"] is None

    def line(self, text: str) -> None:
        """One line of belt_pick.py's output."""
        if not self.running():
            return
        self._roll()
        text = text.rstrip()
        m = ATTEMPT.match(text)
        if m:
            self.current = m.group(1)
            return
        if text.startswith("  to drop-off"):
            self.run["picks"] += 1
            self.day["picks"] += 1
            self.run["pick_times"].append(self.clock())
            self._event("pick", f"Picked object {self.current}" if self.current else "Picked")
            self.current = None
        else:
            m = SKIP.match(text)
            if m:
                oid, why = m.group(1), m.group(2)
            elif text.strip() == "past the reach, skipped":
                oid, why = self.current, "past the reach"
            else:
                return
            self.run["skipped"] += 1
            self.day["skipped"] += 1
            self._event("skip", f"Object {oid}: {reason(why)}")
            if oid == self.current:
                self.current = None
        self.save()

    def objects(self, total) -> None:
        """live.py's objects_total; counts the increase while a run goes (a live.py restart starts at 0)."""
        if total is None:
            return
        if not self.running():
            self.last_objects = total
            return
        if self.last_objects is None or total < self.last_objects:
            self.last_objects = 0 if self.last_objects is not None else total
        new = total - self.last_objects
        self.last_objects = total
        if new > 0:
            self._roll()
            self.run["objects"] += new
            self.day["objects"] += new
            self.save()

    def snapshot(self) -> dict:
        """What the front page shows. rate_per_min is over the last RATE_WINDOW_S (or the run so far)."""
        self._roll()
        now = self.clock()
        run = None
        if self.run is not None:
            end = self.run["ended"] or now
            elapsed = end - self.run["started"]
            window = min(RATE_WINDOW_S, max(elapsed, 1.0))
            recent = sum(1 for t in self.run["pick_times"] if t > end - window)
            run = {"active": self.running(), "started": self.run["started"], "elapsed_s": round(elapsed),
                   "picks": self.run["picks"], "skipped": self.run["skipped"], "objects": self.run["objects"],
                   "rate_per_min": round(recent * 60.0 / window, 1) if elapsed >= 30 else None,
                   "share": round(100.0 * self.run["picks"] / self.run["objects"]) if self.run["objects"] else None}
        day = dict(self.day)
        if self.running():
            day["sorting_s"] += now - self.run["started"]
        day["share"] = round(100.0 * day["picks"] / day["objects"]) if day["objects"] else None
        return {"run": run, "today": day, "events": list(self.events)[:12]}

    def save(self, force: bool = False) -> None:
        if not force and self.clock() - self.saved_at < SAVE_EVERY_S:
            return
        self.saved_at = self.clock()
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.day))
            tmp.replace(self.path)
        except OSError as e:
            print("line stats not saved:", e, flush=True)
