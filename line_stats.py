"""Production numbers for the touchscreen's front page: picks, skips and objects detected, per sorting run
(one belt_pick.py started from the screen), per day, and summed for this week (from Monday) and this month. Stdlib only (kiosk.py, system python3).

robot_panel.Panel feeds every line belt_pick.py prints (`line`), and calls `start_run` / `end_run`;
kiosk.py passes live.py's /stats `objects_total` (belt_tracker.promoted_total) to `objects`, which
counts only while a run is going, so "share" (the page's Efficiency) = picks / objects of the same time.
What belt_pick.py prints and what it counts as:
  "id N: y ... pick line in ..."      an attempt on object N
  "  to drop-off ..."                 picked (the robot threw it out; the gripper can't tell whether
                                      it held the piece, so a grip that missed counts too)
  "id N: <why>, skipped" / "  past the reach, skipped"   skipped
Day totals are kept per date in FILE (line_stats.json, {"days": {"YYYY-MM-DD": {...}}}; the older one-day
format {"date": ..., ...} is read too) so they survive kiosk restarts; a new date starts a new day. Days are
never pruned (~100 bytes each). Runs started from a terminal are not seen.
"""
from __future__ import annotations

import datetime
import json
import re
import time
from collections import deque
from pathlib import Path

FILE = Path(__file__).resolve().parent / "line_stats.json"
RATE_WINDOW_S = 300.0     # pick rate over the last 5 minutes
SAVE_EVERY_S = 10.0
ATTEMPT = re.compile(r"^id (\d+): y .* pick line in ")
SKIP = re.compile(r"^id (\d+): (.*), skipped$")


def blank_day(day: str) -> dict:
    return {"date": day, "picks": 0, "skipped": 0, "objects": 0, "runs": 0, "sorting_s": 0.0}


class LineStats:
    def __init__(self, path: Path = FILE, clock=time.time):
        self.path, self.clock = Path(path), clock
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            data = {}
        self.days = data.get("days") or ({data["date"]: data} if "date" in data else {})
        self.run = None
        self.current = None        # id of the object being picked
        self.last_objects = None   # live.py's objects_total last seen
        self.saved_at = 0.0
        self._roll()

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(self.clock()))

    @property
    def day(self) -> dict:
        return self.days[self._today()]

    def _roll(self) -> None:
        if self._today() not in self.days:
            self.days[self._today()] = blank_day(self._today())
            self.save(force=True)

    def _totals(self, since: str) -> dict:
        """Picks, skips and objects summed over the days from `since` (YYYY-MM-DD) to today."""
        t = {"picks": 0, "skipped": 0, "objects": 0}
        for date, d in self.days.items():
            if since <= date <= self._today():
                for k in t:
                    t[k] += d.get(k, 0)
        t["share"] = round(100.0 * t["picks"] / t["objects"]) if t["objects"] else None
        return t

    def start_run(self) -> None:
        self._roll()
        self.run = {"started": self.clock(), "ended": None, "picks": 0, "skipped": 0, "objects": 0,
                    "pick_times": deque(maxlen=2000), "exit": None}
        self.current = None   # last_objects stays: the idle polls set the baseline
        self.day["runs"] += 1
        self.save(force=True)

    def end_run(self, code=None) -> None:
        if self.run is None or self.run["ended"] is not None:
            return
        self.run["ended"], self.run["exit"] = self.clock(), code
        self.day["sorting_s"] += self.run["ended"] - self.run["started"]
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
            self.current = None
        else:
            m = SKIP.match(text)
            if m:
                oid = m.group(1)
            elif text.strip() == "past the reach, skipped":
                oid = self.current
            else:
                return
            self.run["skipped"] += 1
            self.day["skipped"] += 1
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
        """What the front page shows. rate_per_min is over the last RATE_WINDOW_S (or the run so far);
        periods = picks / skipped / objects / share (%) for today, this week (Monday on) and this month."""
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
        today = datetime.date.fromisoformat(self._today())
        monday = today - datetime.timedelta(days=today.weekday())
        periods = {"today": self._totals(today.isoformat()), "week": self._totals(monday.isoformat()),
                   "month": self._totals(today.replace(day=1).isoformat())}
        return {"run": run, "today": day, "periods": periods}

    def save(self, force: bool = False) -> None:
        if not force and self.clock() - self.saved_at < SAVE_EVERY_S:
            return
        self.saved_at = self.clock()
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"days": self.days}))
            tmp.replace(self.path)
        except OSError as e:
            print("line stats not saved:", e, flush=True)
