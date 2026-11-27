"""Which object should the robot pick next?

When the robot is free, every object on the tracker's /pick list gets a full pick
plan from where the robot is now (`planner.plan_pick`): move above it, come down
while following it, close, lift, all inside the reach, then drop. Objects that
can't make it are left out. The remaining ones are tried in every order, a few
objects deep (`LOOKAHEAD`), each pick starting from the previous one's drop. The
order that picks the most objects wins, and among equal counts the one that
finishes first. Only its first object is returned. The robot re-plans after
every drop, because the tracker's list changes all the time.

No object to pick (none coming, or none reachable in time) means: wait at the
wait pose. Otherwise the robot goes straight from the drop to the next object.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from planner import Frame, Motion, Plan, Sequence, plan_pick

LOOKAHEAD = 3      # objects deep to try orders for
CANDIDATES = 6     # at most this many reachable objects (earliest first) go into the order search


@dataclass
class Target:
    id: int
    x_mm: float        # belt x now
    y_mm: float
    pick: dict         # the tracker's entry, passed on to the robot


@dataclass
class Choice:
    target: Target
    plan: Plan
    order: list[int]   # ids of the best order found, first one = target
    picks: int         # how many of the lookahead the best order picks


def targets_from_pick(data: dict, now: float, skip=()) -> tuple[list[Target], float | None]:
    """Objects from a /pick payload with their belt x right now, and the belt speed."""
    speed = data.get("speed_mm_s")
    line = data.get("pick_line_mm")
    if not speed or speed <= 0 or line is None:
        return [], None
    out = []
    for p in data.get("picks", []):
        if p["id"] in skip:
            continue
        out.append(Target(p["id"], line - speed * (p["t_pick"] - now), p["y_mm"], p))
    return out, speed


def choose(targets: list[Target], speed: float, frame: Frame, motion: Motion, seq: Sequence,
           robot_xy, free_in_s: float = 0.0, lookahead: int = LOOKAHEAD) -> Choice | None:
    """The object to pick next, or None when nothing can be picked (go to the wait pose)."""
    first = []
    for t in targets:
        p = plan_pick(frame, motion, seq, t.x_mm, t.y_mm, speed, robot_xy, free_in_s)
        if p.ok:
            first.append((t, p))
    if not first:
        return None
    first.sort(key=lambda tp: tp[1].t_down)
    pool = [t for t, _ in first[:CANDIDATES]]
    best = None  # (picks, -finish, order, first plan)
    for order in itertools.permutations(pool, min(lookahead, len(pool))):
        xy, free, done, plans = robot_xy, free_in_s, [], []
        for t in order:
            p = plan_pick(frame, motion, seq, t.x_mm, t.y_mm, speed, xy, free)
            if not p.ok:
                continue  # skipped in this order; the next one starts from the same place
            done.append(t)
            plans.append(p)
            xy, free = p.xy_free, p.t_free
        if not done:
            continue
        key = (len(done), -free)
        if best is None or key > best[0]:
            best = (key, done, plans[0])
    (count, _), done, plan = best
    return Choice(done[0], plan, [t.id for t in done], count)
