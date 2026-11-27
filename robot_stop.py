"""The touchscreen's STOP button: Ctrl-C (SIGINT) to every running belt_pick.py / belt_follow.py.

Their Ctrl-C handling then stops the conveyor, opens the gripper and homes the robot. A move the
robot has already been sent still finishes first (the firmware has it); the script just sends nothing
after it but the shutdown.

    python3 robot_stop.py     the same from a terminal

Each run is signalled once (`stop` remembers pid + start time), because a second Ctrl-C during the
shutdown would cut the conveyor stop or the homing short. Only this user's processes are touched.
"""
import os
import signal
from pathlib import Path

SCRIPTS = ("belt_pick.py", "belt_follow.py")


def _start_time(stat_text):
    """Field 22 of /proc/<pid>/stat (clock ticks since boot): pid + this is unique for a process."""
    return int(stat_text.rsplit(")", 1)[1].split()[19])


def _ignores_sigint(status_text):
    for line in status_text.splitlines():
        if line.startswith("SigIgn:"):
            return bool(int(line.split()[1], 16) & (1 << (signal.SIGINT - 1)))
    return False


def find_runs(proc=Path("/proc"), uid=None):
    """Python processes of `uid` (default: ours) running one of SCRIPTS.

    Returns a list of dicts: pid, start (see _start_time), script (file name), ignores_sigint.
    Shells whose command line merely mentions the script (bash -c "... belt_pick.py") don't count:
    argv[0] has to be a python."""
    uid = os.getuid() if uid is None else uid
    runs = []
    for d in Path(proc).iterdir():
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != uid:
                continue
            argv = (d / "cmdline").read_bytes().split(b"\0")
            if not os.path.basename(argv[0].decode(errors="ignore")).startswith("python"):
                continue
            script = next((os.path.basename(a.decode(errors="ignore")) for a in argv[1:]
                           if os.path.basename(a.decode(errors="ignore")) in SCRIPTS), None)
            if script is None:
                continue
            runs.append({"pid": int(d.name), "start": _start_time((d / "stat").read_text()), "script": script,
                         "ignores_sigint": _ignores_sigint((d / "status").read_text())})
        except (OSError, IndexError, ValueError):
            continue   # the process ended while we looked
    return runs


_signalled = set()


def stop(proc=Path("/proc"), kill=os.kill):
    """Send SIGINT to every run not signalled before. Returns a short message for the screen."""
    runs = find_runs(proc)
    if not runs:
        return "Nothing running"
    msgs = []
    for r in runs:
        key = (r["pid"], r["start"])
        if key in _signalled:
            msgs.append(f"{r['script']} already stopping")
        elif r["ignores_sigint"]:
            msgs.append(f"{r['script']} ignores Ctrl-C (pid {r['pid']}), NOT stopped")
        else:
            try:
                kill(r["pid"], signal.SIGINT)
            except ProcessLookupError:
                continue
            _signalled.add(key)
            msgs.append(f"Stopping {r['script']}")
    return "; ".join(msgs) or "Nothing running"


if __name__ == "__main__":
    print(stop())
