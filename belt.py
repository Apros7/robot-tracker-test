"""Run the conveyor on its own and make sure it stops (no robot, no gripper).

    python3 belt.py 65              run at 65 % until Ctrl-C, SIGTERM or SIGHUP, then stop
    python3 belt.py 65 --for 120    the same, but stop by itself after 120 s
    python3 belt.py 0               stop the belt (also works when another run died)
    python3 belt.py 65 --port /dev/ttyACM2

The belt counts as stopped only when the Uno answers "belt=0" (firmware/belt_valve); without
that answer the stop is resent (STOP_TRIES) and the script exits 1 with a warning. Opening the
port resets the Uno, which stops the belt as well, so `belt.py 0` stops it even if the port's
old owner is gone. Don't run it while belt_pick.py / controller.py hold the Uno: the reset
stops their belt.

When started in the background, signal the PID it prints ("pid N"), not the shell that
started it: a signal to that shell never reaches this process, and the belt keeps running.
"""
import argparse
import os
import signal
import sys
import time

import serial
import serial.tools.list_ports

BAUD = 115200
ARDUINO_VID = 0x2341          # the Uno; other ports are only probed when none has this
SERVO_ADAPTER = (0x1A86, 0x55D3)   # servo bus at 1 Mbaud: never probe it (as controller.py)
RESET_S = 2.0                 # the Uno restarts when its port opens
REPLY_S = 1.0                 # wait this long for a "belt=N" answer
STOP_TRIES = 3


def wait_belt(ser, seconds=None):
    """The N of the first "belt=N" line within `seconds` (default REPLY_S), or None. Other lines are skipped."""
    end = time.time() + (REPLY_S if seconds is None else seconds)
    buf = ""
    while time.time() < end:
        buf += ser.read(ser.in_waiting or 1).decode(errors="ignore")
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            line = line.strip()
            if line.startswith("belt="):
                digits = line[5:].split()[0] if line[5:].split() else ""
                if digits.isdigit():
                    return int(digits)
    return None


def set_belt(ser, pct, tries=1):
    """Send belt pct % and return True once the Uno answers belt=pct."""
    for _ in range(tries):
        ser.write(f"b{pct}\n".encode())
        ser.flush()
        if wait_belt(ser) == pct:
            return True
    return False


def find_uno(port=None):
    """Open the port whose "?" answer contains "belt=" and return it (Uno already reset)."""
    if port:
        candidates = [port]
    else:
        ports = [p for p in serial.tools.list_ports.comports()
                 if "bluetooth" not in p.description.lower() and (p.vid, p.pid) != SERVO_ADAPTER]
        arduinos = [p.device for p in ports if p.vid == ARDUINO_VID]
        candidates = arduinos or [p.device for p in ports if "ACM" in p.device]
    for dev in candidates:
        try:
            s = serial.Serial(dev, BAUD, timeout=0.5, write_timeout=1)
            time.sleep(RESET_S)
            s.reset_input_buffer()
            s.write(b"?\n")
            if wait_belt(s) is not None:
                print(f"conveyor on {dev}", flush=True)
                return s
            s.close()
        except (serial.SerialException, OSError) as e:
            print(f"{dev} skipped: {e}", flush=True)
    sys.exit("conveyor Uno not found (answer with belt= to ?)")


class Stop(Exception):
    pass


def _raise_stop(signum, frame):
    raise Stop(signal.Signals(signum).name)


def run(ser, pct, seconds=None, sleep=time.sleep):
    """Run the belt at pct % until a signal, `seconds` (None = no limit) or an error, then stop it.
    Returns True when the Uno confirmed belt=0."""
    try:
        if pct > 0:
            if not set_belt(ser, pct, tries=STOP_TRIES):
                print(f"WARNING: no belt={pct} answer", flush=True)
            print(f"conveyor {pct} %" + (f" for {seconds:g} s" if seconds else ""), flush=True)
            end = None if seconds is None else time.time() + seconds
            while end is None or time.time() < end:
                sleep(0.2)
    except (Stop, KeyboardInterrupt) as e:
        print(f"stopping ({e or 'Ctrl-C'})", flush=True)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):   # a second Ctrl-C must not cut the stop short
            signal.signal(sig, signal.SIG_IGN)
        stopped = set_belt(ser, 0, tries=STOP_TRIES)
        print("conveyor 0 %" if stopped else
              "WARNING: the Uno did not confirm belt=0, check the belt and run belt.py 0", flush=True)
    return stopped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pct", type=int, help="belt speed %% (0..100), 0 = stop")
    ap.add_argument("--for", dest="seconds", type=float, help="stop by itself after this many seconds")
    ap.add_argument("--port", help="the Uno's port (default: probe)")
    a = ap.parse_args()
    if not 0 <= a.pct <= 100:
        sys.exit("pct must be 0..100")
    print(f"pid {os.getpid()}", flush=True)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _raise_stop)
    ser = find_uno(a.port)
    ok = run(ser, a.pct, a.seconds)
    ser.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
