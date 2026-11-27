"""
The pneumatic gripper's valve on a Jetson GPIO pin: 40-pin header pin 29 (GPIO01, PQ.05 =
/dev/gpiochip0 line 105), GND on pin 30 next to it. The pin drives an S8050's base through
4.7 kOhm; the S8050 pulls an IRF4905's gate down, which switches +12 V to the valve coil.
JetPack boots this pad with its output off: dt/pin29_valve.dtbo must be installed (README).

Stdlib only (the GPIO character device's v1 ioctls), so it works with the system python3 and the
.venv alike; libgpiod's Python module isn't installed here and Jetson.GPIO 'Could not determine
Jetson model' on this board. The user is in the 'gpio' group, so no sudo is needed.

Only one process can hold the line: a second Valve() raises OSError EBUSY until the first is closed.
close() switches the valve off before letting the line go. A killed process (SIGKILL) leaves the
pin as it was, so a closed gripper can stay closed.

Test without the robot:  python3 valve_gpio.py on | off | blink   (Ctrl-C ends; the valve goes off)
"""
import ctypes
import errno
import fcntl
import os
import sys
import time

CHIP = "/dev/gpiochip0"
LINE = 105             # PQ.05, header pin 29
CONSUMER = b"valve"

_REQUEST_OUTPUT = 1 << 1


class _HandleRequest(ctypes.Structure):    # struct gpiohandle_request (linux/gpio.h, uAPI v1)
    _fields_ = [("lineoffsets", ctypes.c_uint32 * 64), ("flags", ctypes.c_uint32),
                ("default_values", ctypes.c_uint8 * 64), ("consumer_label", ctypes.c_char * 32),
                ("lines", ctypes.c_uint32), ("fd", ctypes.c_int)]


class _HandleData(ctypes.Structure):       # struct gpiohandle_data
    _fields_ = [("values", ctypes.c_uint8 * 64)]


def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (0xB4 << 8) | nr


_GET_LINEHANDLE = _iowr(0x03, ctypes.sizeof(_HandleRequest))
_SET_VALUES = _iowr(0x09, ctypes.sizeof(_HandleData))


class Valve:
    """One output line, requested low (valve off). set(True) = pin high = valve on."""

    def __init__(self, chip=CHIP, line=LINE):
        req = _HandleRequest()
        req.lineoffsets[0] = line
        req.flags = _REQUEST_OUTPUT
        req.default_values[0] = 0
        req.consumer_label = CONSUMER
        req.lines = 1
        chip_fd = os.open(chip, os.O_RDWR)
        try:
            fcntl.ioctl(chip_fd, _GET_LINEHANDLE, req)
        except OSError as e:
            if e.errno == errno.EBUSY:
                raise OSError(e.errno, f"{chip} line {line} is held by another program "
                                       "(touchscreen menu, belt_pick.py, controller.py?)") from None
            raise
        finally:
            os.close(chip_fd)
        self.fd = req.fd
        self.on = False

    def set(self, on):
        data = _HandleData()
        data.values[0] = 1 if on else 0
        fcntl.ioctl(self.fd, _SET_VALUES, data)
        self.on = bool(on)

    def close(self):
        """Valve off, then release the line. Safe to call twice."""
        if self.fd is None:
            return
        try:
            self.set(False)
        finally:
            os.close(self.fd)
            self.fd = None


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("on", "off", "blink"):
        raise SystemExit("usage: python3 valve_gpio.py on | off | blink")
    v = Valve()
    try:
        if mode == "off":
            return
        print(f"valve {mode} on header pin 29 (Ctrl-C ends, valve off)", flush=True)
        while True:
            if mode == "on":
                v.set(True)
                time.sleep(1)
            else:
                v.set(not v.on)
                print("on" if v.on else "off", flush=True)
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        v.close()
        print("valve off")


if __name__ == "__main__":
    main()
