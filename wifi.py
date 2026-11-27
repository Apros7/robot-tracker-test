"""Wi-Fi for the touchscreen's admin mode (operator 2026-11-26: connect to the site's network on site).
Stdlib only (kiosk.py, system python3); everything goes through NetworkManager's `nmcli`.

From the desktop session's user services, where kiosk.py runs, polkit allows wifi.scan, network-control and
settings.modify.system without a password; from an SSH shell they ask for one ("auth"), so this only works
from the screen. A network joined here is saved by NetworkManager and rejoined by itself later.
Joining another network drops the current one, and with it remote access over the old network.
"""
from __future__ import annotations

import subprocess

TIMEOUT_S = 45   # nmcli's own --wait for a connection


def _nmcli(args, timeout=30):
    r = subprocess.run(["nmcli", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, (r.stderr or r.stdout).strip()


def split_terse(line: str) -> list[str]:
    """One `nmcli -t` line into fields: ':' separates them, '\\:' and '\\\\' are a literal ':' and '\\'."""
    fields, cur, i = [], "", 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            cur += line[i + 1]
            i += 2
            continue
        if c == ":":
            fields.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    fields.append(cur)
    return fields


def device() -> str | None:
    """The first Wi-Fi interface (wlP1p1s0 on this Jetson), or None."""
    _, out, _ = _nmcli(["-t", "-f", "DEVICE,TYPE", "device"])
    for line in out.splitlines():
        f = split_terse(line)
        if len(f) >= 2 and f[1] == "wifi":
            return f[0]
    return None


def saved() -> set[str]:
    """Names of saved Wi-Fi connections (NetworkManager names them after the SSID when joined here)."""
    _, out, _ = _nmcli(["-t", "-f", "NAME,TYPE", "connection", "show"])
    return {f[0] for f in map(split_terse, out.splitlines()) if len(f) >= 2 and f[1] == "802-11-wireless"}


def parse_list(out: str, known: set[str]) -> list[dict]:
    """`nmcli -t -f IN-USE,SSID,SIGNAL,SECURITY dev wifi list` -> one entry per SSID (strongest access
    point), hidden networks left out, the one in use first, then by signal."""
    best = {}
    for line in out.splitlines():
        f = split_terse(line)
        if len(f) < 4 or not f[1]:
            continue
        in_use, ssid, signal, security = f[0] == "*", f[1], int(f[2] or 0), f[3].strip()
        enterprise = "802.1X" in security
        net = {"ssid": ssid, "signal": signal, "secure": bool(security and security != "--"), "security": security,
               "enterprise": enterprise, "in_use": in_use, "known": ssid in known}
        old = best.get(ssid)
        if old is None or in_use or (signal > old["signal"] and not old["in_use"]):
            best[ssid] = net
    return sorted(best.values(), key=lambda n: (not n["in_use"], -n["signal"]))


def scan(rescan: bool = True) -> list[dict]:
    _, out, _ = _nmcli(["-t", "-f", "IN-USE,SSID,SIGNAL,SECURITY", "device", "wifi", "list",
                        "--rescan", "yes" if rescan else "no"], timeout=40)
    return parse_list(out, saved())


def status() -> dict:
    """{"device", "ssid" (None when not on Wi-Fi), "ip" (Wi-Fi IPv4 or None)}."""
    dev = device()
    if dev is None:
        return {"device": None, "ssid": None, "ip": None}
    _, out, _ = _nmcli(["-t", "-f", "GENERAL.STATE,GENERAL.CONNECTION,IP4.ADDRESS", "device", "show", dev])
    info = {}
    for line in out.splitlines():
        key, _, value = line.partition(":")
        info.setdefault(key.split("[")[0], value.replace("\\:", ":"))
    connected = info.get("GENERAL.STATE", "").startswith("100")
    ip = info.get("IP4.ADDRESS", "").split("/")[0] or None
    return {"device": dev, "ssid": info.get("GENERAL.CONNECTION") if connected else None, "ip": ip if connected else None}


def connect(ssid: str, password: str | None = None) -> tuple[bool, str]:
    """Join `ssid` (password for a new secured network; none for an open or saved one). Returns
    (ok, text for the screen). A new profile that fails to connect is deleted again, so a wrong
    password isn't kept and retried; a profile that existed before is never deleted."""
    dev = device()
    if dev is None:
        return False, "No Wi-Fi adapter found"
    existed = ssid in saved()
    if existed and not password:
        args = ["--wait", str(TIMEOUT_S), "connection", "up", "id", ssid]
    else:
        args = ["--wait", str(TIMEOUT_S), "device", "wifi", "connect", ssid, "ifname", dev]
        if password:
            args += ["password", password]
    try:
        code, _, err = _nmcli(args, timeout=TIMEOUT_S + 15)
    except subprocess.TimeoutExpired:
        code, err = 1, "timed out"
    if code == 0:
        st = status()
        return True, f"Connected to {ssid}" + (f" · {st['ip']}" if st["ip"] else "")
    if not existed and ssid in saved():
        _nmcli(["connection", "delete", "id", ssid])
    if "Secrets were required" in err or "802-11-wireless-security.psk" in err or "password" in err.lower():
        return False, f"Could not join {ssid}: wrong password?"
    return False, f"Could not join {ssid}: {err.splitlines()[-1] if err else 'failed'}"
