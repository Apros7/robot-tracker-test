"""Fullscreen WebKit window for the touchscreen (no working browser on the Jetson).

Default page is screen.html next to this file; pass a URL to show another. Esc or F11 toggles fullscreen.
The page's STOP button posts a "stop" script message; this window answers it with robot_stop.stop()
(Ctrl-C to belt_pick.py / belt_follow.py) and shows the result with the page's stopResult(text).
The menu's robot controls post "panel" messages (JSON commands for robot_panel.Panel); its state comes
back through the page's panelUpdate(state).
The admin menu's Upload button posts "upload": this window runs roboflow_upload.py with the .venv python
(one at a time) and passes its progress to the page's uploadUpdate(state).
Admin "models" messages: {cmd: "list"} answers modelsUpdate({models, selected, msg}) from detector_models;
{cmd: "use", name} writes selected_model.txt and ends live.py (SIGKILL, see AGENTS.md), which
live_watch.sh starts again with that model (refused while belt_pick.py runs). Turn off is a panel
command ({cmd: "poweroff"}, robot_panel.Panel._poweroff).
Admin "wifi" messages: {cmd: "status"|"scan"|"connect", ssid, password} run wifi.py (nmcli) in a thread,
one at a time, and answer wifiUpdate({status, networks, busy, msg, ok}).
The front page's numbers: stats_poll passes live.py's objects_total to line_stats.LineStats (which the
panel also feeds with belt_pick's output) and sends statsUpdate(snapshot) every STATS_POLL_S.
Run with system python3 (needs python3-gi and WebKit2 4.0) on DISPLAY=:0.
"""
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import urllib.request

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.0")
from gi.repository import Gtk, Gdk, GLib, WebKit2  # Gtk first, or gi loads Gdk 4.0

import detector_models
import line_stats
import robot_panel
import robot_stop
import wifi

ROOT = pathlib.Path(__file__).resolve().parent
url = sys.argv[1] if len(sys.argv) > 1 else (pathlib.Path(__file__).resolve().parent / "screen.html").as_uri()
win = Gtk.Window(title="belt screen")
content = WebKit2.UserContentManager()
content.register_script_message_handler("stop")
content.register_script_message_handler("panel")
content.register_script_message_handler("upload")
content.register_script_message_handler("models")
content.register_script_message_handler("wifi")
view = WebKit2.WebView.new_with_user_content_manager(content)
# screen.html is a file:// page that loads the stream from http://127.0.0.1:8770.
view.get_settings().set_property("allow-file-access-from-file-urls", True)
view.get_settings().set_property("allow-universal-access-from-file-urls", True)
win.add(view)
win.connect("destroy", Gtk.main_quit)
full = [True]


def key(_win, event):
    if event.keyval in (Gdk.KEY_Escape, Gdk.KEY_F11):
        full[0] = not full[0]
        (win.fullscreen if full[0] else win.unfullscreen)()


def js(code):
    view.run_javascript(code, None, None, None)


# The panel's threads hand their state to the GTK thread, which passes it to the page.
stats = line_stats.LineStats()
panel = robot_panel.Panel(lambda state: GLib.idle_add(js, f"panelUpdate({json.dumps(state)})"), stats=stats)


def panel_message(_content, message):
    try:
        panel.submit(json.loads(message.get_js_value().to_string()))
    except Exception as e:
        print("panel message failed:", e, flush=True)


def stop_pressed(_content, _message):
    dropped = panel.cancel()
    try:
        text = robot_stop.stop()
    except Exception as e:
        text = f"STOP failed: {e}"
    if dropped:
        text += f" (dropped {dropped} queued robot move{'s' if dropped > 1 else ''})"
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "STOP:", text, flush=True)
    js(f"stopResult({json.dumps(text)})")


upload = {"running": False, "done": 0, "total": 0, "text": ""}


def upload_send(**changes):
    upload.update(changes)
    GLib.idle_add(js, f"uploadUpdate({json.dumps(upload)})")


def upload_run():
    """Runs roboflow_upload.py; its PROGRESS / DONE / FAILED lines become the page's upload state."""
    try:
        proc = subprocess.Popen([str(ROOT / ".venv" / "bin" / "python"), "-u", str(ROOT / "roboflow_upload.py")],
                                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except Exception as e:
        return upload_send(running=False, text=f"Upload failed: {e}")
    last = ""
    for line in proc.stdout:
        line = line.strip()
        print("upload:", line, flush=True)
        if line.startswith("PROGRESS "):
            done, total = (int(v) for v in line.split()[1:3])
            upload_send(done=done, total=total, text=f"Uploading {done} / {total}")
        elif line.startswith(("DONE ", "FAILED ")):
            last = line
    code = proc.wait()
    text = last.split(" ", 1)[1] if last else f"uploader ended (exit {code})"
    upload_send(running=False, text=("Done: " if last.startswith("DONE") else "Upload failed: ") + text)


def upload_pressed(_content, _message):
    if upload["running"]:
        return upload_send()
    upload_send(running=True, done=0, total=0, text="Looking for new pictures…")
    threading.Thread(target=upload_run, daemon=True).start()


LIVE_PATTERN = r"python[0-9.]* (-u )?live\.py"   # as in live_watch.sh


def models_send(msg=""):
    models = [{k: m[k] for k in ("name", "model_type", "classes", "modified")} for m in detector_models.list_models()]
    state = {"models": models, "selected": detector_models.selected(), "msg": msg}
    GLib.idle_add(js, f"modelsUpdate({json.dumps(state)})")


def models_message(_content, message):
    try:
        cmd = json.loads(message.get_js_value().to_string())
        if cmd.get("cmd") != "use":
            return models_send()
        if panel.running() or robot_stop.find_runs():
            return models_send("STOP belt_pick.py before changing the model")
        model = detector_models.select(cmd.get("name", ""))
        pids = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", LIVE_PATTERN], capture_output=True, text=True).stdout.split()
        for pid in pids:
            os.kill(int(pid), signal.SIGKILL)   # live.py ignores SIGINT/SIGTERM in the background; it holds only the camera
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "model:", model["name"], "(ended live.py", " ".join(pids) or "none", ")", flush=True)
        models_send(f"Switching to {model['name']}: the camera view comes back in about 30 s")
    except Exception as e:
        print("models message failed:", e, flush=True)
        models_send(f"Failed: {e}")


def stats_poll():
    """Every STATS_POLL_S: live.py's objects_total into the stats, and the front page's numbers to the page."""
    while True:
        try:
            with urllib.request.urlopen(robot_panel.LIVE + "/stats", timeout=2) as r:
                stats.objects(json.load(r).get("objects_total"))
        except Exception:
            pass
        GLib.idle_add(js, f"statsUpdate({json.dumps(stats.snapshot())})")
        time.sleep(STATS_POLL_S)


STATS_POLL_S = 1.0
threading.Thread(target=stats_poll, daemon=True).start()

wifi_state = {"status": None, "networks": [], "busy": None, "msg": "", "ok": None}
wifi_lock = threading.Lock()


def wifi_send(**changes):
    wifi_state.update(changes)
    GLib.idle_add(js, f"wifiUpdate({json.dumps(wifi_state)})")


def wifi_job(cmd):
    try:
        if cmd.get("cmd") == "connect":
            ssid = cmd.get("ssid", "")
            wifi_send(busy=f"Connecting to {ssid}…", msg="", ok=None)
            ok, text = wifi.connect(ssid, cmd.get("password") or None)
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "wifi:", text, flush=True)   # never the password
            wifi_send(status=wifi.status(), networks=wifi.scan(rescan=False), busy=None, msg=text, ok=ok)
        elif cmd.get("cmd") == "scan":
            wifi_send(busy="Searching for networks…", msg="", ok=None)
            wifi_send(status=wifi.status(), networks=wifi.scan(), busy=None)
        else:
            wifi_send(status=wifi.status())
    except Exception as e:
        print("wifi failed:", e, flush=True)
        wifi_send(busy=None, msg=f"Wi-Fi: {e}", ok=False)
    finally:
        wifi_lock.release()


def wifi_message(_content, message):
    try:
        cmd = json.loads(message.get_js_value().to_string())
    except Exception:
        return
    if not wifi_lock.acquire(blocking=False):
        return wifi_send()   # busy: the page already shows what is going on
    threading.Thread(target=wifi_job, args=(cmd,), daemon=True).start()


content.connect("script-message-received::stop", stop_pressed)
content.connect("script-message-received::wifi", wifi_message)
content.connect("script-message-received::models", models_message)
content.connect("script-message-received::upload", upload_pressed)
content.connect("script-message-received::panel", panel_message)
win.connect("key-press-event", key)
view.load_uri(url)
win.show_all()
win.fullscreen()
Gtk.main()
