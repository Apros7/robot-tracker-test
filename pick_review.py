"""Review page for recorded live runs (port 8775): one card per tracked object, to flag failed grips and show
where the grip should have been. Stdlib only, run with the venv or system python:

  python3 pick_review.py                          # grip_runs/latest, its belt_pick.log if there is one
  python3 pick_review.py --run grip_runs/live_2026-11-13_10-00-00 --log belt_pick_run.log

A run is what `live.py --record` writes (pick_record.py). Each card steps through the object's frames
(drawn as on the live page) and lists the robot's log lines for its id (belt_pick.py prints "id N: ..."
and indented lines after it). The operator sets an outcome (held / failed / not picked) and may click
where the two fingers should have come down. Everything is saved on every change to marks.json in the run
folder, keyed by track id:

  {"outcome": "held" | "failed" | "not_picked" | null, "note": str,
   "better": {"frame": n, "fingers_img": [[x, y], [x, y]],   # drawn-image px of that frame
              "centre_mm": [x, y], "angle_deg": a,            # belt mm, angle as grip.choose's (long axis)
              "offset_mm": [dx, dy],                          # from the frame's centre_mm (outline centre)
              "from_grip_mm": [dx, dy] | null} | null}        # from the grip the tracker chose then

Read marks.json, not the browser. Open http://<this machine's ip>:8775.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "grip_runs"
PORT = 8775
ID_LINE = re.compile(r"^id (\d+):")


def parse_log(text: str) -> dict[int, list[str]]:
    """belt_pick.py output grouped by track id: an "id N: ..." line and the indented lines after it."""
    out: dict[int, list[str]] = {}
    current = None
    for line in text.splitlines():
        m = ID_LINE.match(line)
        if m:
            current = int(m.group(1))
            out.setdefault(current, []).append(line)
        elif current is not None and line.startswith("  "):
            out[current].append(line.strip())
        else:
            current = None
    return out


def cards(index: dict, log: dict[int, list[str]]) -> list[dict]:
    """Per track: its frames (image, homography, centre, grip) and summary, sorted by id. Tracks with no
    grip status and nothing in the log (never trusted, never picked) are left out."""
    frames = {f["frame"]: f for f in index["frames"]}
    out = []
    for key, rec in sorted(index["tracks"].items(), key=lambda kv: int(kv[0])):
        tid = int(key)
        if rec.get("grip_status") is None and tid not in log:
            continue
        seq = []
        for n in rec["frames"]:
            f = frames.get(n)
            if f is None:
                continue
            mine = next((t for t in f["tracks"] if t["id"] == tid), None)
            seq.append({"frame": n, "image": f["image"], "to_mm": f["to_mm"],
                        "centre_mm": mine and mine["centre_mm"], "grip": mine and mine["grip"]})
        if seq:
            out.append({"id": tid, "frames": seq, "grip": rec.get("grip"), "grip_status": rec.get("grip_status"),
                        "conf": rec.get("conf"), "detections": rec.get("detections"), "log": log.get(tid, [])})
    return out


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pick Review</title>
<style>
:root {
  --bg: #eef2f4; --surface: #ffffff; --fg: #17232b; --muted: #5d6d77; --line: #cfd9df;
  --accent: #0b6e8a; --good: #1d7a46; --bad: #b3261e; --better: #00a2ff;
  --sans: system-ui, sans-serif; --mono: ui-monospace, monospace;
}
@media (prefers-color-scheme: dark) { :root {
  --bg: #10171c; --surface: #18222a; --fg: #e3ebef; --muted: #93a4ae; --line: #2a3943;
  --accent: #4fb3d1; --good: #5cc38a; --bad: #f2867e; color-scheme: dark } }
body { margin: 0; background: var(--bg); color: var(--fg); font: 14px/1.5 var(--sans); padding: 24px 16px 48px; }
header { max-width: 80rem; margin: 0 auto 16px; display: grid; gap: 10px; }
h1 { font-size: 1.6rem; margin: 0; }
p { margin: 0; max-width: 70ch; color: var(--muted); }
.bar { position: sticky; top: 0; z-index: 5; background: var(--bg); border-bottom: 1px solid var(--line);
  max-width: 80rem; margin: 0 auto 16px; padding-block: 10px; font-family: var(--mono); font-size: 0.85rem; color: var(--muted); }
.grid { max-width: 80rem; margin: 0 auto; display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; overflow: hidden; display: grid; align-content: start; }
.card.failed { box-shadow: 0 0 0 2px var(--bad); border-color: var(--bad); }
.card.held { border-color: var(--good); }
.pic { position: relative; background: #000; cursor: crosshair; }
.pic img { width: 100%; height: auto; display: block; }
.pic svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.body { padding: 8px 10px 10px; display: grid; gap: 6px; min-width: 0; font-size: 0.8rem; }
.row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.id { font-family: var(--mono); font-weight: 600; font-size: 0.95rem; }
.muted { color: var(--muted); }
button { font: inherit; font-size: 0.78rem; border: 1px solid var(--line); background: var(--surface); color: var(--fg); border-radius: 6px; padding: 4px 9px; cursor: pointer; }
button:focus-visible, textarea:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
button[aria-pressed=true].o-held { background: var(--good); color: #fff; border-color: var(--good); }
button[aria-pressed=true].o-failed { background: var(--bad); color: #fff; border-color: var(--bad); }
button[aria-pressed=true].o-not_picked { background: var(--muted); color: #fff; border-color: var(--muted); }
ul { margin: 0; padding: 0; list-style: none; font-family: var(--mono); font-size: 0.72rem; color: var(--muted); overflow-wrap: anywhere; }
textarea { font: inherit; font-size: 0.8rem; width: 100%; box-sizing: border-box; min-height: 2.4em; background: var(--bg); color: var(--fg); border: 1px solid var(--line); border-radius: 6px; padding: 4px 6px; }
.better { color: var(--better); font-family: var(--mono); font-size: 0.75rem; }
</style>
</head>
<body>
<header>
  <h1>Pick review</h1>
  <p>Run <code>%%RUN%%</code>: %%N%% objects. Each image is the detector's crop, belt travel downward: green outline = this
  object, grey = other detections, magenta/orange = the open fingertips where the tracker put the grip, yellow dot = grip centre.
  Step through the frames with ‹ ›. Set what happened, and if the grip should have been elsewhere, click where each of the two
  fingers should have come down (two clicks, blue). Saved on the Jetson as you go.</p>
</header>
<div class="bar"><output id="status" aria-live="polite">Loading…</output></div>
<main class="grid" id="grid"></main>
<script>
const CARDS = %%CARDS%%;
let marks = %%MARKS%%;
const status = document.getElementById("status");
const OUTCOMES = [["held", "Held"], ["failed", "Failed"], ["not_picked", "Not picked"]];

function toMm(H, p) {
  const w = H[6] * p[0] + H[7] * p[1] + H[8];
  return [(H[0] * p[0] + H[1] * p[1] + H[2]) / w, (H[3] * p[0] + H[4] * p[1] + H[5]) / w];
}
function wrap90(a) { while (a > 90) a -= 180; while (a <= -90) a += 180; return a; }
const r1 = (v) => Math.round(v * 10) / 10;

function better(card, fr, pts) {
  const a = toMm(fr.to_mm, pts[0]), b = toMm(fr.to_mm, pts[1]);
  const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  // grip.choose's angle is the gripped section's long axis; the fingers close at right angles to it
  const close = [b[0] - a[0], b[1] - a[1]];
  const ang = wrap90(Math.atan2(-close[0], close[1]) * 180 / Math.PI);
  const g = fr.grip;
  return {frame: fr.frame, fingers_img: pts.map(p => p.map(r1)), centre_mm: c.map(r1), angle_deg: r1(ang),
          offset_mm: fr.centre_mm ? [r1(c[0] - fr.centre_mm[0]), r1(c[1] - fr.centre_mm[1])] : null,
          from_grip_mm: g ? [r1(c[0] - g.x_mm), r1(c[1] - g.y_mm)] : null};
}

function summary() {
  const n = (o) => Object.values(marks).filter(m => m.outcome === o).length;
  const b = Object.values(marks).filter(m => m.better).length;
  return `held ${n("held")} · failed ${n("failed")} · not picked ${n("not_picked")} · better grip given ${b} · of ${CARDS.length}`;
}
async function save() {
  try {
    const r = await fetch("marks", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(marks)});
    status.textContent = summary() + (r.ok ? "  (saved)" : "  (NOT saved: server answered " + r.status + ")");
  } catch (e) { status.textContent = summary() + "  (NOT saved: is pick_review.py still running?)"; }
}
function mark(id) { return marks[id] || (marks[id] = {outcome: null, note: "", better: null}); }

function build(card) {
  const el = document.createElement("article");
  el.className = "card";
  const g = card.grip;
  const gtxt = g ? `grip ${g.angle_deg > 0 ? "+" : ""}${Math.round(g.angle_deg)}° · ${Math.round(g.width_mm)} mm${g.thin ? "" : " · wide"}` : `grip ${card.grip_status || "—"}`;
  el.innerHTML = `
    <div class="pic"><img alt="Track ${card.id}"><svg aria-hidden="true"></svg></div>
    <div class="body">
      <div class="row"><span class="id">id ${card.id}</span><span class="muted">${gtxt}${card.conf != null ? " · conf " + card.conf.toFixed(2) : ""}</span></div>
      <div class="row"><button type="button" class="prev" aria-label="Previous frame">‹</button>
        <span class="fr muted"></span><button type="button" class="next" aria-label="Next frame">›</button>
        <button type="button" class="clear">Clear better grip</button></div>
      <div class="row">${OUTCOMES.map(([k, t]) => `<button type="button" class="o o-${k}" data-o="${k}" aria-pressed="false">${t}</button>`).join("")}</div>
      <div class="better"></div>
      <textarea placeholder="Note (optional)" aria-label="Note for id ${card.id}"></textarea>
      <ul>${card.log.map(l => `<li>${l.replace(/[&<>]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]))}</li>`).join("") || "<li>not in the robot log</li>"}</ul>
    </div>`;
  const img = el.querySelector("img"), svg = el.querySelector("svg"), m0 = marks[card.id];
  let i = m0 && m0.better ? Math.max(0, card.frames.findIndex(f => f.frame === m0.better.frame)) : card.frames.length - 1;
  let pending = [];
  function draw() {
    const fr = card.frames[i], m = marks[card.id];
    img.src = "img/" + fr.image;
    el.querySelector(".fr").textContent = `frame ${i + 1}/${card.frames.length}`;
    el.className = "card" + (m && m.outcome ? " " + m.outcome : "");
    el.querySelectorAll(".o").forEach(b => b.setAttribute("aria-pressed", String(!!m && m.outcome === b.dataset.o)));
    const pts = pending.length ? pending : (m && m.better && m.better.frame === fr.frame ? m.better.fingers_img : []);
    svg.innerHTML = pts.map(p => `<circle cx="${p[0]}" cy="${p[1]}" r="4" fill="none" stroke="#00a2ff" stroke-width="2"/>`).join("")
      + (pts.length === 2 ? `<line x1="${pts[0][0]}" y1="${pts[0][1]}" x2="${pts[1][0]}" y2="${pts[1][1]}" stroke="#00a2ff" stroke-width="1.5"/>` : "");
    const b = m && m.better;
    el.querySelector(".better").textContent = pending.length === 1 ? "now click the second finger" :
      b ? `better grip (frame ${card.frames.findIndex(f => f.frame === b.frame) + 1}): ${b.angle_deg > 0 ? "+" : ""}${b.angle_deg}°, ` +
          (b.from_grip_mm ? `${b.from_grip_mm[0]}, ${b.from_grip_mm[1]} mm from the chosen grip` : `at ${b.centre_mm} mm`) : "";
  }
  img.addEventListener("load", () => svg.setAttribute("viewBox", `0 0 ${img.naturalWidth} ${img.naturalHeight}`));
  el.querySelector(".pic").addEventListener("click", (ev) => {
    const r = img.getBoundingClientRect();
    pending.push([(ev.clientX - r.left) * img.naturalWidth / r.width, (ev.clientY - r.top) * img.naturalHeight / r.height]);
    if (pending.length === 2) { mark(card.id).better = better(card, card.frames[i], pending); pending = []; save(); }
    draw();
  });
  el.querySelector(".prev").addEventListener("click", () => { i = Math.max(0, i - 1); pending = []; draw(); });
  el.querySelector(".next").addEventListener("click", () => { i = Math.min(card.frames.length - 1, i + 1); pending = []; draw(); });
  el.querySelector(".clear").addEventListener("click", () => { pending = []; if (marks[card.id]) { marks[card.id].better = null; save(); } draw(); });
  el.querySelectorAll(".o").forEach(b => b.addEventListener("click", () => {
    const m = mark(card.id); m.outcome = m.outcome === b.dataset.o ? null : b.dataset.o; save(); draw();
  }));
  const ta = el.querySelector("textarea");
  ta.value = (m0 && m0.note) || "";
  ta.addEventListener("change", () => { mark(card.id).note = ta.value; save(); });
  draw();
  return el;
}
const grid = document.getElementById("grid");
CARDS.forEach(c => grid.appendChild(build(c)));
status.textContent = CARDS.length ? summary() : "No tracked objects in this run yet (reload when there are).";
</script>
</body>
</html>
"""


def page(run: Path, log_file: Path | None) -> str:
    f = run / "index.json"   # not there until live.py has seen something
    index = json.loads(f.read_text()) if f.exists() else {"frames": [], "tracks": {}}
    log = parse_log(log_file.read_text(errors="replace")) if log_file and log_file.exists() else {}
    marks_file = run / "marks.json"
    marks = json.loads(marks_file.read_text()) if marks_file.exists() else {}
    data = cards(index, log)
    # "</" can't end the script element from inside the JSON
    return (PAGE.replace("%%CARDS%%", json.dumps(data).replace("</", "<\\/")).replace("%%MARKS%%", json.dumps(marks).replace("</", "<\\/"))
            .replace("%%N%%", str(len(data))).replace("%%RUN%%", html.escape(run.resolve().name)))


def make_handler(run: Path, log_file: Path | None):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(200, page(run, log_file).encode(), "text/html; charset=utf-8")
            elif path.startswith("/img/"):
                image = run / Path(path[5:]).name   # no directories: only this run's drawn images
                if image.suffix == ".jpg" and image.exists():
                    self._send(200, image.read_bytes(), "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")
            elif path == "/marks":
                f = run / "marks.json"
                self._send(200, f.read_bytes() if f.exists() else b"{}", "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.split("?")[0] != "/marks":
                return self._send(404, b"not found", "text/plain")
            try:
                marks = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if not isinstance(marks, dict):
                    raise ValueError
            except ValueError:
                return self._send(400, b"expected a JSON object keyed by track id", "text/plain")
            tmp = run / "marks.json.tmp"
            tmp.write_text(json.dumps(marks, indent=1))
            tmp.replace(run / "marks.json")
            self._send(200, b"ok", "text/plain")

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=str(RUNS / "latest"), help="a folder written by live.py --record (default: grip_runs/latest)")
    ap.add_argument("--log", help="belt_pick.py output (default: belt_pick.log in the run folder)")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    run = Path(args.run)
    log_file = Path(args.log) if args.log else run / "belt_pick.log"
    print(f"run {run.resolve()}\nlog {log_file}{'' if log_file.exists() else ' (not there yet)'}\nhttp://0.0.0.0:{args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(run, log_file)).serve_forever()


if __name__ == "__main__":
    main()
