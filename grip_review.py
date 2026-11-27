"""Review page for grip runs (port 8774): every annotated frame of a run, with a button to mark it wrong.

A run is a folder in grip_runs/ with index.json (frames, their image and per-object results) and the
annotated JPEGs, as written by grip_eval.py. Marks are saved to marks.json in that folder on every
click, so they can be read back without the browser. Run it with the venv or system python (stdlib only):

  python3 grip_review.py                 # newest run
  python3 grip_review.py --run grip_runs/video_2026-11-12_16-23-36

Open http://<this machine's ip>:8774.
"""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "grip_runs"
PORT = 8774

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grip Point Review</title>
<style>
:root {
  --bg: #eef2f4; --surface: #ffffff; --fg: #17232b; --muted: #5d6d77; --line: #cfd9df;
  --accent: #0b6e8a; --good: #1d7a46; --bad: #b3261e; --finger: #c026d3; --wide: #e07b00;
  --sans: system-ui, sans-serif; --mono: ui-monospace, monospace;
}
@media (prefers-color-scheme: dark) { :root {
  --bg: #10171c; --surface: #18222a; --fg: #e3ebef; --muted: #93a4ae; --line: #2a3943;
  --accent: #4fb3d1; --good: #5cc38a; --bad: #f2867e; --finger: #e879f9; --wide: #f5a742; color-scheme: dark } }
body { margin: 0; background: var(--bg); color: var(--fg); font: 14px/1.5 var(--sans); padding: 24px 16px 48px; }
header { max-width: 72rem; margin: 0 auto 20px; display: grid; gap: 12px; }
h1 { font-size: 1.6rem; margin: 0; }
p { margin: 0; max-width: 65ch; color: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 8px 20px; font-size: 0.85rem; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.sw { width: 14px; height: 10px; border-radius: 2px; display: inline-block; }
.bar { position: sticky; top: 0; z-index: 5; background: var(--bg); border-bottom: 1px solid var(--line);
  max-width: 72rem; margin: 0 auto 16px; padding-block: 10px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.bar output { font-family: var(--mono); font-size: 0.85rem; color: var(--muted); flex: 1 1 12rem; min-width: 0; overflow-wrap: anywhere; }
button { font: inherit; font-size: 0.85rem; border: 1px solid var(--line); background: var(--surface); color: var(--fg); border-radius: 6px; padding: 6px 12px; cursor: pointer; }
button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.grid { max-width: 72rem; margin: 0 auto; display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 12px; }
.card { margin: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 6px; overflow: hidden; display: grid; position: relative; }
.card img { width: 100%; height: auto; display: block; }
.card.wrong { border-color: var(--bad); box-shadow: 0 0 0 2px var(--bad); }
.mark { position: absolute; top: 6px; right: 6px; padding: 3px 8px; font-size: 0.72rem; opacity: 0.92; }
.card.wrong .mark { background: var(--bad); color: #fff; border-color: var(--bad); }
figcaption { padding: 8px 10px 10px; font-size: 0.78rem; display: grid; gap: 4px; min-width: 0; }
.fr { font-family: var(--mono); font-weight: 500; }
ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 2px; font-family: var(--mono); font-variant-numeric: tabular-nums; }
.ok { color: var(--good); } .bad { color: var(--bad); } .muted { color: var(--muted); }
</style>
</head>
<body>
<header>
  <h1>Grip point review</h1>
  <p>Run <code>%%RUN%%</code>: %%N%% frames with a detection. RF-DETR found the piece, SAM2 drew the green outline, and the grip
  checklist (grip.py) placed the open fingertips. Mark every frame where the grip is in the wrong place or at the wrong angle.
  Marks are saved on the Jetson as you click.</p>
  <div class="legend">
    <span><i class="sw" style="background: var(--finger)"></i>open fingertips, thin grip (up to 25 mm)</span>
    <span><i class="sw" style="background: var(--wide)"></i>open fingertips, wide grip</span>
    <span><i class="sw" style="background: #ffd400"></i>grip centre</span>
    <span><i class="sw" style="background: #4fc04f"></i>SAM outline</span>
    <span><i class="sw" style="background: #999"></i>cut by the image edge, not tracked</span>
  </div>
  <p>Belt travel is downward in each image. The label is the gripped section's angle from the travel direction and its width between the fingers.</p>
</header>
<div class="bar">
  <button type="button" id="clear">Clear marks</button>
  <output id="list" aria-live="polite">Loading marks…</output>
</div>
<main class="grid">
%%CARDS%%
</main>
<script>
let marks = new Set(%%MARKS%%);
const out = document.getElementById("list");
function render(note) {
  document.querySelectorAll(".card").forEach((card) => {
    const on = marks.has(Number(card.dataset.frame));
    card.classList.toggle("wrong", on);
    const b = card.querySelector(".mark");
    b.setAttribute("aria-pressed", String(on));
    b.textContent = on ? "Marked wrong" : "Mark wrong";
  });
  const list = [...marks].sort((a, b) => a - b);
  out.textContent = (list.length ? "Marked wrong: " + list.join(", ") : "No frames marked.") + (note ? "  " + note : "");
}
async function save() {
  try {
    const r = await fetch("marks", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify([...marks])});
    render(r.ok ? "(saved)" : "(NOT saved: server answered " + r.status + ")");
  } catch (e) { render("(NOT saved: is grip_review.py still running?)"); }
}
document.querySelector(".grid").addEventListener("click", (ev) => {
  const b = ev.target.closest(".mark");
  if (!b) return;
  const f = Number(b.closest(".card").dataset.frame);
  marks.has(f) ? marks.delete(f) : marks.add(f);
  render(); save();
});
document.getElementById("clear").addEventListener("click", () => { marks.clear(); render(); save(); });
render();
</script>
</body>
</html>
"""


def describe(obj: dict) -> str:
    """One caption line for an object's result."""
    if obj["result"] == "grip":
        g = obj["grip"]
        return f'<li class="ok">grip {g["angle_deg"]:+.0f}° · {g["width_mm"]:.0f} mm{"" if g["thin"] else " · wide"}</li>'
    if obj["result"] == "no grip":
        f = obj["failed"]
        return f'<li class="bad">no grip (fits {f["fits"]}, through {f["through"]}, even {f["even"]})</li>'
    if obj["result"].startswith("cut"):
        return '<li class="muted">cut by edge</li>'
    return f'<li class="muted">{html.escape(obj["result"])}</li>'


def page(run: Path) -> str:
    index = json.loads((run / "index.json").read_text())
    marks_file = run / "marks.json"
    marks = json.loads(marks_file.read_text()) if marks_file.exists() else []
    cards = []
    for entry in index:
        f, image = entry["frame"], html.escape(entry["image"])
        lines = "".join(describe(o) for o in entry["objects"])
        cards.append(f'<figure class="card" data-frame="{f}"><button type="button" class="mark" aria-pressed="false" id="m{f}">Mark wrong</button>'
                     f'<img src="img/{image}" alt="Frame {f}" loading="lazy" width="236" height="465">'
                     f'<figcaption><span class="fr">Frame {f}</span><ul>{lines}</ul></figcaption></figure>')
    return (PAGE.replace("%%CARDS%%", "\n".join(cards)).replace("%%N%%", str(len(index)))
            .replace("%%RUN%%", html.escape(run.name)).replace("%%MARKS%%", json.dumps(sorted(marks))))


def make_handler(run: Path):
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
                self._send(200, page(run).encode(), "text/html; charset=utf-8")
            elif path.startswith("/img/"):
                image = run / Path(path[5:]).name   # no directories: only this run's images
                if image.suffix == ".jpg" and image.exists():
                    self._send(200, image.read_bytes(), "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")
            elif path == "/marks":
                f = run / "marks.json"
                self._send(200, f.read_bytes() if f.exists() else b"[]", "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.split("?")[0] != "/marks":
                return self._send(404, b"not found", "text/plain")
            try:
                marks = sorted({int(v) for v in json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))})
            except (ValueError, TypeError):
                return self._send(400, b"expected a JSON list of frame numbers", "text/plain")
            (run / "marks.json").write_text(json.dumps(marks))
            self._send(200, b"ok", "text/plain")

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", help="a folder in grip_runs/ (default: the newest)")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    run = Path(args.run) if args.run else max((p for p in RUNS.iterdir() if (p / "index.json").exists()), key=lambda p: p.stat().st_mtime)
    print(f"run {run}\nhttp://0.0.0.0:{args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(run)).serve_forever()


if __name__ == "__main__":
    main()
