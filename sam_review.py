"""Review page for SAM's outline options (port 8778): plain SAM vs. the depth-picked outline (grip3d "neg").

    .venv/bin/python sam_review.py prepare grip_runs/recordings/<rec> [...] [--n 15]
    .venv/bin/python sam_review.py prepare grip_runs/cases/<case> [...] --n 99      (button-app pictures)
    .venv/bin/python sam_review.py serve [grip_runs/sam_review/<run>]      -> http://10.0.0.185:8778

prepare (needs the GPU: Quit grip_cases.py first) runs RF-DETR on every frame of the recordings
(or on each case folder: colour.png + depth_mm.npy from grip_cases.py) and,
per detection on the belt (box centre inside the belt outline), SAM's plain answer ("first", what live.py uses), its 3 candidates without hints
("pick") and with 'not this' points on blobs over grip3d.STONE_MM ("neg"); grip3d.pick_mask chooses
among the "neg" ones (what grip3d.plan uses). A frame's change = the largest 1 - IoU(first, chosen)
over its detections; the N most changed frames, at least MIN_GAP frames apart within a recording,
are drawn into grip_runs/sam_review/<time>/: overview_<id>.jpg (plain left, chosen right),
det_<id>_<k>.jpg (first | pick 1-3 | neg 1-3 with the points as red crosses, the chosen one framed
yellow) and index.json.

serve shows them with buttons per frame (chosen better / same / plain better / both wrong, plus a
note); verdicts are saved in the run's marks.json ({frame id: {"verdict", "note", "time"}}).
"""

import argparse
import datetime
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "grip_runs" / "sam_review"
PORT = 8778
MIN_GAP = 6        # selected frames of one recording are at least this many frames apart (~3 s at 2/s)
TILE_H = 220       # height of one candidate tile (px)
PAD = 40           # context around a box in the tiles (image px)
YELLOW, RED, GREEN, WHITE = (0, 255, 255), (0, 0, 255), (0, 255, 0), (255, 255, 255)


def iou(a, b) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def analyse(colour, depth, cam, ref, predict, outline, grip3d):
    """Per detection: box, conf, first mask, pick masks/scores, neg masks/scores/points, chosen index,
    costs, change (1 - IoU of first and chosen)."""
    bf = grip3d.belt_frame(colour, depth, cam, ref)
    h, w = colour.shape[:2]
    # only detections whose box centre is on the belt (the floor and the frame's aluminium profiles
    # beside it get detections too, operator 2026-11-24)
    dets = [p for p in predict(colour, 0.4)
            if bf["belt_img"][min(h - 1, max(0, int(p["y"]))), min(w - 1, max(0, int(p["x"])))]]
    if not dets:
        return bf, []
    outline.set_image(colour, bf["height"])
    tall = outline.state["tall"]
    out = []
    for p in dets:
        box = (p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2)
        first, _, _ = outline.candidates(box, "first")
        pick, pick_sc, _ = outline.candidates(box, "pick")
        neg, neg_sc, pts = outline.candidates(box, "neg")
        if not len(first) or not len(neg):
            continue
        old, _ = grip3d.pick_mask(neg, neg_sc, bf["height"], bf["blue_any"], tall)   # without box and plain
        neg = np.concatenate([neg, first[:1]])          # index 3 = plain SAM, as grip3d's outline does
        neg_sc = np.concatenate([neg_sc, _first_sc(outline, box)])
        chosen, costs = grip3d.pick_mask(neg, neg_sc, bf["height"], bf["blue_any"], tall, box)
        out.append({"box": box, "conf": p["confidence"], "first": first[0], "pick": pick, "pick_sc": pick_sc,
                    "neg": neg, "neg_sc": neg_sc, "pts": pts, "chosen": chosen, "costs": costs,
                    "change": 1 - iou(first[0], neg[chosen]), "old_change": 1 - iou(first[0], neg[old])})
    return bf, out


def _first_sc(outline, box):
    return outline.candidates(box, "first")[1][:1]


def tint(img, mask, colour, alpha=0.45):
    over = img.copy()
    over[mask] = colour
    out = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, colour, 2)
    return out


def label(img, text, colour=WHITE):
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1)
    return img


def det_strip(colour, d):
    """first | pick 1-3 | neg 1-3 (crosses = 'not this' points), chosen neg tile framed yellow."""
    h, w = colour.shape[:2]
    x1, y1, x2, y2 = d["box"]
    cx0, cy0 = max(0, int(x1) - PAD), max(0, int(y1) - PAD)
    cx1, cy1 = min(w, int(x2) + PAD), min(h, int(y2) + PAD)
    tiles = []

    def tile(mask, text, pts=(), frame=None):
        img = tint(colour, mask, GREEN)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), WHITE, 1)
        for px, py in pts:
            cv2.drawMarker(img, (int(px), int(py)), RED, cv2.MARKER_TILTED_CROSS, 18, 3)
        img = img[cy0:cy1, cx0:cx1]
        img = cv2.resize(img, (max(1, int(img.shape[1] * TILE_H / img.shape[0])), TILE_H))
        label(img, text, YELLOW if frame else WHITE)
        if frame:
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), YELLOW, 6)
        tiles.append(img)

    plain_chosen = d["chosen"] == len(d["neg"]) - 1
    tile(d["first"], ("CHOSEN " if plain_chosen else "") + f"plain SAM cost {d['costs'][-1]:.2f}", frame=plain_chosen)
    for i, (m, sc) in enumerate(zip(d["pick"], d["pick_sc"])):
        tile(m, f"no hints {i + 1} ({sc:.2f})")
    for i, (m, sc) in enumerate(zip(d["neg"][:-1], d["neg_sc"][:-1])):
        tag = "CHOSEN " if i == d["chosen"] else ""
        tile(m, f"{tag}hints {i + 1} ({sc:.2f}) cost {d['costs'][i]:.2f}", d["pts"], frame=(i == d["chosen"]))
    gap = np.full((TILE_H, 8, 3), 40, np.uint8)
    row = []
    for k, t in enumerate(tiles):
        row += [t, gap]
        if k in (0, 3):   # wider gap between the groups
            row += [np.full((TILE_H, 20, 3), 0, np.uint8)]
    return np.hstack(row[:-1])


def overview(colour, bf, dets):
    cols = np.nonzero(bf["belt_img"].any(axis=0))[0]
    x0, x1 = (max(0, cols[0] - 40), min(colour.shape[1], cols[-1] + 40)) if len(cols) else (0, colour.shape[1])
    panels = []
    for name, key in (("plain SAM", "first"), ("depth-picked (chosen)", None)):
        img = colour.copy()
        for k, d in enumerate(dets):
            m = d["first"] if key else d["neg"][d["chosen"]]
            img = tint(img, m, GREEN)
            bx1, by1, bx2, by2 = (int(v) for v in d["box"])
            cv2.rectangle(img, (bx1, by1), (bx2, by2), WHITE, 1)
            label_pos = (bx1 + 3, by1 + 18)
            cv2.putText(img, f"#{k}", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, f"#{k}", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
            if not key:
                for px, py in d["pts"]:
                    cv2.drawMarker(img, (int(px), int(py)), RED, cv2.MARKER_TILTED_CROSS, 16, 3)
        panels.append(label(img[:, x0:x1], name))
    return np.hstack([panels[0], np.full((colour.shape[0], 12, 3), 0, np.uint8), panels[1]])


def prepare(recs, n):
    sys.path.insert(0, str(ROOT))
    import grip3d
    import live
    predict = live.load_rfdetr(sam=False)[0]
    outline = grip3d.load_outliner()
    scored = []
    for rec in recs:
        rec = Path(rec)
        if (rec / "colour.png").exists():   # a case folder: one picture, k = "case"
            items, rec_path = ["case"], rec
        else:
            items, rec_path = sorted(p.stem for p in (rec / "colour").glob("*.jpg")), rec
        t0 = time.time()
        for k in items:
            colour, depth, cam, ref, name = grip3d.load_case_or_frame(rec if k == "case" else rec / k)
            _, dets = analyse(colour, depth, cam, ref, predict, outline, grip3d)
            if dets:
                scored.append((max(d["change"] for d in dets), str(rec_path), k))
        if k != "case":
            print(f"{rec.name}: {len(items)} frames in {time.time() - t0:.0f} s", flush=True)
    chosen = []
    for score, rec, k in sorted(scored, reverse=True):
        if k == "case" or all(r != rec or c == "case" or abs(int(k) - int(c)) >= MIN_GAP for _, r, c in chosen):
            chosen.append((score, rec, k))
        if len(chosen) >= n:
            break
    out = RUNS / datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out.mkdir(parents=True)
    index = []
    for score, rec, k in sorted(chosen, key=lambda c: (c[1], c[2])):
        rec = Path(rec)
        colour, depth, cam, ref, name = grip3d.load_case_or_frame(rec if k == "case" else rec / k)
        bf, dets = analyse(colour, depth, cam, ref, predict, outline, grip3d)
        fid = rec.name if k == "case" else f"{rec.name}_{k}"
        cv2.imwrite(str(out / f"overview_{fid}.jpg"), overview(colour, bf, dets), [cv2.IMWRITE_JPEG_QUALITY, 88])
        entry = {"id": fid, "rec": rec.name, "frame": k, "change": round(score, 3), "dets": []}
        for j, d in sorted(enumerate(dets), key=lambda e: -e[1]["change"]):
            img = f"det_{fid}_{j}.jpg"
            cv2.imwrite(str(out / img), det_strip(colour, d), [cv2.IMWRITE_JPEG_QUALITY, 88])
            entry["dets"].append({"k": j, "conf": round(d["conf"], 2), "change": round(d["change"], 3),
                                  "old_change": round(d["old_change"], 3), "points": len(d["pts"]),
                                  "chosen": "plain" if d["chosen"] == len(d["neg"]) - 1 else d["chosen"] + 1, "img": img})
        index.append(entry)
    (out / "index.json").write_text(json.dumps({"made": datetime.datetime.now().isoformat(timespec="seconds"),
                                                "recordings": [Path(r).name for r in recs],
                                                "frames_with_detections": len(scored), "frames": index}, indent=1))
    print(f"{len(index)} frames into {out}")
    return out


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SAM outline review</title><style>
body{background:#111;color:#ddd;font:15px sans-serif;margin:16px}
.card{background:#1c1c1c;border-radius:8px;padding:12px;margin:0 0 28px}
h2{margin:0 0 6px;font-size:18px} .sub{color:#999;margin-bottom:8px}
img{max-width:100%;display:block;margin:6px 0;border-radius:4px}
.ov{max-height:640px;width:auto}
.strip{overflow-x:auto} .strip img{max-width:none;height:220px}
.cap{color:#aaa;font-size:13px}
.btns button{font-size:15px;margin:4px 6px 4px 0;padding:8px 12px;border-radius:6px;border:1px solid #555;background:#2a2a2a;color:#ddd;cursor:pointer}
.btns button.on{background:#2a7;border-color:#2a7;color:#fff}
textarea{width:100%;max-width:700px;height:44px;background:#222;color:#ddd;border:1px solid #444;border-radius:4px}
.legend{background:#1c1c1c;padding:10px 12px;border-radius:8px;margin-bottom:20px;line-height:1.5}
.saved{color:#6c6;font-size:13px;margin-left:8px}
</style></head><body>
<h1>SAM outline review</h1>
<div class="legend" id="legend"></div>
<div id="cards"></div>
<script>
const V=[["chosen","depth-picked better"],["same","about the same"],["plain","plain SAM better"],["wrong","both wrong"]];
let marks={};
async function load(){
  const idx=await (await fetch('index.json')).json();
  try{marks=await (await fetch('marks.json?'+Date.now())).json()}catch(e){marks={}}
  document.getElementById('legend').innerHTML=
   `${idx.frames.length} pictures out of ${idx.frames_with_detections} with detections (${idx.recordings.join(', ')}), sorted by name; when there were more, the ones where the depth-picked outline differs most from plain SAM's.<br>
   Overview: <b>left plain SAM</b> (what live.py used), <b>right depth-picked</b> (what grip3d now uses); red crosses = 'not this' points on things over 8 mm high.<br>
   Per detection: plain SAM | SAM's 3 candidates without hints | its 3 candidates with the 'not this' points. The yellow-framed tile was chosen (plain SAM competes too): least belt-blue + least over 8 mm + least outside the detector's box. Numbers: SAM's own score, our cost.`;
  const root=document.getElementById('cards');
  for(const f of idx.frames){
    const c=document.createElement('div'); c.className='card';
    let h=`<h2>${f.frame==='case'?f.rec:f.rec+' frame '+f.frame}</h2><div class="sub">change ${(f.change*100).toFixed(0)} % (1 - overlap of plain and chosen)</div>
      <img class="ov" src="overview_${f.id}.jpg" loading="lazy">`;
    for(const d of f.dets){
      h+=`<div class="cap">#${d.k}: detector confidence ${d.conf}, ${d.points} 'not this' point(s), chosen candidate ${d.chosen}, change ${(d.change*100).toFixed(0)} %</div>
        <div class="strip"><img src="${d.img}" loading="lazy"></div>`;
    }
    h+=`<div class="btns">${V.map(([k,t])=>`<button data-v="${k}">${t}</button>`).join('')}<span class="saved"></span></div>
      <textarea placeholder="note (optional)"></textarea>`;
    c.innerHTML=h; root.appendChild(c);
    const m=marks[f.id]||{}, ta=c.querySelector('textarea'), saved=c.querySelector('.saved');
    ta.value=m.note||'';
    const paint=()=>c.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.v===(marks[f.id]||{}).verdict));
    paint();
    const send=async()=>{
      const r=await fetch('mark',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({id:f.id,verdict:(marks[f.id]||{}).verdict||null,note:ta.value})});
      saved.textContent=r.ok?'saved':'NOT saved';
    };
    c.querySelectorAll('button').forEach(b=>b.onclick=()=>{marks[f.id]={...(marks[f.id]||{}),verdict:b.dataset.v};paint();send()});
    ta.onchange=()=>{marks[f.id]={...(marks[f.id]||{}),note:ta.value};send()};
  }
}
load();
</script></body></html>"""


def serve(run: Path):
    marks_path = run / "marks.json"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0].lstrip("/")
            if path in ("", "index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            f = (run / path).resolve()
            if f.parent != run.resolve() or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = "image/jpeg" if f.suffix == ".jpg" else "application/json"
            self._send(200, f.read_bytes(), ctype)

        def do_POST(self):
            if self.path != "/mark":
                return self._send(404, b"not found", "text/plain")
            try:
                m = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                marks = json.loads(marks_path.read_text()) if marks_path.exists() else {}
                marks[str(m["id"])] = {"verdict": m.get("verdict"), "note": m.get("note", ""),
                                       "time": datetime.datetime.now().isoformat(timespec="seconds")}
                marks_path.write_text(json.dumps(marks, indent=1))
                self._send(200, b"ok", "text/plain")
            except Exception as e:
                self._send(400, str(e).encode(), "text/plain")

    print(f"serving {run} on http://0.0.0.0:{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "serve"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.paths, a.n)
    else:
        runs = sorted(RUNS.glob("*/index.json"))
        serve(Path(a.paths[0]) if a.paths else runs[-1].parent)
