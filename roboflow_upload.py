"""Upload the touchscreen's training pictures (frame_record.py) to a Roboflow project.

usage: .venv/bin/python roboflow_upload.py [--dry-run]
Key and project come from .env: ROBOFLOW_UPLOAD_API_KEY (falls back to ROBOFLOW_API_KEY) and
ROBOFLOW_UPLOAD_PROJECT (the project's url slug; "workspace/project" also works, the workspace is
taken from the key). upload_target.json next to this file, when it exists, overrides the project and
uploads only pictures taken at or after its "since" (unix seconds, the picture file's mtime), so a new
project doesn't get every older picture; mission control's Training tab writes it (see load_target).
Every frames_*/ folder in frame_record.OUT_DIR (the USB drive) is one Roboflow batch named after it, split train.
A picture is uploaded only once: each folder's uploaded.txt lists the files that went up (Roboflow's
"duplicate" answer counts as uploaded), so a stopped or failed run continues where it stopped.
The folder being recorded right now is skipped (live.py's /record says which).
WORKERS pictures are in flight at once (each Roboflow request takes ~1-5 s, nearly all of it Roboflow's
processing, so one at a time left the line idle); each is marked as soon as it is up, so the count rises
picture by picture. On a picture that still fails after RETRIES, no new ones start, the ones in flight finish.
Prints "PROGRESS <done> <total>" after each picture and a last line "DONE ..." or "FAILED ...";
kiosk.py starts this from the admin menu and shows those lines.
"""
import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import frame_record

ROOT = Path(__file__).resolve().parent
UPLOADED = "uploaded.txt"
TARGET = ROOT / "upload_target.json"   # {"project": "workspace/project", "since": unix s, "set_by", "set_at"}
LIVE = "http://127.0.0.1:8770"
RETRIES = 3
WORKERS = 100   # uploads in flight at once (operator 2026-11-27); no Roboflow limit seen up to 100, see AGENTS.md


def load_env(path=ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_target(path=None):
    """(project slug or None, since in unix seconds or None) from upload_target.json; (None, None) without it.

    A broken file raises, so an upload never quietly falls back to the .env project with every old picture."""
    path = path or TARGET
    if not path.exists():
        return None, None
    t = json.loads(path.read_text(encoding="utf-8"))
    project = str(t.get("project") or "").strip("/").split("/")[-1] or None
    since = t.get("since")
    return project, (float(since) if since is not None else None)


def recording_now():
    """Name of the folder live.py is recording into, or None (also when live.py isn't running)."""
    try:
        with urllib.request.urlopen(LIVE + "/record", timeout=2) as r:
            s = json.load(r)
        return s["folder"] if s.get("recording") else None
    except Exception:
        return None


def pending(out_dir=None, skip=None, since=None):
    """[(folder, [jpg paths not yet uploaded])] for every recording folder in out_dir (default
    frame_record.OUT_DIR) except `skip`, oldest first; with `since` (unix s) only pictures whose file
    mtime is at or after it."""
    todo = []
    for folder in sorted((out_dir or frame_record.OUT_DIR).glob(frame_record.PREFIX + "*")):
        if not folder.is_dir() or folder.name == skip:
            continue
        done_file = folder / UPLOADED
        done = set(done_file.read_text().split()) if done_file.exists() else set()
        files = [p for p in sorted(folder.glob("*.jpg")) if p.name not in done
                 and (since is None or p.stat().st_mtime >= since)]
        if files:
            todo.append((folder, files))
    return todo


def pending_summary(out_dir=None, skip=None, since=None) -> dict:
    """Count and total size of not-yet-uploaded pictures: {files, folders, bytes, mb}."""
    if since is None:
        try:
            _, since = load_target()
        except Exception:
            since = None
    todo = pending(out_dir=out_dir, skip=skip, since=since)
    total_files = 0
    total_bytes = 0
    for _, files in todo:
        total_files += len(files)
        for p in files:
            try:
                total_bytes += p.stat().st_size
            except OSError:
                pass
    return {"files": total_files, "folders": len(todo), "bytes": total_bytes, "mb": round(total_bytes / 1e6, 1)}


def archive_completed(out_dir=None, skip=None) -> list[str]:
    """Move fully uploaded recordings/frames_* folders into sibling uploaded/ so recordings/ only holds pending batches."""
    base = Path(out_dir or frame_record.OUT_DIR)
    if not base.is_dir():
        return []
    dest_root = (base.parent / "uploaded") if base.name == "recordings" else (base / "uploaded")
    moved = []
    for folder in sorted(base.glob(frame_record.PREFIX + "*")):
        if not folder.is_dir() or folder.name == skip:
            continue
        done_file = folder / UPLOADED
        if not done_file.exists():
            continue
        done = set(done_file.read_text().split())
        jpgs = list(folder.glob("*.jpg"))
        if not jpgs or any(p.name not in done for p in jpgs):
            continue
        dest_root.mkdir(parents=True, exist_ok=True)
        target = dest_root / folder.name
        n = 2
        while target.exists():
            target = dest_root / f"{folder.name}_{n}"
            n += 1
        shutil.move(str(folder), str(target))
        moved.append(folder.name)
    return moved


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="only count what would be uploaded")
    args = ap.parse_args()
    load_env()
    key = os.environ.get("ROBOFLOW_UPLOAD_API_KEY") or os.environ.get("ROBOFLOW_API_KEY")
    project = os.environ.get("ROBOFLOW_UPLOAD_PROJECT", "").strip("/").split("/")[-1]
    try:
        target, since = load_target()
    except (OSError, ValueError, TypeError) as e:
        print(f"FAILED {TARGET.name} is unreadable: {e}", flush=True)
        return 1
    project = target or project
    if since is not None:
        print(f"project {project}: only pictures from {time.strftime('%Y-%m-%d %H:%M', time.localtime(since))} on", flush=True)
    active = recording_now()
    if not args.dry_run:
        archive_completed(skip=active)
    todo = pending(skip=active, since=since)
    total = sum(len(files) for _, files in todo)
    total_mb = round(sum(p.stat().st_size for _, files in todo for p in files if p.exists()) / 1e6, 1)
    print(f"{total} pictures ({total_mb:.1f} MB) to upload in {len(todo)} recordings", flush=True)
    if args.dry_run or total == 0:
        print(f"DONE {'nothing new to upload' if total == 0 else f'{total} ({total_mb:.1f} MB) would be uploaded'}", flush=True)
        return 0
    if not key or not project:
        print("FAILED set ROBOFLOW_UPLOAD_API_KEY and ROBOFLOW_UPLOAD_PROJECT in .env", flush=True)
        return 1
    done, failed = upload_all(key, project, todo, total)
    moved = archive_completed(skip=active)
    if moved:
        print(f"moved {len(moved)} completed recording(s) to uploaded/", flush=True)
    if failed:
        print(f"FAILED after {done} of {total}: {failed}", flush=True)
        return 1
    print(f"DONE uploaded {done} pictures ({total_mb:.1f} MB) to {project}", flush=True)
    return 0


def upload_one(key, project, folder, path):
    """Uploads one picture, RETRIES tries; returns None or the last error text."""
    from roboflow.adapters import rfapi
    for attempt in range(RETRIES):
        try:
            rfapi.upload_image(key, project, str(path), batch_name=folder.name, split="train")
            return None
        except Exception as e:
            err = getattr(e, "message", None) or str(e)
            print(f"  {path.name}: {err}", flush=True)
            if attempt == RETRIES - 1:
                return err
            time.sleep(2 * (attempt + 1))


def upload_all(key, project, todo, total, workers=None):
    """Uploads `todo` (from pending) with `workers` (WORKERS) in flight, marking each in its folder's
    uploaded.txt as it finishes (from this thread only). Returns (pictures uploaded, first error or None)."""
    jobs = iter([(folder, path) for folder, files in todo for path in files])
    logs = {folder: open(folder / UPLOADED, "a") for folder, _ in todo}
    done, failed, running = 0, None, {}
    try:
        with cf.ThreadPoolExecutor(workers or WORKERS) as pool:
            def submit():
                job = next(jobs, None)
                if job is not None:
                    running[pool.submit(upload_one, key, project, *job)] = job
            for _ in range(workers or WORKERS):
                submit()
            while running:
                finished, _ = cf.wait(running, return_when=cf.FIRST_COMPLETED)
                for fut in finished:
                    folder, path = running.pop(fut)
                    err = fut.result()
                    if err is None:
                        logs[folder].write(path.name + "\n")
                        logs[folder].flush()
                        done += 1
                        print(f"PROGRESS {done} {total}", flush=True)
                    elif failed is None:
                        failed = err
                    if failed is None:
                        submit()
    finally:
        for log in logs.values():
            log.close()
    return done, failed


if __name__ == "__main__":
    sys.exit(main())
