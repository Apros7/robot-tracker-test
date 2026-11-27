"""Upload the touchscreen's training pictures (frame_record.py) to a Roboflow project.

usage: .venv/bin/python roboflow_upload.py [--dry-run]
Key and project come from .env: ROBOFLOW_UPLOAD_API_KEY (falls back to ROBOFLOW_API_KEY) and
ROBOFLOW_UPLOAD_PROJECT (the project's url slug; "workspace/project" also works, the workspace is
taken from the key). Every recordings/frames_*/ folder is one Roboflow batch named after it, split train.
A picture is uploaded only once: each folder's uploaded.txt lists the files that went up (Roboflow's
"duplicate" answer counts as uploaded), so a stopped or failed run continues where it stopped.
The folder being recorded right now is skipped (live.py's /record says which).
Prints "PROGRESS <done> <total>" after each picture and a last line "DONE ..." or "FAILED ...";
kiosk.py starts this from the admin menu and shows those lines.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import frame_record

ROOT = Path(__file__).resolve().parent
UPLOADED = "uploaded.txt"
LIVE = "http://127.0.0.1:8770"
RETRIES = 3


def load_env(path=ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def recording_now():
    """Name of the folder live.py is recording into, or None (also when live.py isn't running)."""
    try:
        with urllib.request.urlopen(LIVE + "/record", timeout=2) as r:
            s = json.load(r)
        return s["folder"] if s.get("recording") else None
    except Exception:
        return None


def pending(out_dir=None, skip=None):
    """[(folder, [jpg paths not yet uploaded])] for every recording folder in out_dir (default
    frame_record.OUT_DIR) except `skip`, oldest first."""
    todo = []
    for folder in sorted((out_dir or frame_record.OUT_DIR).glob(frame_record.PREFIX + "*")):
        if not folder.is_dir() or folder.name == skip:
            continue
        done_file = folder / UPLOADED
        done = set(done_file.read_text().split()) if done_file.exists() else set()
        files = [p for p in sorted(folder.glob("*.jpg")) if p.name not in done]
        if files:
            todo.append((folder, files))
    return todo


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="only count what would be uploaded")
    args = ap.parse_args()
    load_env()
    key = os.environ.get("ROBOFLOW_UPLOAD_API_KEY") or os.environ.get("ROBOFLOW_API_KEY")
    project = os.environ.get("ROBOFLOW_UPLOAD_PROJECT", "").strip("/").split("/")[-1]
    todo = pending(skip=recording_now())
    total = sum(len(files) for _, files in todo)
    print(f"{total} pictures to upload in {len(todo)} recordings", flush=True)
    if args.dry_run or total == 0:
        print(f"DONE {'nothing new to upload' if total == 0 else f'{total} would be uploaded'}", flush=True)
        return 0
    if not key or not project:
        print("FAILED set ROBOFLOW_UPLOAD_API_KEY and ROBOFLOW_UPLOAD_PROJECT in .env", flush=True)
        return 1
    from roboflow.adapters import rfapi

    done = 0
    for folder, files in todo:
        with open(folder / UPLOADED, "a") as log:
            for path in files:
                for attempt in range(RETRIES):
                    try:
                        rfapi.upload_image(key, project, str(path), batch_name=folder.name, split="train")
                        break
                    except Exception as e:
                        err = getattr(e, "message", None) or str(e)
                        print(f"  {path.name}: {err}", flush=True)
                        if attempt == RETRIES - 1:
                            print(f"FAILED after {done} of {total}: {err}", flush=True)
                            return 1
                        time.sleep(2 * (attempt + 1))
                log.write(path.name + "\n")
                log.flush()
                done += 1
                print(f"PROGRESS {done} {total}", flush=True)
    print(f"DONE uploaded {done} pictures to {project}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
