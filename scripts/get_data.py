"""Copy the course data into data/raw/ (never edits the originals).

The data lives in the course repo under project/data/history and project/data/batches.
Two ways to get it:

  1) From your local clone of the course repo (after `git pull upstream main` there):
       python scripts/get_data.py --source ~/teaganle
  2) Straight from a git URL (shallow clone into a temp folder, then copy):
       python scripts/get_data.py --repo-url https://github.com/<owner>/<course-repo>.git

The data folder is in .gitignore, so it is never committed.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "raw"


def copy_from(src_root):
    src = Path(src_root).expanduser() / "project" / "data"
    if not (src / "history").is_dir():
        sys.exit(f"ERROR: {src / 'history'} not found. Pull the course repo first, or check --source.")
    copied = 0
    for sub in ("history", "batches"):
        (DEST / sub).mkdir(parents=True, exist_ok=True)
        for f in sorted((src / sub).glob("*.csv")):
            shutil.copy2(f, DEST / sub / f.name)
            copied += 1
    print(f"Copied {copied} files into {DEST}")
    for sub in ("history", "batches"):
        names = sorted(p.name for p in (DEST / sub).glob("*.csv"))
        print(f"  {sub}: {', '.join(names) if names else '(none)'}")


def clone_and_copy(url, retries=3):
    with tempfile.TemporaryDirectory() as tmp:
        for attempt in range(1, retries + 1):
            r = subprocess.run(["git", "clone", "--depth", "1", url, tmp + "/repo"], capture_output=True, text=True)
            if r.returncode == 0:
                break
            print(f"git clone failed (attempt {attempt}/{retries}): {r.stderr.strip()}", file=sys.stderr)
            shutil.rmtree(tmp + "/repo", ignore_errors=True)
            if attempt == retries:
                sys.exit("ERROR: could not clone the course repo")
            time.sleep(2 * attempt)
        copy_from(tmp + "/repo")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.environ.get("COURSE_REPO_DIR", "~/teaganle"),
                    help="local clone of the course repo (default: $COURSE_REPO_DIR or ~/teaganle)")
    ap.add_argument("--repo-url", default=os.environ.get("COURSE_REPO_URL"),
                    help="git URL of the course repo (used instead of --source)")
    a = ap.parse_args()
    if a.repo_url:
        clone_and_copy(a.repo_url)
    else:
        copy_from(a.source)
