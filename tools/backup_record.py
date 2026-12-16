r"""Back up the learner's record. Three things, each checked, none of them ever deletes anything:

  1. a git commit of data/ (the written record: every answer row, plan, result), so each day's state can be got back;
  2. a copy of data/ in a folder on another disk, recordings included (a file removed here stays there);
  3. the repository's whole history as one file beside that copy (repo.bundle).

The server runs it at each start and when a day is closed. By hand:

  & "..\manga-japanese\pc-helper\.venv\Scripts\python.exe" -I tools\backup_record.py

It is off until data/backup.json exists (so a copy of the program never commits its user's record into the program's
own repository unasked):  {"to": "E:\\some\\folder", "commit": true}
  to      where the second copy goes (put it on another disk). Without it the record is on one disk: reported as a problem.
  commit  also commit data/ to the git repository the tutor sits in. Only for a private repository: it puts the
          learner's record in that repository's history. Default false.
Every run adds a line to backup.log (JSON) in the tutor's folder."""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
SKIP = ("dict", "bank", "tts", "audio", "sim")  # folders of data/ that are downloaded, rebuilt, or the simulator's
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _run(args, timeout=180):
    try:
        p = subprocess.run(args, cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, creationflags=NO_WINDOW)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:  # noqa: BLE001  (a timeout, a missing program)
        return -1, f"{type(e).__name__}: {e}"


def _record_files():
    """Every file of data/ outside the skipped folders: (path relative to data/, size)."""
    out = []
    for root, dirs, files in os.walk(DATA):
        if os.path.abspath(root) == os.path.abspath(DATA):
            dirs[:] = [x for x in dirs if x not in SKIP]
        for f in files:
            p = os.path.join(root, f)
            try:
                out.append((os.path.relpath(p, DATA), os.path.getsize(p)))
            except OSError:
                pass
    return out


def _commit(reason, problems):
    git = shutil.which("git")
    if not git or not os.path.isdir(os.path.join(HERE, ".git")):
        problems.append("no git here: the written record has no history")
        return {"made": False, "why": "no git"}
    if os.path.exists(os.path.join(HERE, ".git", "index.lock")):
        return {"made": False, "why": "git is busy (another commit is running); next run takes it"}
    rc, staged = _run([git, "diff", "--cached", "--name-only"])
    other = [x for x in staged.splitlines() if x.strip() and not x.startswith("data/")]
    if rc != 0:
        problems.append("git could not be read: " + staged.strip()[:200])
        return {"made": False, "why": "git error"}
    if other:  # somebody is in the middle of their own commit: don't sweep their files into this one
        return {"made": False, "why": f"{len(other)} other files are staged by someone else; next run takes it"}
    rc, out = _run([git, "ls-files", "-d", "--", "data"])
    gone = [x for x in out.splitlines() if x.strip()]
    if gone:  # a tracked record file is missing from disk: say so, and do not record the loss as if it were meant
        problems.append(f"{len(gone)} record files are gone from disk (still in git's history), e.g. {gone[0]}")
    rc, out = _run([git, "add", "--ignore-removal", "--", "data"])
    if rc != 0:
        problems.append("git add failed: " + out.strip()[:200])
        return {"made": False, "why": "git add failed"}
    rc, names = _run([git, "diff", "--cached", "--name-only"])
    n = len([x for x in names.splitlines() if x.strip()])
    if not n:
        return {"made": False, "why": "nothing new since the last one", "files": 0}
    rc, out = _run([git, "commit", "-q", "-m", f"record: {dt.datetime.now():%Y-%m-%d %H:%M} ({reason}), {n} files"])
    if rc != 0:
        problems.append("git commit failed: " + out.strip()[:200])
        return {"made": False, "why": "git commit failed"}
    rc, sha = _run([git, "rev-parse", "--short", "HEAD"])
    return {"made": True, "files": n, "commit": sha.strip()}


def _copy(to, problems):
    dst = os.path.join(to, "data")
    try:
        os.makedirs(dst, exist_ok=True)
    except OSError as e:
        problems.append(f"the second copy's folder can't be made ({to}): {e}")
        return {"made": False}
    args = ["robocopy", DATA, dst, "/E", "/R:1", "/W:1", "/NFL", "/NDL", "/NP", "/NJH", "/NJS", "/XD"] + list(SKIP)
    rc, out = _run(args, timeout=900)
    if rc < 0 or rc >= 8:  # robocopy: 0-7 are kinds of success, 8 and up mean files failed
        problems.append(f"the copy to {to} failed (robocopy {rc}): " + out.strip()[-200:])
    files = _record_files()
    missing = [r for r, size in files
               if not os.path.isfile(os.path.join(dst, r)) or os.path.getsize(os.path.join(dst, r)) != size]
    # a row file that grew while it was being copied is not a fault: it is whole again at the next run
    missing = [r for r in missing if not r.endswith((".jsonl", ".log"))] if len(missing) <= 5 else missing
    if missing:
        problems.append(f"{len(missing)} files differ between here and the copy, e.g. {missing[0]}")
    return {"made": rc >= 0 and rc < 8, "to": dst, "files": len(files), "differ": len(missing)}


def _bundle(to, problems):
    git = shutil.which("git")
    if not git:
        return {"made": False}
    tmp, final = os.path.join(to, "repo.bundle.tmp"), os.path.join(to, "repo.bundle")
    rc, out = _run([git, "bundle", "create", tmp, "--all"], timeout=600)
    if rc == 0:
        rc, out = _run([git, "bundle", "verify", tmp], timeout=600)
    if rc != 0:
        problems.append("the history file could not be written or did not verify: " + out.strip()[-200:])
        return {"made": False}
    os.replace(tmp, final)
    return {"made": True, "mb": round(os.path.getsize(final) / 1e6, 1)}


def backup(reason="by hand"):
    """One run. Never raises: what went wrong is in "problems", and ok is true only when that list is empty."""
    problems, out = [], {"at": dt.datetime.now().isoformat(timespec="seconds"), "reason": reason}
    cfg_file = os.path.join(DATA, "backup.json")
    if not os.path.isfile(cfg_file):  # off: nothing is written, not even the log line
        return {**out, "state": "off", "ok": None, "problems": [], "why": "no data/backup.json"}
    try:
        try:
            with open(cfg_file, encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, ValueError) as e:
            cfg = {}
            problems.append(f"data/backup.json can't be read: {e}")
        to = str(cfg.get("to") or "")
        out["commit"] = _commit(reason, problems) if cfg.get("commit") else {"made": False, "why": "commit is off"}
        if not to:
            problems.append("no second copy is set (data/backup.json): the record is on one disk only")
        else:
            out["copy"] = _copy(to, problems)
            out["history"] = _bundle(to, problems) if out["copy"].get("made") else {"made": False}
        rec = [s for r, s in _record_files() if r.endswith(".wav")]
        out["recordings"] = {"n": len(rec), "mb": round(sum(rec) / 1e6)}  # nothing trims these: this is their size
        free = shutil.disk_usage(HERE).free / 1e9
        out["free_gb"] = round(free)
        if free < 20:
            problems.append(f"only {free:.0f} GB free on the tutor's disk")
    except Exception as e:  # noqa: BLE001
        problems.append(f"the backup itself broke: {type(e).__name__}: {e}")
    out["problems"], out["ok"] = problems, not problems
    try:
        with open(os.path.join(HERE, "backup.log"), "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = backup(sys.argv[1] if len(sys.argv) > 1 else "by hand")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    sys.exit(0 if r["ok"] else 1)
