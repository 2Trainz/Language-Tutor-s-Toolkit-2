r"""Backfill the learning record from tutor.log (read-only on the log).

The record (data/learners/<user>/<lang>/events.jsonl) only starts when the server begins writing it. What happened
before is still in tutor.log, as the page's own summaries: one "circle" line per question worked through, one "pitch"
line per pitch check, one "item_review" line per review. This writes them to backfill.jsonl beside the record, in the
same shape, marked "src": "tutor.log". It rewrites backfill.jsonl each run and never touches events.jsonl.

Lines before 2026-12-07 19:33 are marked "…": false: that afternoon also holds test answers typed into the page
while it was being built, and the log cannot tell them from the learner's own. The 19:12 test batch is left out.

Run:  ..\manga-japanese\pc-helper\.venv\Scripts\python.exe -I -X utf8 tools\ledger_backfill.py
"""
import io, json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(HERE, "tutor.log")
SURE_FROM = "2026-12-07T19:33:00"
LEAVE_OUT = [("2026-12-07T19:12:00", "2026-12-07T19:14:00")]
LINE = re.compile(r"^(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d),\d+ INFO client (\{.*\})\s*$")


def main(user="main", lang="ja"):
    out = []
    for raw in io.open(LOG, encoding="utf-8", errors="replace"):
        m = LINE.match(raw)
        if not m:
            continue
        try:
            j = json.loads(m.group(3))
        except Exception:
            continue
        at = f"{m.group(1)}T{m.group(2)}"
        if any(a <= at < b for a, b in LEAVE_OUT):
            continue
        base = {"at": at, "user": user, "lang": lang, "text": "", "src": "tutor.log", "sure": at >= SURE_FROM}
        ev = j.get("ev")
        if ev == "circle":
            out.append({**base, "kind": "circle", "about": j.get("about", ""), "turns": j.get("turns", 0),
                        "outcome": j.get("outcome", ""), "first": j.get("first") or "", "misses": j.get("misses", 0),
                        "used_ladder": bool(j.get("ladder"))})
        elif ev == "pitch":
            jd = j.get("judge") or {}
            out.append({**base, "kind": "pitch", "ja": j.get("text", ""), "ok": bool(jd.get("ok")), "checked": jd.get("checked", 0)})
        elif ev == "item_review":
            out.append({**base, "kind": "review", "ja": j.get("ja", ""), "ok": bool(j.get("ok")), "sides": j.get("sides") or {},
                        "misses": j.get("misses", 0)})
    d = os.path.join(HERE, "data", "learners", user, lang)
    os.makedirs(d, exist_ok=True)
    fn = os.path.join(d, "backfill.jsonl")
    with io.open(fn, "w", encoding="utf-8", newline="\n") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    kinds = {}
    for e in out:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f"{len(out)} lines -> {fn}")
    print("by kind:", kinds, "| not sure (before 19:33 on 12-07):", sum(1 for e in out if not e["sure"]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
