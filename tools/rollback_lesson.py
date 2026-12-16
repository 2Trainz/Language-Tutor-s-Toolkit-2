"""Roll a text's lesson back to its start: where the lesson stands, not what happened.

    python -X utf8 tools/rollback_lesson.py <text_id> [--today-row] [--write]

(the Story package for Parts 1-2 is now the way into the text).
Cleared in data/progress.json for the text: done_upto (where the lesson resumes), the per-sentence step marks (gist,
key, shadow, check) and the shadow best scores. --today-row also drops today's "lesson" rows from days.jsonl, so Home
no longer says ✓ Lesson for it.
Kept, because they are facts about him and not the lesson's place: every word met (items), the tutor's notes, the
remarks, the lesson chat history, and events.jsonl (the record over time is appended, never rewritten).
Dry by default: prints what would change. --write backs up first (data/backups/<name>.before_rollback_<stamp>).
"""
import json, os, shutil, sys, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server as S


def main(tid, today_row, write):
    p = S.load_json(S.PROGRESS, None)
    t = (p or {}).get("texts", {}).get(tid)
    if t is None:
        print("no lesson record for", tid); return
    print(f"{tid}: done_upto {t.get('done_upto', 0)} -> 0; step marks on {len(t.get('sent') or {})} sentences -> none; "
          f"shadow {t.get('shadow') or {}} -> none")
    fn = S.days_file({})
    day = S.day_of()
    rows = S.days_rows({})
    drop = [r for r in rows if today_row and r.get("day") == day and r.get("block") == "lesson"]
    for r in drop:
        print("days.jsonl drop:", json.dumps(r, ensure_ascii=False)[:160])
    if not write:
        print("(dry: nothing written; add --write)"); return
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = os.path.join(S.DATA, "backups"); os.makedirs(bdir, exist_ok=True)
    shutil.copy2(S.PROGRESS, os.path.join(bdir, f"progress.before_rollback_{stamp}.json"))
    with S.lock:
        p = S.load_json(S.PROGRESS, None)
        t = p["texts"][tid]
        t["done_upto"] = 0
        t["sent"] = {}
        t["shadow"] = {}
        t["rolled_back"] = dt.datetime.now().isoformat(timespec="seconds")
        S.save_json(S.PROGRESS, p)
    if drop:
        shutil.copy2(fn, os.path.join(bdir, f"days.before_rollback_{stamp}.jsonl"))
        keep = [r for r in rows if r not in drop]
        with open(fn, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("written; backups in", bdir, "stamp", stamp)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(a[0], "--today-row" in sys.argv, "--write" in sys.argv)
