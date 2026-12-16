"""Fill in the dated meetings ("met") of words that were on record before 2026-12-08 (PATCHES #73), from tutor.log.

Before that day an item kept totals only. The page did log every exercise as it ended ("client {"ev": "circle", ...}"),
with the word, the time, how it ended and whether the first reply was right. This reads those lines back into
progress.json so a word's standing (server.standing) rests on dated meetings, not on a guess from the totals.

  python -I -X utf8 tools/backfill_met.py            show what would be written
  python -I -X utf8 tools/backfill_met.py --write    write it (a copy goes to data/backup first)

Only items with no "met" yet are touched; nothing else in the file changes. Limits: the log line does not say whether
the word was given outright or the reading was wrong, so where it disagrees with the item's own totals the totals win
(the last "streak" meetings ended right, the one before did not; no right on record = none ended right); the text comes from
the tutor's notebook when it has the exercise, else from the item when it has one text only.
"""
import io, json, os, re, shutil, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import server  # noqa: E402

LINE = re.compile(r'^(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d),\d+ INFO client (\{"ev": "(?:circle|item_review)".*\})\s*$')


def main(write: bool):
    p = server.load_json(server.PROGRESS, None)
    if not p:
        sys.exit("no progress.json")
    notes = {}
    for n in p.get("teach_notes", []):
        notes.setdefault((n.get("about", ""), n.get("at", "")[:16]), n.get("text", ""))
    found = {}
    with io.open(os.path.join(HERE, "tutor.log"), encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE.match(line)
            if not m:
                continue
            try:
                e = json.loads(m.group(3))
            except ValueError:
                continue
            at = f"{m.group(1)}T{m.group(2)}"
            if e["ev"] == "item_review":
                continue  # the review's own circle line carries the meeting; this one only adds the sides (below)
            about = str(e.get("about", ""))
            word = re.sub(r"^[①-⑳]\s*", "", about)
            word = re.sub(r"^recall\s+", "", word).strip("〜~～ ")
            key = next((k for k in ("w:" + word, "g:" + word) if k in p["items"]), None)
            if not key or e.get("outcome") not in ("got", "told", "left", "gave") or not e.get("first"):
                continue
            it = p["items"][key]
            text = notes.get((about, at[:16].replace("T", " "))) or (it["texts"][0] if len(it.get("texts", [])) == 1 else "")
            row = {"at": at, "ok": e["outcome"] == "got", "first": e.get("first") == "got_it", "text": text,
                   "via": "recall" if about.startswith("recall ") else "words", "from": "log"}
            if isinstance(e.get("turns"), int):
                row["turns"] = e["turns"]
            if isinstance(e.get("misses"), int):
                row["misses"] = e["misses"]
            if e.get("ladder"):
                row["ladder"] = True
            found.setdefault(key, []).append(row)
    changed = 0
    for key, rows in sorted(found.items()):
        it = p["items"][key]
        if it.get("met"):
            continue
        before = server.standing(it)
        # Where the log and the item's totals disagree, the totals win: they knew when a word was given or read wrong.
        n, s = len(rows), min(int(it.get("streak", 0)), len(rows))
        if not it.get("right"):
            for r in rows:
                r["ok"] = False
        else:
            for r in rows[n - s:]:
                r["ok"] = True
            if it.get("wrong") and n > s:
                rows[n - s - 1]["ok"] = False
        for r in rows:
            r["first"] = r["first"] and r["ok"]
        it["met"] = rows[-server.MET_KEEP:]
        after = server.standing(it)
        changed += 1
        oks = sum(r["ok"] for r in rows)
        print(f"{it['ja']:　<8} {len(rows)} meetings, {oks} ended right ({it['right']} right, {it['wrong']} wrong, streak {it['streak']} on record): "
              f"stage {before['stage']} -> {after['stage']} {after['name']}")
    thin = [it["ja"] for it in p["items"].values() if not it.get("met")]
    print(f"\n{changed} items filled in; {len(thin)} have no meetings in the log: {' '.join(thin)}")
    print("stages 1-6:", server.stage_counts(p)[1:])
    if write and changed:
        os.makedirs(os.path.join(server.DATA, "backup"), exist_ok=True)
        shutil.copy2(server.PROGRESS, os.path.join(server.DATA, "backup", "progress.before-met-backfill-" + time.strftime("%Y%m%d-%H%M%S") + ".json"))
        with server.lock:
            server.save_json(server.PROGRESS, p)
        print("written.")
    elif not write:
        print("nothing written (run with --write).")


if __name__ == "__main__":
    main("--write" in sys.argv)
