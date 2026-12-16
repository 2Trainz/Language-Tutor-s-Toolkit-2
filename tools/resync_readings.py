"""#115: bring the readings stored in the texts up to date with the splitter.

    python -X utf8 tools/resync_readings.py [--write]

Stored sentences keep the splitter's readings from when they were split, so a splitter fix (#112 counters, #115
voicing) never reached them. For every sentence whose split is the same today:
  - a reading the splitter made (not the book's ruby, not fixed) takes today's reading;
  - a fixed reading stays, unless server.fix_refused() would refuse it today (a dictionary form overwriting the
    reading in context: 待っ ま, 見 みる, 発 はつ), and then today's reading comes back.
The book's ruby is never touched. Without --write it lists; with --write each changed text is backed up first.
Run it after any change to the splitter's readings.
"""
import json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server as S

write = "--write" in sys.argv
BK = os.path.join(S.DATA, "backups", "texts_before_resync_" + time.strftime("%Y%m%d"))
total = 0
for fn in sorted(os.listdir(S.TEXTS)):
    if not fn.endswith(".json"):
        continue
    path = os.path.join(S.TEXTS, fn)
    doc = json.load(open(path, encoding="utf-8"))
    hit = []
    for si, s in enumerate(doc.get("sentences", [])):
        toks = s.get("tokens") or []
        fresh = S.tokens(s["ja"])
        if [t["s"] for t in fresh] != [t["s"] for t in toks]:
            continue  # split differently (the book's ruby placed as its own tokens): leave it
        for k, t in enumerate(toks):
            new = fresh[k]["r"]
            if t.get("ruby") or t.get("r", "") == new:
                continue
            if t.get("fixed"):
                probe = [dict(x) for x in toks]
                probe[k]["r"] = new
                why = S.fix_refused(probe, k, t["r"])
                if not why:
                    continue
                note = f"fix undone: {why}"
            else:
                note = "splitter's reading"
            hit.append(f"  s{si}: {t['s']} {t.get('r')} -> {new}  ({note})   {s['ja'][:26]}")
            t["r"] = new; t.pop("fixed", None); t["parts"] = S.furi_parts(t["s"], new)
    if hit:
        total += len(hit)
        print(f"{doc.get('title', fn)[:30]} ({fn}): {len(hit)}")
        print("\n".join(hit))
        if write:
            os.makedirs(BK, exist_ok=True)
            if not os.path.exists(os.path.join(BK, fn)):
                shutil.copy2(path, os.path.join(BK, fn))
            json.dump(doc, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{total} readings {'changed' if write else 'would change'}")
