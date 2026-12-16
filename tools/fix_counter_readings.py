"""#112: fix number + counter readings already stored in the texts (一疋 いちひき -> いっぴき).

Run once, 2026-12-12. Superseded by tools/resync_readings.py (#115), which carries ANY splitter fix to the
stored texts; kept as the record of what #112 changed.

    python -X utf8 tools/fix_counter_readings.py [--write]

New sentences get this from the splitter itself (server._counter_fix); this carries it to what was split before.
Only a reading that is still the plain one is changed: a reading the book's ruby or a hand fix set is left alone.
Without --write it lists what it would change. With --write each changed text is backed up first.
"""
import json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server as S

write = "--write" in sys.argv
BK = os.path.join(S.DATA, "backups", "texts_before112")
changes = 0
for fn in sorted(os.listdir(S.TEXTS)):
    if not fn.endswith(".json"):
        continue
    path = os.path.join(S.TEXTS, fn)
    doc = json.load(open(path, encoding="utf-8"))
    hit = []
    for si, s in enumerate(doc.get("sentences", [])):
        toks = s.get("tokens") or []
        for k, a in enumerate(toks):
            sf = a["s"]
            new = {}
            if len(sf) >= 2 and sf[-1] in S.COUNTERS and all(c in S.NUMERALS for c in sf[:-1]):
                num = sf[:-1]; plain = "".join(S.NUMERALS[c] for c in num)
                cr = S.counter_reading(num[-1], sf[-1]) or (S.NUMERALS[num[-1]], S.COUNTERS[sf[-1]][1])
                want = plain[:len(plain) - len(S.NUMERALS[num[-1]])] + cr[0] + cr[1]
                if a.get("r") in (plain + S.COUNTERS[sf[-1]][1], "") or a.get("r") == "みもと":
                    new[k] = want
            elif k + 1 < len(toks) and sf and all(c in S.NUMERALS for c in sf):
                plain = "".join(S.NUMERALS[c] for c in sf)
                cr = S.counter_reading(sf[-1], toks[k + 1]["s"], sf)
                b = toks[k + 1]
                if cr and a.get("r") == plain and b.get("r") in (S.COUNTERS[b["s"]][1], ""):
                    new[k] = plain[:len(plain) - len(S.NUMERALS[sf[-1]])] + cr[0]
                    new[k + 1] = cr[1]
            for j, r in new.items():
                if toks[j].get("r") != r:
                    hit.append(f"  s{si}: {toks[j]['s']} {toks[j].get('r')} -> {r}   ({s['ja'][:30]})")
                    toks[j]["r"] = r
                    toks[j]["parts"] = S.furi_parts(toks[j]["s"], r)
    if hit:
        changes += len(hit)
        print(f"{doc.get('title', fn)[:30]} ({fn}): {len(hit)}")
        print("\n".join(hit))
        if write:
            os.makedirs(BK, exist_ok=True)
            if not os.path.exists(os.path.join(BK, fn)):
                shutil.copy2(path, os.path.join(BK, fn))
            json.dump(doc, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{changes} readings {'changed' if write else 'would change'}")
