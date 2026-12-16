"""Check net cues before a net is planned (#139).

    python -X utf8 tools/net_cues_check.py 呼ぶ 声 ...        check these words' cues
    python -X utf8 tools/net_cues_check.py --file cues.json   check a draft ({"w:...": {"cues": [...]}} or {"呼ぶ": [...]})
    options: --user main (whose record: words netted before, words he may not know)

Per word: the cues it has by language, what gives the word away (cue_leaks), and in Japanese and mixed cues the words
the learner may not know (not in his map, not common enough for him; same rule as quick questions). Also how many
times the word was already asked in a net: nets rotate words. Nothing is blocked; the writer decides.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import server as S  # noqa: E402

WANT = {"ja": 2, "mix": 1, "en": 2}  # said + frame, mixed, scene + edges


def main(argv):
    user, draft, words = "main", None, []
    it = iter(argv)
    for x in it:
        if x == "--user":
            user = next(it)
        elif x == "--file":
            draft = json.load(open(next(it), encoding="utf-8"))
        else:
            words.append(x)
    d = {"user": user, "lang": "ja"}
    own = {}
    if draft:
        for k, v in draft.items():
            if k.startswith("_"):
                continue
            cues = v.get("cues") if isinstance(v, dict) else v
            m = re.match(r"w:([^\[]+)", k)
            own[m.group(1) if m else k] = cues
            words.append(m.group(1) if m else k)
    words = list(dict.fromkeys(words))
    if not words:
        sys.exit(__doc__)
    res = S.net_items(d, {"words": words, "cues": own, "stack": True})
    known, common = S.km_known(d), S.quick_common_rank(d)
    netted = {}
    for r in S._jsonl(os.path.join(S.LEARNERS, *S.learner(d), "net.jsonl")):
        netted.setdefault(r.get("ja"), set()).add(r.get("plan") or r.get("at", "")[:10])
    bad = 0
    for x in res["items"]:
        n = {k: 0 for k in WANT}
        probs = []
        for c in x["cues"]:
            n[c["lang"]] += 1
            if c["leaks"]:
                probs.append(f"  leak [{c['angle']}]: {', '.join(c['leaks'])}")
            if c["lang"] in ("ja", "mix"):
                t = re.sub(r"[。．\.]", " ", c["text"])
                unk = [u for u in S.quick_unknown({"q": t}, known, common) if not re.fullmatch(r"[A-Za-z'’\-]+", u) and u != x["ja"]]
                if unk:
                    probs.append(f"  may not know [{c['angle']}]: {', '.join(unk)}")
        short = [f"{k} {n[k]}/{v}" for k, v in WANT.items() if n[k] < v]
        seen = netted.get(x["ja"])
        head = f"{x['ja']} ({x.get('kana', '')})" + (f"  NETTED BEFORE in {len(seen)} plan(s): {', '.join(sorted(seen))}" if seen else "")
        print(head)
        if short:
            print("  short: " + ", ".join(short))
        for p in probs:
            print(p)
        bad += bool(short or probs)
    for s in res["no_cue"]:
        print(f"{s}: NO CUES")
    for s in res["missing"]:
        print(f"{s}: not in the word bank")
    print(f"\n{len(res['items'])} words with cues, {len(res['no_cue'])} without, {len(res['missing'])} unknown to the bank; "
          f"{bad} to look at. Known-word rule: his map + word-list rank <= {common}.")


if __name__ == "__main__":
    main(sys.argv[1:])
