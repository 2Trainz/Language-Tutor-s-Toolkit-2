"""Build a lesson package from its hand-written spec (the chat's side of the pipeline, notes/gist_framework.md).

    python -X utf8 tools/build_pack.py data/learners/main/ja/packs/<id>.spec.json

The spec holds what only the chat can write: the core (the words the lesson is tied around, each with his read), a
prediction for every piece (known / half / unknown), the spot checks and the close. This splits each sentence ONCE
and writes the pieces into the package, so the tutor never re-splits at run time and nothing in a session is the
splitter's surprise. Pieces it can't find a prediction for are listed: add them to the spec and build again.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server as S

PUNCT = set("、。！？「」『』（）・…　 ")


def bare(x):
    return (x or "").split("-")[0].strip("〜~～ ")


def build(spec_fn):
    sp = json.load(open(spec_fn, encoding="utf-8"))
    doc = json.load(open(S.text_path(sp["text_id"]), encoding="utf-8"))
    pred = {}
    for level in ("known", "half", "unknown"):  # a later level wins: unknown over half over known
        for w in sp["predict"].get(level, []):
            pred[w] = level
    missing, out = [], []
    for i in sp["sentences"]:
        s = doc["sentences"][i]
        words = S.breakdown({"ja": s["ja"]})["words"]
        stored, cur = [(x["s"], x.get("r") or "") for x in s.get("tokens") or []], 0  # the book's own ruby is in these
        fix = sp.get("kana_fix", {}).get(str(i), {})  # readings that change where two pieces meet (一疋 いっぴき)
        pieces = []
        for w in words:
            k = next((n for n in range(cur, len(stored)) if stored[n][0] == w["s"]), None)
            if k is not None:
                cur = k + 1
                if stored[k][1]:
                    w = dict(w, r=stored[k][1])
            if w["s"] in fix:
                w = dict(w, r=fix[w["s"]])
            if not w["s"].strip() or all(c in PUNCT for c in w["s"]):
                continue
            keys = [w["s"], bare(w.get("lemma")), S.modern_form(bare(w.get("lemma")) or w["s"])]
            p = next((pred[k] for k in keys if k in pred), None)
            if p is None:
                missing.append(f"s{i} {w['s']} ({bare(w.get('lemma'))}, {w['pos']})")
            pieces.append({"s": w["s"], "r": w.get("r") or "", "pos": w["pos"], "kind": w.get("kind") or {},
                           "en": w.get("en") or "", "lemma": bare(w.get("lemma")), "pred": p or "unpredicted", "core": None})
        for ci, c in enumerate(sp["core"]):  # the core's pieces: the first run of them in this sentence
            if c["s"] != i:
                continue
            n = len(c["pieces"])
            for k in range(len(pieces) - n + 1):
                if [x["s"] for x in pieces[k:k + n]] == c["pieces"] and not any(x["core"] is not None for x in pieces[k:k + n]):
                    for x in pieces[k:k + n]:
                        x["core"] = ci
                    break
            else:  # not side by side (くるくる … どたっ): the pieces in order, each the first free one after the last
                k, hit = 0, []
                for want in c["pieces"]:
                    while k < len(pieces) and (pieces[k]["s"] != want or pieces[k]["core"] is not None):
                        k += 1
                    if k < len(pieces):
                        hit.append(pieces[k]); k += 1
                if len(hit) == n:
                    for x in hit:
                        x["core"] = ci
                else:
                    missing.append(f"core {ci} {c['pieces']} not found in s{i}")
        en = sp.get("en_fix", {}).get(str(i)) or s["en"]
        out.append({"i": i, "ja": s["ja"], "en": en, "pieces": pieces})
    pack = {k: v for k, v in sp.items() if k not in ("predict", "en_fix", "kana_fix")}
    pack["sentences"] = out
    pack["built"] = S.dt.datetime.now().isoformat(timespec="seconds")
    fn = spec_fn.replace(".spec.json", ".json")
    json.dump(pack, open(fn, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return fn, missing


if __name__ == "__main__":
    fn, missing = build(sys.argv[1])
    print("wrote", fn)
    print(("no prediction for:\n  " + "\n  ".join(missing)) if missing else "every piece has a prediction")
