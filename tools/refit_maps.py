"""Refit a learner's maps on a new word bank (a new ruler), side by side with the old one (ROADMAP, structural review 2).

A change of word list moves ranks, and every edge ("recognized around rank 350") is a rank. So a list change is a dated
event: each map's curve is fitted again on the new ranks, next to its figures on the old ranks, and both are kept.
A second table asks which ruler predicts better: each map's answers predicted from the curve of the maps before it
(rank only), Brier on the old ranks and on the new, against guessing the earlier hit rate. General: any learner, any bank.

Run:  python -X utf8 tools/refit_maps.py --old data/bank/_versions/ja-list1 --label list2 [--learner main] [--lang ja]
Writes data/learners/<learner>/<lang>/refit/<date>-<label>.json and .md
"""
import argparse, datetime, json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import bands, picture  # noqa: E402

MIN_FIT, MIN_PRIOR = 8, 15   # answers needed to fit one map's curve; earlier answers needed to predict the next map


def load_bank(path):
    words = {}
    with open(os.path.join(path, "words.jsonl"), encoding="utf-8") as f:
        for line in f:
            w = json.loads(line)
            words[w["id"]] = w
    return words, json.load(open(os.path.join(path, "bank.json"), encoding="utf-8"))


def conds(ev):
    """(skill, task, dir, ctx) present in the evidence, in first-seen order."""
    out = []
    for e in ev:
        c = e.get("cond") or {}
        k = (e["skill"], c.get("task", "recognize"), picture.dir_of(e), c.get("ctx", "isolated"))
        if k not in out:
            out.append(k)
    return out


def fit(rows):
    if len(rows) < MIN_FIT:
        return None
    e, s, lo, hi = bands.fit(rows)
    return {"n": len(rows), "edge": round(e), "range": [round(lo), round(hi)], "slope": round(s, 1)}


def brier(prior, test):
    """Fit on prior rows, predict test rows (a right answer by luck counts as right): Brier of the curve and of the
    prior hit rate."""
    e, s, _, _ = bands.fit(prior)
    rate = sum(o for _, o, _, _ in prior) / len(prior)
    pc = [(bands.p_known(r, e, s) + (1 - bands.p_known(r, e, s)) * ch, o) for r, o, ch, _ in test]
    return (round(sum((p - o) ** 2 for p, o in pc) / len(pc), 3), round(sum((rate - o) ** 2 for _, o, _, _ in test) / len(test), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True), ap.add_argument("--label", required=True)
    ap.add_argument("--learner"), ap.add_argument("--lang", default="ja")
    A = ap.parse_args()
    d = picture.pdir(A.learner, A.lang)
    ev = picture._rows(d, "evidence.jsonl")
    old_w, old_m = load_bank(os.path.join(HERE, A.old) if not os.path.isabs(A.old) else A.old)
    new_w, new_m = bands.bank(A.lang)
    sessions = []
    for e in ev:
        if e.get("session") and e["session"] not in sessions:
            sessions.append(e["session"])
    side, pred = [], []
    for sk, task, dr, ctx in conds(ev):
        rf = lambda words, s=None: bands.rows_for(ev, words, sk, ctx, task=task, session=s, dir=dr)  # noqa: E731
        for s in sessions + [None]:
            o, n = fit(rf(old_w, s)), fit(rf(new_w, s))
            if o or n:
                side.append({"session": s or "all maps", "skill": sk, "task": task, "dir": dr, "ctx": ctx, "old": o, "new": n})
        for i, s in enumerate(sessions):
            row = {"session": s, "skill": sk, "task": task, "dir": dr, "ctx": ctx}
            for name, words in (("old", old_w), ("new", new_w)):
                prior = [r for p in sessions[:i] for r in rf(words, p)]
                test = rf(words, s)
                if len(prior) >= MIN_PRIOR and test:
                    row[name], row["constant"] = brier(prior, test)
                    row["n"] = len(test)
            if "old" in row or "new" in row:
                pred.append(row)
    out = {"made": datetime.datetime.now().isoformat(timespec="seconds"), "label": A.label,
           "old_bank": {"path": A.old, "built": old_m.get("built"), "list": old_m.get("list") or {"version": 1}},
           "new_bank": {"built": new_m.get("built"), "list": new_m.get("list")},
           "note": "follow-ups (cond.after) and unranked or unprobed words are left out, as in bands.rows_for",
           "side_by_side": side, "predict_next_map": pred}
    od = os.path.join(d, "..", "refit") if os.path.basename(d) == "picture" else os.path.join(d, "refit")
    od = os.path.normpath(od)
    os.makedirs(od, exist_ok=True)
    stem = os.path.join(od, f"{datetime.date.today().isoformat()}-{A.label}")
    json.dump(out, open(stem + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f = lambda x: "-" if not x else f"{x['edge']} ({x['range'][0]}-{x['range'][1]}), n {x['n']}"  # noqa: E731
    md = [f"# Refit on a new ruler: {A.label} ({out['made'][:10]})", "",
          f"Old bank built {old_m.get('built')} (list v{(old_m.get('list') or {}).get('version', 1)}); "
          f"new bank built {new_m.get('built')} (list v{(new_m.get('list') or {}).get('version', '?')}). "
          "Edge = the rank where the curve says 50/50, with its rough 85% range.", "",
          "## Each map, old ranks and new", "", "| map | skill | task | dir | ctx | edge, old ranks | edge, new ranks |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r['session']} | {r['skill']} | {r['task']} | {r['dir']} | {r['ctx']} | {f(r['old'])} | {f(r['new'])} |" for r in side]
    md += ["", "## Which ruler predicts the next map (Brier: 0 perfect; lower is better)", "",
           "Each map predicted from the curve of the maps before it, rank only. 'constant' = guessing the earlier hit rate.", "",
           "| map | skill | task | dir | ctx | n | old ranks | new ranks | constant |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['session']} | {r['skill']} | {r['task']} | {r['dir']} | {r['ctx']} | {r.get('n', '')} | {r.get('old', '-')} | {r.get('new', '-')} | {r.get('constant', '-')} |" for r in pred]
    open(stem + ".md", "w", encoding="utf-8", newline="\n").write("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote", stem + ".json /.md")


if __name__ == "__main__":
    main()
