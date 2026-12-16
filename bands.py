"""Band estimates (CORE.md, PICTURE.md): from a sample of probed words, how much of each frequency band the learner
knows, for one skill under one condition. General: it needs a bank with ranks and the picture's evidence, nothing more.

The curve: p(knows a word of rank r) = 1 / (1 + exp(slope * (ln r - ln edge))). edge = the rank where it is 50/50;
slope = how fast it falls. Every probe informs the whole curve, which is why a few dozen probes can place an edge that
would take thousands item by item. Next to it, the hit rate per band with a range, so a curve that doesn't fit shows.

A multiple-choice answer can be right by luck: an observed hit = known + (1 - known) * chance, chance from the row
(clean.chance; 0 when there was no choice to guess from).
"""
import json, math, os

import picture

ROOT = os.path.dirname(os.path.abspath(__file__))
TRUST_W = {"high": 1.0, "medium": 0.6, "low": 0.3}
PRIOR = (1000.0, 1.6)   # a weak prior, only so 3 answers can't throw the edge to the end of the scale
_BANKS = {}


def bank(lang):
    """-> (words by id, meta). Cached."""
    if lang not in _BANKS:
        d = os.path.join(ROOT, "data", "bank", lang)
        words = {}
        with open(os.path.join(d, "words.jsonl"), encoding="utf-8") as f:
            for line in f:
                w = json.loads(line)
                words[w["id"]] = w
        _BANKS[lang] = (words, json.load(open(os.path.join(d, "bank.json"), encoding="utf-8")))
    return _BANKS[lang]


def p_known(rank, edge, slope):
    return 1 / (1 + math.exp(max(-50, min(50, slope * (math.log(rank) - math.log(edge))))))


def rows_for(evidence, words, skill, ctx, task="recognize", fmt=None, loans=False, session=None, dir="meaning"):
    """(rank, outcome 0-1, chance, weight) for each ranked word probed in this skill, context, task (and format, and
    session, when given). Follow-ups (cond.after) are left out: they were asked because of a miss, so they would skew
    the curve. Loanwords are left out unless asked for: they are known through another language, not by rank."""
    out = []
    for e in evidence:
        w, c = words.get(e["item"]), e.get("cond") or {}
        if (not w or not w.get("rank") or w.get("probe") is False or e["skill"] != skill or c.get("ctx", "isolated") != ctx
                or c.get("task", "recognize") != task or picture.dir_of(e) != dir or c.get("after") or (fmt and c.get("fmt") != fmt)
                or (session and e.get("session") != session) or (not loans and "loan" in w.get("tags", []))):
            continue
        out.append((w["rank"], e["score"], float((e.get("clean") or {}).get("chance", 0) or 0), TRUST_W.get(e.get("trust"), 0.6)))
    return out


def fit(rows, prior=PRIOR):
    """Most likely (edge, slope) on a grid, with a weak prior. -> (edge, slope, lo, hi): lo-hi = the edges within
    2 log-likelihood units of the best, a rough 85% range."""
    edges = [math.exp(x / 20) for x in range(int(20 * math.log(20)), int(20 * math.log(60000)) + 1)]
    slopes = [0.4 * k for k in range(1, 16)]
    best, table = None, {}
    for e in edges:
        for s in slopes:
            ll = -0.5 * ((math.log(e) - math.log(prior[0])) / 2.0) ** 2 - 0.5 * ((s - prior[1]) / 1.5) ** 2
            for r, o, c, w in rows:
                k = p_known(r, e, s)
                p = min(0.999, max(0.001, k + (1 - k) * c))
                ll += w * (o * math.log(p) + (1 - o) * math.log(1 - p))
            table[(e, s)] = ll
            if best is None or ll > best[0]:
                best = (ll, e, s)
    near = [e for (e, s), ll in table.items() if ll >= best[0] - 2]
    return best[1], best[2], min(near), max(near)


def wilson(k, n, z=1.28):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def bands(rows, meta, edge, slope):
    """Per band: probes, hit rate (luck taken out), its range, and what the curve says at the band's middle."""
    out = []
    for b in meta["bands"]:
        rs = [x for x in rows if b["from"] <= x[0] <= b["to"]]
        n = sum(x[3] for x in rs)
        c = sum(x[2] * x[3] for x in rs) / n if n else 0
        hit = sum(x[1] * x[3] for x in rs) / n if n else None
        known = max(0.0, (hit - c) / (1 - c)) if hit is not None and c < 1 else hit
        lo, hi = wilson(sum(x[1] * x[3] for x in rs), n) if n else (None, None)
        mid = math.sqrt(b["from"] * b["to"])
        out.append({"band": b["band"], "ranks": f"{b['from']}-{b['to']}", "n": len(rs), "known": known,
                    "range": (lo, hi), "curve": p_known(mid, edge, slope)})
    return out


def estimate(evidence, lang, skill, ctx="isolated", fmt=None, session=None, task="recognize", dir="meaning"):
    words, meta = bank(lang)
    rows = rows_for(evidence, words, skill, ctx, task=task, fmt=fmt, session=session, dir=dir)
    edge, slope, lo, hi = fit(rows)
    bs = bands(rows, meta, edge, slope)
    off = [b for b in bs if b["n"] >= 6 and b["known"] is not None and abs(b["known"] - b["curve"]) > 0.3]
    return {"skill": skill, "ctx": ctx, "probes": len(rows), "edge": round(edge), "edge_range": (round(lo), round(hi)),
            "slope": round(slope, 1), "bands": bs, "off_curve": [b["band"] for b in off]}


def main():
    import argparse, sys
    sys.path.insert(0, ROOT)
    import picture
    ap = argparse.ArgumentParser(description="Band estimates from the picture's evidence")
    ap.add_argument("--learner"), ap.add_argument("--lang"), ap.add_argument("--skill", default="hear")
    ap.add_argument("--ctx", default="isolated"), ap.add_argument("--dry", action="store_true")
    A = ap.parse_args()
    d = picture.pdir(A.learner, A.lang, dry=A.dry)
    lang = A.lang or os.path.basename(os.path.dirname(d))
    r = estimate(picture._rows(d, "evidence.jsonl"), lang, A.skill, A.ctx)
    print(f"{r['skill']} ({r['ctx']}): {r['probes']} probes · edge ~rank {r['edge']} (range {r['edge_range'][0]}-{r['edge_range'][1]}) · slope {r['slope']}")
    for b in r["bands"]:
        k = "-" if b["known"] is None else f"{b['known']:.0%}"
        rg = "" if b["range"][0] is None else f" ({b['range'][0]:.0%}-{b['range'][1]:.0%} before luck)"
        print(f"  band {b['band']} ({b['ranks']}): {b['n']:3d} probes · known {k}{rg} · curve {b['curve']:.0%}")
    if r["off_curve"]:
        print(f"  OFF THE CURVE: bands {r['off_curve']}: knowledge doesn't follow frequency here (a pattern to look at)")


if __name__ == "__main__":
    main()
