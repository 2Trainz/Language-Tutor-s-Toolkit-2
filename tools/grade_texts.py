r"""How much of a text the learner is expected to follow, and a check of that grade against an outside order.

  tools/grade_texts.py [--learner L] [--files draft.txt ...] [--base] [--json out.json]

Load is a rank among everything graded in one run: compare texts within a run, not across runs.

Grades every library text (data/texts/) and every graded reader in texts-src/ (*-tadoku-<level>.txt), whether or not
it is in the library. Then the CHECK: Tadoku's levels (Start < L0 < L1 < ... < L5) are an order made by others, so a
grade that is any good must put the books in that order. It prints the rank correlation and the median grade per
level. --base grades the old way (the Tutor chat's first model, 2026-12-16) for comparison.

Per word token, where a value comes from (each kept, so a wrong one can be found):
  1. function   particles, endings, interjections, prefixes and suffixes (はい, うん, お, さん): carried by the
                sentence, counted as followed. (base: interjections and affixes were scored as rare content words.)
  2. evidence   the record (picture.py): his last result on that word when reading or hearing it for its meaning,
                or the model's estimate. (base: not read at all.)
  3. map        the older record (server.knowledge_map): solid / growing / shaky / unknown.
  4. curve      not met: the share he knows of words that common, fitted on EVERY word he was asked about with a
                known rank (maps and quick questions, corrected for guessing, never rising with rank).
                (base: five bands from the quick questions alone, 8 of them in ranks 1001-5000.)
The word is found in the bank the way tools/text_index.py does it; a word the text writes in kana is matched to the
commonest bank word with that sound (さかな is 魚, not the tagger's 肴; ツル is not 蔓). Names and numbers are left out.

Also per text: the hardest stretch (the lowest grade over any 5 sentences), since a lesson part is that long.
FOUND on its first run (2026-12-16, 22 graded readers): the share of words followed runs BACKWARDS against the levels
(-0.44; the old model -0.63). Low levels lean on concrete, picture-carried nouns that are rare by frequency (frogs,
oden, soba), and higher levels use more common words, just longer sentences and more of them. What follows the levels
is sentence length (+0.86) and new words per sentence (+0.66); "load" averages the two as ranks among the graded texts
(+0.80). So read a text by its load, and the share of words followed only as the share of words followed.
Direction (notes/easy_words_not_common_words.md): easy words are not common words. The bottom of a language is
words with settled, picturable meanings (a frog), so a future signal is how settled or picturable a text's content
words are, kept apart from how hard their FORM is (蛙 is an easy idea in a hard kanji). Not built.
What it does NOT know: pictures (a picture book's nouns are shown, not read), and how far it can be trusted in level
terms: it gives an order. Its numbers become levels only against his own reads of known books.
"""
import argparse, collections, glob, hashlib, json, math, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
import picture  # noqa: E402
import text_index as TI  # noqa: E402

LEVELS = ["Start", "L0", "L1", "L2", "L3", "L4", "L5"]
FUNCTION = {"助詞", "助動詞"}
CARRIED = {"感動詞", "接頭辞", "接尾辞"}
SKIP_POS2 = {"固有名詞", "数詞"}
PART = 5
STATE_P = {"solid": 1.0, "growing": 0.85, "shaky": 0.4, "unknown": 0.0}
RESULT_P = {"got": 0.95, "partial": 0.6, "missed": 0.15}
KANA_ONLY = re.compile(r"^[ぁ-ゖァ-ヺー]+$")


def spearman(xs, ys):
    def rk(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    a, b = rk(xs), rk(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else 0.0


def pav_down(points):
    """[(x, value, weight)] sorted by x -> values made non-increasing in x (pool adjacent violators)."""
    blocks = [[v, w, [i]] for i, (_, v, w) in enumerate(points)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            w = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / w, w, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = [0.0] * len(points)
    for v, _, idx in blocks:
        for k in idx:
            out[k] = v
    return out


class Learner:
    def __init__(self, S, bank, learner=None, base=False):
        self.S, self.bank, self.base = S, bank, base
        self.km = S.knowledge_map()
        self.d = picture.pdir(learner, "ja")
        self.evidence = {}  # item -> p, from the last reading/hearing-for-meaning result or an estimate
        last = {}
        rows = picture._rows(self.d, "evidence.jsonl")
        for e in rows:
            if e.get("skill") in ("read", "hear") and picture.dir_of(e) == "meaning" and e.get("result") in RESULT_P:
                if e["at"] >= last.get(e["item"], ("",))[0]:
                    last[e["item"]] = (e["at"], e["result"])
        self.evidence = {k: RESULT_P[r] for k, (_, r) in last.items()}
        for item, it in picture._load(self.d, "items.json", {}).items():
            ps = [est["p"] for fc, est in (it.get("skills") or {}).items()
                  if est.get("p") is not None and fc.split(".")[0] in ("read", "hear") and not fc.endswith(".form")]
            if ps:
                self.evidence[item] = max(ps)
        self.curve = self._base_curve() if base else self._curve(rows)

    def _curve(self, rows):
        """Share known by rank, from every asked word with a rank: maps (corrected for chance) and quick questions."""
        rank_of = {w["id"]: w.get("rank") for w in self.bank.words}
        pts = []
        for e in rows:
            if e.get("skill") in ("read", "hear") and picture.dir_of(e) == "meaning" and e.get("result") in RESULT_P:
                r = rank_of.get(e["item"])
                if r:
                    ch = float((e.get("clean") or {}).get("chance") or 0)
                    pts.append((r, {"got": 1, "partial": .5, "missed": 0}[e["result"]], ch))
        qrank = {q["id"]: q.get("rank") for q in self.S.questions()}
        for r in self.S.ear_rows():
            rk = qrank.get(r.get("q"))
            if rk:
                v = 1.0 if r.get("right") and not r.get("guessed") else .5 if r.get("right") else 0.0
                pts.append((rk, v, 0.5 if r.get("ans") != "idk" else 0.0))
        pts.sort()
        n = max(1, len(pts) // 25)  # about 25 points a bin
        bins = []
        for i in range(0, len(pts), n):
            b = pts[i:i + n]
            mean = sum(v for _, v, _ in b) / len(b)
            ch = sum(c for _, _, c in b) / len(b)
            bins.append((math.exp(sum(math.log(r) for r, _, _ in b) / len(b)), max(0.0, (mean - ch) / (1 - ch)) if ch < 1 else mean, len(b)))
        vals = pav_down(bins)
        self.curve_points = [(round(x), round(v, 2), w) for (x, _, w), v in zip(bins, vals)]
        return [(x, v) for (x, _, _), v in zip(bins, vals)]

    def _base_curve(self):
        est = self.S.ear_estimate()
        bands = est["bands"]
        vals = pav_down([(i, b["corrected"], max(b["asked"], 1)) for i, b in enumerate(bands)])
        self.curve_points = [(hi, round(v, 2), b["asked"]) for (lo, hi), v, b in zip(self.S.EAR_BANDS, vals, bands)]
        return [((lo + hi) / 2, v) for (lo, hi), v in zip(self.S.EAR_BANDS, vals)]

    def p_curve(self, rank):
        if self.base:
            for (lo, hi), (_, v) in zip(self.S.EAR_BANDS, self.curve):
                if lo < rank <= hi:
                    return v
            return self.curve[-1][1] * 0.5
        c = self.curve
        if rank <= c[0][0]:
            return c[0][1]
        for (x0, v0), (x1, v1) in zip(c, c[1:]):
            if rank <= x1:
                t = (math.log(rank) - math.log(x0)) / (math.log(x1) - math.log(x0))
                return v0 + (v1 - v0) * t
        return c[-1][1] * 0.5 if rank > 2 * c[-1][0] else c[-1][1]

    def word(self, lemma, reading, surface, pos):
        """-> (p, how, bank id or None)"""
        w, how = None, "none"
        if not self.base and KANA_ONLY.match(surface):
            cands = [x for x in self.bank.by_kana.get(TI.hira(reading or surface), []) if x.get("rank")]
            if cands:
                w, how = min(cands, key=TI.rank), "kana-commonest"
        if not w:
            w, how = self.bank.join(lemma, TI.hira(reading), pos)
        if w and not self.base and w["id"] in self.evidence:
            return self.evidence[w["id"]], "evidence", w["id"]
        for k in (lemma, surface, self.S.modern_form(lemma) if lemma else ""):
            if k and k in self.km:
                st = self.S.km_state(self.km[k]["hear"])
                if st:
                    return STATE_P.get(st, .5), "map", w and w["id"]
        if w and w.get("rank"):
            return self.p_curve(w["rank"]), "curve", w["id"]
        return 0.05, "unranked", w and w["id"]


def grade(sents, L, tagger):
    per, how, unk = [], collections.Counter(), {}
    for s in sents:
        got = tot = 0.0
        for m in tagger(s):
            f = m.feature
            if f.pos1 in ("補助記号", "空白") or not m.surface.strip() or f.pos2 in SKIP_POS2 or m.surface.isdigit():
                continue
            tot += 1
            if f.pos1 in FUNCTION or (not L.base and f.pos1 in CARRIED):
                got += 1; how["function"] += 1
                continue
            pos = TI.CONTENT.get(f.pos1, "other")
            lemma = (f.lemma or m.surface).split("-")[0]
            p, h, _ = L.word(lemma, f.lForm or "", m.surface, pos)
            got += p; how[h] += 1
            unk[lemma] = 1 - p
        per.append((got, tot))
    G, T = sum(g for g, _ in per), sum(t for _, t in per)
    worst = min((sum(g for g, _ in per[i:i + PART]) / max(1, sum(t for _, t in per[i:i + PART]))
                 for i in range(0, max(1, len(per) - PART + 1))), default=0)
    n = sum(how.values()) or 1
    chars = sum(len(s) for s in sents) / max(1, len(sents))
    return {"grade": round(G / T, 3) if T else 0, "hardest_part": round(worst, 3), "tokens": int(T),
            "chars_per_sentence": round(chars, 1), "new_words": round(sum(unk.values()), 1),
            "new_per_sentence": round(sum(unk.values()) / max(1, len(sents)), 2),
            "from": {k: round(v / n, 2) for k, v in how.most_common()}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--files", nargs="*", default=[], help="text files to grade too (drafts not in the library); "
                    "lines starting with # are left out")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    import logging
    logging.disable(logging.WARNING)
    import fugashi
    import server as S
    bank, tagger = TI.Bank("ja"), fugashi.Tagger()
    L = Learner(S, bank, a.learner, a.base)
    rows = []
    lib = {}
    for fn in sorted(glob.glob(os.path.join(HERE, "data", "texts", "*.json"))):
        doc = json.load(open(fn, encoding="utf-8"))
        lib[doc["id"]] = doc
        rows.append({"id": doc["id"], "title": doc.get("title", ""), "level": None,
                     **grade([x["ja"] for x in doc.get("sentences") or []], L, tagger)})
    for fn in sorted(glob.glob(os.path.join(HERE, "texts-src", "*-tadoku-*.txt"))):
        lv = re.search(r"-tadoku-(Start|L\d)\.txt$", fn)
        raw = open(fn, encoding="utf-8").read()
        tid = hashlib.sha1(raw.strip().encode()).hexdigest()[:12]
        sents = [x["ja"] for x in lib[tid]["sentences"]] if tid in lib else \
            [s for _, s in S.split_sentences(S.strip_ruby(raw.strip())[0])]
        row = next((r for r in rows if r["id"] == tid), None)
        if row is None:
            row = {"id": tid, "title": os.path.basename(fn)[:-4], **grade(sents, L, tagger)}
            rows.append(row)
        row["level"] = lv.group(1) if lv else None
    for fn in a.files:  # drafts: graded beside the rest, marked, never part of the level check
        raw = "\n".join(x for x in open(fn, encoding="utf-8").read().splitlines() if not x.lstrip().startswith("#"))
        sents = [s for _, s in S.split_sentences(S.strip_ruby(raw.strip())[0])]
        rows.append({"id": "file", "title": "[draft] " + os.path.basename(fn)[:-4], "level": None, **grade(sents, L, tagger)})
    for r in rows:  # load: sentence length and new words per sentence, each as a rank among these texts, averaged
        r["load"] = 0.0
    for k in ("chars_per_sentence", "new_per_sentence"):
        order = sorted(rows, key=lambda r: r[k])
        for i, r in enumerate(order):
            r["load"] += i / max(1, len(order) - 1) / 2
    for r in rows:
        r["load"] = round(r["load"], 2)
    lev = [r for r in rows if r["level"]]
    lvl = [LEVELS.index(r["level"]) for r in lev]
    rho = spearman(lvl, [-r["grade"] for r in lev])
    feats = {k: round(spearman(lvl, [r[k] for r in lev]), 2) for k in ("load", "chars_per_sentence", "new_per_sentence", "new_words")}
    by = collections.defaultdict(list)
    for r in lev:
        by[r["level"]].append(r["grade"])
    med = {k: sorted(v)[len(v) // 2] for k, v in by.items()}
    out = {"model": "base" if a.base else "v2", "curve": L.curve_points, "check": {
        "rank_correlation_with_tadoku_levels": round(rho, 2), "books": len(lev), "features": feats,
        "median_by_level": {k: (round(med[k], 3), len(by[k])) for k in LEVELS if k in med}}, "rows": rows}
    print(f"model {out['model']}: curve (rank, share known, points) {L.curve_points}")
    print(f"CHECK against Tadoku's levels ({len(lev)} books), rank correlation (1.00 = same order as the levels):")
    print(f"  share of words followed (higher = easier): {rho:+.2f}")
    for k, v in feats.items():
        print(f"  {k} (higher = harder): {v:+.2f}")
    for k in LEVELS:
        if k in med:
            print(f"  {k:5s} median {med[k]:.0%}  ({len(by[k])} books)")
    for r in sorted(rows, key=lambda r: r["load"]):
        print(f"{r['grade']:5.0%} load {r['load']:.2f} ({r['chars_per_sentence']:4.1f} ch/sent, {r['new_per_sentence']:.2f} new/sent)  {r['level'] or '':5s} {r['title'][:40]}")
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
