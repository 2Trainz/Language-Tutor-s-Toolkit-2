"""Checks content/ja/questions.json: the target word is in the question, which frame words fall outside the
commonest 1,000 of the core list (those make a question test more than its target), and the shape: over 14
characters, quotes, のは/こと, a 時/と/ば/たら clause, a て-chain, two predicates, a long より, or the target past the
8th character. Run with the venv python."""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["x"]; sys.path.insert(0, HERE); os.chdir(HERE)
import server as S
S.TAGGER = S.RAW_TAGGER  # #109: the core list is counted from the splitter's unjoined pieces
qs = json.load(open(os.path.join(HERE, "content", "ja", "questions.json"), encoding="utf-8"))["questions"]
rank = {}
for x in json.load(open(S.CORE_LIST, encoding="utf-8")):  # the file, not the server's cached copy
    rank.setdefault(x["ja"], x["rank"])  # sorted by rank: one spelling, two rows (v2) -> the commonest


def place(lemma):
    """The list's rank for a tagger lemma. The list keeps a form JMdict calls common as it is; S.modern_form() re-tags
    a lone kanji out of context (時 -> ジ), so it is only asked when the lemma itself is not in the list (2026-12-11)."""
    return rank.get(lemma) or rank.get(S.modern_form(lemma)) or 99999


MAX_LEN, TARGET_BY = 14, 7
CLAUSE = {"と": "と-clause", "ば": "ば-clause", "ても": "ても-clause", "でも": "でも-clause", "けど": "けど-clause",
          "から": "から-clause", "ので": "ので-clause", "が": "が-clause"}


def shape(text, target):
    """The So: one clause, about 12 characters, plain
    shapes (AはBですか / AはVますか / AでVますか / AにNがありますか), target near the front. Returns what breaks it."""
    out = []
    if len(text) > MAX_LEN:
        out.append(f"long {len(text)}")
    if "「" in text:
        out.append("quote")
    if "のは" in text or "こと" in text:
        out.append("のは/こと")
    ws = list(S.RAW_TAGGER(text))
    preds = 0
    for i, w in enumerate(ws):
        f, nxt = w.feature, ws[i + 1].feature if i + 1 < len(ws) else None
        if (f.lemma or "").split("-")[0] == "時" and w.surface in ("時", "とき"):
            out.append("時-clause")
        if f.pos1 == "助詞" and f.pos2 == "接続助詞":
            if w.surface in ("て", "で"):
                if not (nxt and nxt.pos1 == "動詞" and nxt.pos2 == "非自立可能"):  # ている / てある are one predicate
                    out.append("て-chain")
            else:
                out.append(CLAUSE.get(w.surface, w.surface + "-clause"))
        if f.pos1 == "助動詞" and w.surface in ("たら", "だら"):
            out.append("たら-clause")
        if w.surface == "より" and len(text) > 12:
            out.append("より")
        if f.pos1 in ("動詞", "形容詞") and not (f.pos2 == "非自立可能" and i and ws[i - 1].surface in ("て", "で")):
            preds += 1
    if preds > 1:
        out.append(f"{preds} predicates")
    at = text.find(target)
    if at > TARGET_BY:
        out.append(f"target at {at}")
    return out


bad = 0
for q in qs:
    toks = S.tokens(q["q"])
    tgt, at = S.modern_form(q["target"]), q["q"].find(q["target"])
    pos, lem = 0, []
    for t in toks:
        start = q["q"].find(t["s"], pos)
        pos = start + len(t["s"]) if start >= 0 else pos
        inside = at >= 0 and start >= at and pos <= at + len(q["target"])  # a piece of the target (飛行 in 飛行機)
        lem.append((t["s"], (t.get("lemma") or t["s"]).split("-")[0], inside))
    has = at >= 0 or any(S.modern_form(m) == tgt for _, m, _ in lem) or q["target"][:-1] in q["q"]
    hard = [f"{s}({place(m) if place(m) < 99999 else '-'})" for s, m, inside in lem
            if S.KANJI.search(s) and not inside and S.modern_form(m) != tgt and place(m) > 1000]
    sh = shape(q["q"], q["target"])
    if not has or hard or sh:
        bad += 1
        print(q["id"], q["target"], "MISSING TARGET" if not has else "", "frame:", " ".join(hard), "shape:", " ".join(sh), "|", q["q"])
print(len(qs), "questions,", bad, "flagged")
