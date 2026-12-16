r"""Which texts hold which bank words, and where the learner's open items sit in them (CPU only, reads only).

For every text in data/texts/: its content words joined to the word bank (data/bank/<lang>/words.jsonl), the share of
them in the bank's top 1000 / top 5000, and for each bank word the sentences that hold it. Then, from the learner's
picture: every item whose last result in a facet was not "got" (or whose estimate p < 0.8), with the texts and
sentences where it occurs. That is what lets a lesson be picked by what the picture says is just past reach.

  data/learners/<learner>/<lang>/text_index.json   (not in data/texts/: the server takes every .json there for a text)

The join (each word keeps how it was joined, so a wrong one can be found and fixed):
  1. "spelling": the tagger's lemma is the bank word's written form (離れる -> w:離れる[はなれる]).
  2. "jmdict":   the bank writes the word another way. JMdict must list the tagger's spelling and the tagger's reading as
                 one entry, and the bank word must be that entry written in kana or in one of its spellings
                 (仕舞う -> w:しまう[しまう], 呉れる -> w:くれる[くれる]). A match on the reading alone is a homophone
                 (為る -> 掏る, 目 -> 芽), so it is never taken.
  3. not in the bank: counted per text under "unmatched", most frequent first.
Content words: nouns, verbs, adjectives, adverbs; names and numbers left out.

Usage (the venv python: it has fugashi):
  tools/text_index.py [--learner L --lang ja]       build the index and print one line per text
  tools/text_index.py --item "w:置く[おく]"            where an item occurs (after a build)
"""
import argparse, collections, datetime, json, os, re, sqlite3, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import picture  # noqa: E402  (reading only: pdir, _rows, _load, facet_of)

CONTENT = {"名詞": "noun", "動詞": "verb", "形容詞": "adj_i", "形状詞": "adj_na", "副詞": "adv"}
SKIP_POS2 = {"固有名詞", "数詞"}
KANJI = re.compile(r"[一-鿿々]")
OPEN_P = 0.8  # an estimate below this counts as open


def hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s or "")


def rank(w):
    return (w.get("rank") or 10 ** 8) if w else 10 ** 9


class Bank:
    def __init__(self, lang):
        d = os.path.join(HERE, "data", "bank", lang)
        self.words = [json.loads(x) for x in open(os.path.join(d, "words.jsonl"), encoding="utf-8") if x.strip()]
        self.built = json.load(open(os.path.join(d, "bank.json"), encoding="utf-8")).get("built")
        self.by_ja, self.by_kana = collections.defaultdict(list), collections.defaultdict(list)
        for w in self.words:
            self.by_ja[w["ja"]].append(w)
            self.by_kana[w["kana"]].append(w)
        self.jm = sqlite3.connect(f"file:{os.path.join(HERE, 'data', 'dict', 'jmdict.sqlite')}?mode=ro", uri=True)
        self.cache = {}

    def join(self, lemma, reading, pos):
        """-> (bank word or None, how)"""
        key = (lemma, reading, pos)
        if key not in self.cache:
            self.cache[key] = self._join(lemma, reading, pos)
        return self.cache[key]

    def _join(self, lemma, reading, pos):
        c = self.by_ja.get(lemma, [])
        if c:
            same = [w for w in c if w["kana"] == reading]
            return min(same or c, key=rank), "spelling"
        found = []
        for (eid,) in self.jm.execute("SELECT DISTINCT id FROM form WHERE form = ?", (lemma,)):
            kanji, kana = self.jm.execute("SELECT kanji, kana FROM entry WHERE id = ?", (eid,)).fetchone()
            kanji, kana = json.loads(kanji or "[]"), [hira(k) for k in json.loads(kana or "[]")]
            if reading and reading not in kana:
                continue
            for k in kana:
                # a lemma in kana (どう, こう) only matches a word the bank writes in kana: JMdict files the kana
                # どう under 同 too, which is another word
                found += [w for w in self.by_kana.get(k, []) if w["ja"] == w["kana"] or
                          (KANJI.search(lemma) and w["ja"] in kanji)]
        if found:
            same = [w for w in found if w["pos"] == pos]
            return min(same or found, key=rank), "jmdict"
        return None, "none"


def open_items(d):
    """{facet: {item: why}}: the last result in that facet was not "got", or the estimate's p is under OPEN_P."""
    last = {}
    for e in picture._rows(d, "evidence.jsonl"):  # corrections applied, voided rows gone
        k = (e["item"], picture.facet_of(e))
        if e["at"] >= last.get(k, ("",))[0]:
            last[k] = (e["at"], e.get("result"), e.get("session", ""))
    out = collections.defaultdict(dict)
    for (item, fc), (at, result, session) in last.items():
        if result != "got":
            out[fc][item] = f"last {result} ({session or at[:10]})"
    for item, it in picture._load(d, "items.json", {}).items():
        for fc, est in (it.get("skills") or {}).items():
            if est.get("p") is not None and est["p"] < OPEN_P:
                out[fc][item] = f"estimate p={est['p']} sure={est.get('sure')}"
            elif fc in out and item in out[fc] and est.get("p", 0) >= OPEN_P:
                del out[fc][item]  # the model's estimate outranks a single last result
    return out


def index_text(path, bank, tagger):
    doc = json.load(open(path, encoding="utf-8"))
    where, tok, how = collections.defaultdict(list), collections.Counter(), {}
    unmatched = collections.Counter()
    for k, s in enumerate(doc.get("sentences") or []):
        for m in tagger(s.get("ja", "")):
            f = m.feature
            if f.pos1 not in CONTENT or f.pos2 in SKIP_POS2 or (f.pos1 == "名詞" and f.pos2 == "非自立可能"):
                continue
            lemma = (f.lemma or m.surface).split("-")[0]
            w, method = bank.join(lemma, hira(f.lForm or ""), CONTENT[f.pos1])
            key = w["id"] if w else "?" + lemma
            if not w:
                unmatched[lemma] += 1
            tok[key] += 1
            how[key] = (w, method)
            if not where[key] or where[key][-1] != k:
                where[key].append(k)
    n, ntok = len(how), sum(tok.values()) or 1
    share = lambda cut: round(sum(1 for w, _ in how.values() if rank(w) <= cut) / max(n, 1), 3)
    tshare = lambda cut: round(sum(tok[k] for k, (w, _) in how.items() if rank(w) <= cut) / ntok, 3)
    return {
        "id": doc["id"], "title": doc.get("title", ""), "sentences": len(doc.get("sentences") or []),
        "words": n, "top1000": share(1000), "top5000": share(5000), "in_bank": share(10 ** 8.5),
        "tokens_top1000": tshare(1000), "tokens_top5000": tshare(5000),
        "joined_by_jmdict": sorted({k for k, (w, m) in how.items() if m == "jmdict"}),
        "unmatched": unmatched.most_common(30),
        "items": {k: where[k] for k in sorted(where, key=lambda k: -tok[k]) if not k.startswith("?")},
    }


def build(learner, lang):
    import fugashi  # the venv has it; the system python may not
    d = picture.pdir(learner, lang)  # with no learner given: data/learner.json
    lang = os.path.basename(os.path.dirname(d))
    bank, tagger = Bank(lang), fugashi.Tagger()
    tdir = os.path.join(HERE, "data", "texts")
    texts = [index_text(os.path.join(tdir, f), bank, tagger) for f in sorted(os.listdir(tdir)) if f.endswith(".json")]
    opens = open_items(d)
    targets = {}
    for fc, items in opens.items():
        for item, why in items.items():
            hits = [[t["id"], t["items"][item]] for t in texts if item in t["items"]]
            targets.setdefault(fc, {})[item] = {"why": why, "texts": hits}
    for t in texts:
        t["open_here"] = {fc: sorted(i for i in items if i in t["items"]) for fc, items in opens.items()}
    out = {"built": datetime.datetime.now().isoformat(timespec="seconds"), "bank_built": bank.built,
           "learner_dir": os.path.relpath(d, HERE), "open_rule": f"last result not 'got', or estimate p < {OPEN_P}",
           "texts": texts, "open": targets}
    path = os.path.join(os.path.dirname(d), "text_index.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    return out, path


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--learner"), ap.add_argument("--lang")
    ap.add_argument("--item", help="show where one item occurs (reads the last build)")
    a = ap.parse_args(argv)
    if a.item:
        path = os.path.join(os.path.dirname(picture.pdir(a.learner, a.lang)), "text_index.json")
        idx = json.load(open(path, encoding="utf-8"))
        for t in idx["texts"]:
            if a.item in t["items"]:
                print(f"{t['title']} ({t['id']}): sentences {t['items'][a.item]}")
        for fc, items in idx["open"].items():
            if a.item in items:
                print(f"open in {fc}: {items[a.item]['why']}")
        return
    out, path = build(a.learner, a.lang)
    print(f"{'text':28} {'words':>5} {'top1k':>6} {'top5k':>6} {'bank':>5}  open items here, by facet")
    for t in sorted(out["texts"], key=lambda t: -t["top1000"]):
        here = ", ".join(f"{fc} {len(v)}" for fc, v in sorted(t["open_here"].items()) if v)
        print(f"{t['title'][:26]:28} {t['words']:5d} {t['top1000']:6.0%} {t['top5000']:6.0%} {t['in_bank']:5.0%}  {here}")
    print("open items found in at least one text:",
          ", ".join(f"{fc} {sum(1 for v in it.values() if v['texts'])}/{len(it)}" for fc, it in sorted(out["open"].items())))
    print("written:", os.path.relpath(path, HERE))


if __name__ == "__main__":
    main()
