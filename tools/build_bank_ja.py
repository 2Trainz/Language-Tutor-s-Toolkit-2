"""Builds the Japanese item bank, data/bank/ja/ (CORE.md, PICTURE.md). The probe runner draws from it.

  words.jsonl   one row per word: id, the form people write (kana where the dictionary says the word is usually kana),
                kana, a short gloss, coarse part of speech, frequency rank and band, tags, and up to two short example
                sentences whose other words are all easier than the word itself (so the sentence tests the word).
                For the other direction (meaning -> Japanese): `senses` (every sense's glosses, for judging a meaning
                said back), `cue` (the English that asks for this word: its first sense, less any gloss a MORE common
                word shares), `rivals` (words sharing a first-sense gloss: saying one is another right word, not this
                one) and `pinned` (the cue points to this word: no gloss left, or a more common word still fits, = false)
  pairs.jsonl   minimal pairs: two common words that differ by one sound feature the ear has to catch
  bank.json     bands, counts, sources, when it was built

Sources (all already in data/dict, see tools/build_core_list.py and build_dict.py for where they came from):
  core_list.json  6,000 words ranked by how many YouTube videos they occur in (TUBELEX-JA)
  jmdict.sqlite   JMdict: forms, readings, senses, "usually written using kana alone"
  kanji.sqlite    the Tanaka corpus sentences (ja, en) and the words each contains
  data/bank/ja/tags/*.txt   hand-written tag lists, one word per line (travel.txt: situations on a trip)

Run with the venv python:  tools/build_bank_ja.py
"""
import collections, datetime, json, os, re, sqlite3, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import patches  # noqa: E402  every fix to a source goes through it (CORE.md)

DICT = os.path.join(HERE, "data", "dict")
OUT = os.path.join(HERE, "data", "bank", "ja")
BANDS = [1, 251, 501, 1001, 2001, 4001, 6001]  # band k = ranks BANDS[k-1] .. BANDS[k]-1: each band twice the last
BANDS += [10001]  # band 7 (6,001-10,000): word list v2, 2026-12-13 (10,000 rows)
MAX_SENT = 22      # characters
HARD = 10000       # rank given to a content word outside the list
KANA_ONLY = "word usually written using kana alone"

# adverb first: "adverb" contains "verb", so it was matched as a verb (#121)
POS = (("adverb", "adv"), ("Godan verb", "verb"), ("Ichidan verb", "verb"), ("verb", "verb"), ("adjective (keiyoushi)", "adj_i"),
       ("adjectival nouns", "adj_na"), ("adverb", "adv"), ("noun", "noun"), ("counter", "noun"),
       ("expressions", "expr"), ("conjunction", "other"), ("interjection", "other"), ("pronoun", "noun"))


def wid(form, kana):
    """A word's id: its form AND its reading, so 居る[いる] and 居る[おる] stay two items."""
    return f"w:{form}[{hira(kana)}]"


def band(rank):
    for k in range(1, len(BANDS)):
        if rank < BANDS[k]:
            return k
    return None


def coarse(pos_list):
    s = " | ".join(pos_list)
    if any(p.startswith("noun") for p in pos_list):  # 心配, デート: nouns that also take する stay nouns
        return "noun"
    for key, c in POS:
        if key in s:
            return c
    return "other"


def hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


# ---------------------------------------------------------------- minimal pairs
ROWS = {"a": "あかさたなはまやらわがざだばぱぁゃゎ", "i": "いきしちにひみりぎじぢびぴぃ", "u": "うくすつぬふむゆるぐずづぶぷぅゅ",
        "e": "えけせてねへめれげぜでべぺぇ", "o": "おこそとのほもよろをごぞどぼぽぉょ"}
VOWEL = {c: v for v, cs in ROWS.items() for c in cs}
EXTEND = {"a": "あ", "i": "い", "u": "う", "e": "えい", "o": "おう"}
VOICE = dict(zip("かきくけこさしすせそたちつてとはひふへほ", "がぎぐげござじずぜぞだぢづでどばびぶべぼ"))
VOICE.update({v: k for k, v in VOICE.items()})
VOICE.update(dict(zip("ぱぴぷぺぽ", "ばびぶべぼ")))
SMALL = dict(zip("ゃゅょ", "やゆよ"))


def variants(k):
    """-> [(feature, the word with that feature taken away or changed)]"""
    out = []
    for i in range(1, len(k)):
        prev = VOWEL.get(k[i - 1])
        if prev and (k[i] == "ー" or k[i] in EXTEND[prev]):
            out.append(("long vowel", k[:i] + k[i + 1:]))
    for i, c in enumerate(k):
        if c == "っ" and 0 < i < len(k) - 1:
            out.append(("small tsu", k[:i] + k[i + 1:]))
        if c in SMALL:
            out.append(("small ya/yu/yo", k[:i] + SMALL[c] + k[i + 1:]))
        if c in VOICE and not ("ぱ" <= c <= "ぽ" and VOICE[c] in "ばびぶべぼ" and False):
            out.append(("voicing", k[:i] + VOICE[c] + k[i + 1:]))
        if c == "ん" and i > 0:
            out.append(("n", k[:i] + k[i + 1:]))
    return out


def gnorm(g):
    """A gloss compared with another: lower case, no (notes), no leading "to "."""
    g = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", "", g.lower())).strip(" .;")
    return g[3:] if g.startswith("to ") else g


def cues(words, jfix):
    """The English that asks for each word, meaning -> Japanese. Asked "you", a learner may rightly say あなた or お前:
    a miss on one says nothing. So a word's cue is its first sense less every gloss a more common word shares (考える
    loses "to think", which 思う has, and keeps "to ponder; to contemplate"); what is left must not fit a more common
    word. Words sharing a gloss are its rivals: said instead, they are another right word. Same-sounding words are not
    rivals (the ear can't tell them apart)."""
    rk = lambda w: w.get("rank") or 99999
    # the cue shows the part of speech: a verb is no rival to a noun (経験 'experience' vs 感ずる 'to experience')
    kind = lambda w: {"adj_na": "noun"}.get(w["pos"], w["pos"])
    idx = collections.defaultdict(list)
    for w in words:
        if w.get("probe", True):
            for g in w["sense1"]:
                if gnorm(g):
                    idx[gnorm(g)].append(w)
    for w in words:
        others = lambda g: [o for o in idx[gnorm(g)] if o is not w and o["kana"] != w["kana"] and kind(o) == kind(w)]
        keep = [g for g in w["sense1"] if gnorm(g) and not any(rk(o) < rk(w) for o in others(g))]
        rivals = {o["id"]: o for g in w["sense1"] for o in others(g)}
        cue = ""
        for g in keep[:6]:
            if len(cue) + len(g) > 90:
                break
            cue += ("; " if cue else "") + g
        cue = jfix.item(w["id"], "cue", cue)
        w["cue"] = cue
        w["rivals"] = [{"id": o["id"], "show": o["show"], "kana": o["kana"], "rank": o.get("rank")}
                       for o in sorted(rivals.values(), key=rk)[:12]]
        w["pinned"] = bool(cue) and jfix.item(w["id"], "pinned", True) is not False


def main():
    core = json.load(open(os.path.join(DICT, "core_list.json"), encoding="utf-8"))
    jm = sqlite3.connect(os.path.join(DICT, "jmdict.sqlite"))
    kj = sqlite3.connect(os.path.join(DICT, "kanji.sqlite"))
    rank_of = {}
    for r in core:
        rank_of.setdefault(r["ja"], r["rank"])

    fix = patches.Applier("core_list", os.path.join(DICT, "core_list.json"))
    jfix = patches.Applier("jmdict", os.path.join(DICT, "jmdict.sqlite"))
    tfix = patches.Applier("tanaka", os.path.join(DICT, "kanji.sqlite"))
    readings_of = {}  # word id -> every reading of its own dictionary entry (わたし and わたくし are one word)
    words = []
    for r in core:
        ent = None
        for (i,) in jm.execute("select id from form where form=?", (r["ja"],)):
            e = jm.execute("select kanji, kana, senses, common from entry where id=?", (i,)).fetchone()
            if r["kana"] in json.loads(e[1]) or hira(r["kana"]) in [hira(x) for x in json.loads(e[1])]:
                if ent is None or (e[3] and not ent[3]):
                    ent = e
        senses = json.loads(ent[2]) if ent else []
        s0 = senses[0] if senses else {"pos": [], "gloss": r["en"].split("; "), "misc": []}
        show = r["ja"]
        if KANA_ONLY in s0.get("misc", []) and re.search(r"[一-鿿々]", r["ja"]) and fix.rule("show_kana_when_usually_kana"):
            show = r["kana"]  # patch core_list-r1: the list keys by lemma spelling (成る); people write なる
        show = fix.item(wid(r["ja"], r["kana"]), "show", show)
        gloss = jfix.item(wid(r["ja"], r["kana"]), "gloss", "; ".join(s0["gloss"][:2]))
        readings_of[wid(r["ja"], r["kana"])] = {hira(x) for x in json.loads(ent[1])} if ent else {hira(r["kana"])}
        words.append({"id": wid(r["ja"], r["kana"]), "ja": r["ja"], "show": show, "kana": hira(r["kana"]),
                      "gloss": gloss[:60], "en": r["en"], "pos": coarse(s0["pos"]), "rank": r["rank"],
                      "band": band(r["rank"]), "tags": [], "sents": [],
                      "sense1": list(s0["gloss"]), "senses": ["; ".join(x["gloss"][:5]) for x in senses[:6]] or [r["en"]]})
        if len(hira(r["kana"])) < 2 and fix.rule("one_kana_rank_unreliable"):
            words[-1].update(probe=False, skip="core_list-r2")  # stays in the bank; left out of probes and the curve

    # example sentences: short, with every other content word easier than the target, and the target read as this
    # word in that sentence. The corpus indexes sentences by spelling only, so 分 (ぶん, part) was given 9時15分 (ふん).
    import fugashi
    tagger = fugashi.Tagger()

    STOP = {"to", "a", "an", "the", "of", "one", "be", "in", "on", "for", "with", "by", "at", "or", "and", "as", "is",
            "one's", "someone", "something", "etc", "e.g", "esp", "from", "into", "up", "out", "not", "being", "very"}
    gtoks = lambda s: {x for x in re.findall(r"[a-z']+", (s or "").lower()) if x not in STOP and len(x) > 1}

    def meanings(form, reading):
        """Gloss words of every dictionary entry spelled `form` that has `reading`."""
        out = set()
        for (i,) in jm.execute("select id from form where form=?", (form,)):
            kana, senses = jm.execute("select kana, senses from entry where id=?", (i,)).fetchone()
            if reading in {hira(x) for x in json.loads(kana)}:
                out |= {g for s in json.loads(senses) for gl in s["gloss"] for g in gtoks(gl)}
        return out

    def reading_fits(ja, w):
        """False only when the tagger reads the target there as a word with another meaning (分: ふん 'minute', not
        ぶん 'part'). Another reading of the same meaning (私: わたくし for わたし) or no reading found passes: the tagger
        misreads too, and a wrong turn-away only costs an example."""
        hits = [t for t in tagger(ja) if w["ja"] in (t.surface, t.feature.orthBase, (t.feature.lemma or "").split("-")[0])]
        if not hits:
            return True
        own = readings_of.get(w["id"], {w["kana"]})
        mine = gtoks(w["gloss"]) | gtoks(w["en"])
        for t in hits:
            r = {hira(t.feature.lForm or ""), hira(t.feature.kana or "")} - {""}
            if r & own:
                return True
            if any(meanings(w["ja"], x) & mine for x in r):
                return True
        return False

    turned_away = []
    for w in words:
        ids = [i for (i,) in kj.execute("select id from sw where word=? order by n limit 400", (w["ja"],))]
        if not ids:
            continue
        toks = collections.defaultdict(list)
        q = ",".join("?" * len(ids))
        for i, word in kj.execute(f"select id, word from sw where id in ({q})", ids):
            toks[i].append(word)
        cands = []
        for i, ja, en, n in kj.execute(f"select id, ja, en, n from sent where id in ({q})", ids):
            if n > MAX_SENT or n < 4:
                continue
            others = [rank_of.get(t, 0 if (len(t) <= 2 and re.fullmatch(r"[ぁ-ゖ]+", t)) else HARD) for t in toks[i] if t != w["ja"]]
            hardest = max(others) if others else 0
            if hardest <= max(w["rank"], 500) and not re.search(r"[0-9０-９]", ja):  # numbers: their reading is a test of its own
                cands.append((hardest, n, ja, en))
        cands.sort()
        keep = []
        for h, n, ja, en in cands:
            if len(keep) == 2:
                break
            if not reading_fits(ja, w) and tfix.rule("index_has_no_reading"):
                turned_away.append({"word": w["id"], "ja": ja, "read_there": [hira(x.feature.kana or "") for x in tagger(ja)
                                    if w["ja"] in (x.surface, x.feature.orthBase, (x.feature.lemma or "").split("-")[0])]})
                continue  # patch tanaka-r1
            keep.append({"ja": ja, "en": en, "n": n, "hardest": h})
        w["sents"] = keep

    # tags
    tagdir = os.path.join(OUT, "tags")
    by_form = {}
    for w in words:
        for f in (w["ja"], w["show"], w["kana"]):
            by_form.setdefault(f, w)
    extra, missing = [], collections.defaultdict(list)
    for fn in sorted(os.listdir(tagdir)) if os.path.isdir(tagdir) else []:
        tag = fn.rsplit(".", 1)[0]
        for line in open(os.path.join(tagdir, fn), encoding="utf-8-sig"):
            f = line.split("#")[0].strip()
            if not f:
                continue
            w = by_form.get(f)
            if not w:  # not in the 6,000: from the dictionary, unranked (probed under its tag only)
                e = None
                for (i,) in jm.execute("select id from form where form=?", (f,)):
                    e = jm.execute("select kanji, kana, senses, common from entry where id=?", (i,)).fetchone()
                    if e[3]:
                        break
                if not e:
                    missing[tag].append(f)
                    continue
                s0 = json.loads(e[2])[0]
                w = {"id": wid(f, json.loads(e[1])[0]), "ja": f, "show": f, "kana": hira(json.loads(e[1])[0]), "gloss": "; ".join(s0["gloss"][:2])[:60],
                     "en": "; ".join(s0["gloss"][:3]), "pos": coarse(s0["pos"]), "rank": None, "band": None, "tags": [], "sents": [],
                     "sense1": list(s0["gloss"]), "senses": ["; ".join(x["gloss"][:5]) for x in json.loads(e[2])[:6]]}
                extra.append(w)
                by_form[f] = w
            if tag not in w["tags"]:
                w["tags"].append(tag)
    words += extra
    # loanwords: written only in katakana. A learner who knows the source language often knows them at any rank, so
    # they are their own layer: the curve and the picker leave them out unless a brief asks for the tag.
    # A katakana word whose dictionary entry has a kanji spelling is a native word written in katakana (オススメ =
    # お勧め, ヤツ = 奴), not a loan.
    def native(f):
        for (i,) in jm.execute("select id from form where form=?", (f,)):
            if json.loads(jm.execute("select kanji from entry where id=?", (i,)).fetchone()[0] or "[]"):
                return True
        return False
    for w in words:
        if re.fullmatch(r"[ァ-ヺー・]+", w["show"]) and "loan" not in w["tags"] and not native(w["show"]):
            w["tags"].append("loan")
    # a word a patch takes out of probing (a tokenizer piece, a misleading entry): stays in the bank, never probed
    for w in words:
        if fix.item(w["id"], "probe", True) is False:
            w.update(probe=False, skip=w.get("skip") or "item patch")

    cues(words, jfix)

    # minimal pairs, between words of the list
    by_kana = collections.defaultdict(list)
    for w in words:
        if w["rank"]:
            by_kana[w["kana"]].append(w)
    pairs, seen = [], set()
    for w in words:
        if not w["rank"]:
            continue
        for feat, v in variants(w["kana"]):
            for o in by_kana.get(v, []):
                key = (feat, *sorted((w["kana"], o["kana"])))
                if o is w or key in seen or min(len(w["kana"]), len(o["kana"])) < 2:  # ま, ぶ: fragments, not words
                    continue
                seen.add(key)
                pairs.append({"id": "s:" + feat, "feature": feat, "rank": max(w["rank"], o["rank"]),
                              "a": {k: w[k] for k in ("id", "show", "kana", "gloss")},
                              "b": {k: o[k] for k in ("id", "show", "kana", "gloss")}})
    pairs.sort(key=lambda p: p["rank"])

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "words.jsonl"), "w", encoding="utf-8") as f:
        for w in words:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    meta = {"lang": "ja", "built": datetime.datetime.now().isoformat(timespec="seconds"),
            "bands": [{"band": k, "from": BANDS[k - 1], "to": BANDS[k] - 1} for k in range(1, len(BANDS))],
            "words": len(words), "ranked": sum(1 for w in words if w["rank"]),
            "with_sentence": sum(1 for w in words if w["sents"]),
            "tags": dict(collections.Counter(t for w in words for t in w["tags"])), "tag_words_not_found": dict(missing),
            "pairs": dict(collections.Counter(p["feature"] for p in pairs)),
            "sources": ["data/dict/core_list.json (TUBELEX-JA)", "data/dict/jmdict.sqlite (JMdict)",
                        "data/dict/kanji.sqlite (Tanaka corpus)", "data/bank/ja/tags/*.txt (hand-written)"]}
    meta["v"] = 1  # the bank's format: ids are form[reading]
    meta["list"] = {**patches.fingerprint(os.path.join(DICT, "core_list.json")), "rows": len(core),
                    "version": 2 if len(core) > 6000 else 1}  # which word list ranked this bank (the ruler)
    with open(os.path.join(OUT, "sentences_turned_away.jsonl"), "w", encoding="utf-8") as f:  # tanaka-r1's audit list
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in turned_away)
    meta["patches"] = {p["id"]: p["state"] for f in (fix, jfix, tfix) for p in f.finish()["patches"]}
    json.dump(meta, open(os.path.join(OUT, "bank.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    print(patches.report())


if __name__ == "__main__":
    main()
