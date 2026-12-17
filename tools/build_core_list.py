"""Writes data/dict/core_list.v3.json, the ranked word list the Quick questions bands and the word bank are cut from.
Rows: ja, kana, en, n, rank, rank_basis. The id other tools build from a row is w:<ja>[<kana in hiragana>].

Sources (both downloaded 2026-12-11):
  TUBELEX-JA (Nohejl et al., COLING 2025): word counts from the Japanese subtitles of ~100k YouTube videos, split with
    unidic-lite (the tutor's tagger). BSD-3-Clause. https://github.com/naist-nlp/tubelex
      data/dict/src/tubelex/tubelex-ja-lemma-pos.tsv.xz  counts per UniDic lemma (為る, 居る): the ranking
      data/dict/src/tubelex/tubelex-ja-base-pos.tsv.xz   counts per written form (する, いい, 帰る): spellings, readings
  wordfreq (Speer, 2021, frozen): Japanese from subtitles, Twitter, Reddit, web, Wikipedia, split with MeCab/IPAdic,
    which keeps most compounds whole. Data CC BY-SA 4.0; contains OpenSubtitles 2018 data. https://github.com/rspeer/wordfreq
      data/dict/src/wordfreq/large_ja.msgpack.gz         used ONLY for compounds UniDic splits (飛行機 = 飛行+機, お金)
  The Tanaka corpus (data/dict/kanji.sqlite): which reading a one-kanji word has in running text, and a placement for
    the few must-have words no source counts whole (私たち).

How it ranks (rank_basis says which way a row got its place):
  tubelex            in how many videos the word occurs (contextual diversity, as SUBTLEX; damps gaming too)
  compound_estimate  a compound gets the place of single words as frequent in wordfreq (nouns, inflecting words apart)
  spelling_split     UniDic files two dictionary words under one lemma (帰る inside 返る): the count is shared out by
                     how often each is written (base-form file)
  reading_split      a one-kanji lemma counts every reading together (他: ほか and た; 年: ねん and とし): the count is
                     shared out by the readings' shares in the Tanaka sentences, tagged with the same tagger
  counter_use        as above, but the reading is mostly after a number (年 ねん, 歳 さい), or the lemma is a counter
  suffix_merged      目: TUBELEX has it only as a suffix (番目), the eye's count is inside
  written_form       the lemma is dropped for its commonest use (勝ち: mostly 〜がち; じゃあ: under the particle で), but
                     the base-form file has this written form as a word of its own: placed by that form's videos
  tanaka_estimate    a must-have word no source counts whole, placed by its Tanaka count against the tubelex rows
Rows that existed before keep their id (ja + kana) and only move in rank: a learner's evidence is keyed by id.
A new row takes the spelling people write (the commonest base form): する, また, 帰る, 見つける. An old row is respelled
the same way when it is the same JMdict word, written 3x as often, and no evidence uses its id (見付ける -> 見つける);
a ずる verb becomes its じる form (感ずる -> 感じる: UniDic files every 感じ- form under 感ずる, so no count can split them).

Left out, each listed with a reason in data/dict/core_list.v2.excluded.tsv: particles, auxiliaries, grammar stems
(そう "looks like"), symbols, prefixes, suffixes but counters and 目, proper nouns but countries, fillers, 1-2 kana
interjections (はい, うん), onomatopoeic fragments (ぱっ), 1-2 kana forms JMdict doesn't call common (ぽん), one-kana
"words" that are mostly written in kana, i.e. tokenizer pieces (櫓 from ろ), the hand-read FRAGMENTS (然 from さ, 出
from で), and a reading that keeps
no share after a reading split. tools/core_list_must.txt is checked: the build fails on a must-have word that is
neither in the list nor excluded with a reason. data/dict/core_list.v3.changes.tsv: every id, v1 -> new rank, why;
core_list.v3.diff_from_live.tsv: the step from the list the tutor uses (core_list.json).

History: 2026-12-11 first spoken-frequency list (core_list.json, 6,000 rows; the Tanaka list before it is
core_list.tanaka.json). 2026-12-13 v2 (10,000 rows): a 1-2 kana filter had dropped この, する, もう and ~200 more;
re-keying through modern_form() had put する inside 成る and いきなり inside 劫; one-kanji readings were guessed.
2026-12-16 v3 (built; the tutor still uses v2): written forms of dropped lemmas (じゃあ 142, 臭い,
勝ち, 振り, 兼ねる, 河原); 割り folded into 割. Not caught: ふう "way", counted inside 風[かぜ] (a reading the split
leaves alone because かぜ is the majority).
Run with the venv python:  tools/build_core_list.py   (writes the v3 files only; core_list.json is not touched)
"""
import collections, gzip, json, lzma, os, re, sqlite3, statistics, struct, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["x"]; sys.path.insert(0, HERE); os.chdir(HERE)
import server as S

SRC = os.path.join(HERE, "data", "dict", "src")
DICT = os.path.join(HERE, "data", "dict")
OLD = os.path.join(DICT, "core_list.v1.json")          # v1: the ids and kana every later list keeps; never written here
LIVE = os.path.join(DICT, "core_list.json")            # the list the tutor uses now (v2): the new list is diffed against it
OUT = os.path.join(DICT, "core_list.v3.json")
EXCL = os.path.join(DICT, "core_list.v3.excluded.tsv")
CHG = os.path.join(DICT, "core_list.v3.changes.tsv")   # against v1, as v2's was
DIFF = os.path.join(DICT, "core_list.v3.diff_from_live.tsv")
RESCUE_FROM = {"suffix", "particle_or_auxiliary", "interjection", "proper_noun", "symbol", "prefix"}
MUST = os.path.join(HERE, "tools", "core_list_must.txt")
EVID = os.path.join(HERE, "data", "learners", "main", "ja", "picture", "evidence.jsonl")  # read only
N = 10000
MIN_VIDEOS = 30
LIST_EXCLUDED_FROM = 300   # videos: lemmas left out below this aren't written to excluded.tsv (noise)
SPLIT_SHARE = 0.15         # a second dictionary word under one lemma needs this share of the written forms
READ_MIN = 20              # Tanaka sentences needed to place a must-have word
READ_SPLIT_MIN = 50        # Tanaka uses needed before a one-kanji word's readings are shared out (羽: 39, all わ)
TUBE_TOKENS = 165937400    # the [TOTAL] row of the lemma file
SUFFIX_KEEP = {"目"}
# One-kana rows read by hand (2026-12-13): not words people say alone; the tagger made them from a kana or a piece of
# a longer word. Real one-kana words written in kana stay (手 気 子 木 火 血 歯 字 絵 毛 背 葉 湯 矢 蚊 戸 胃 芽).
FRAGMENTS = {"然": "さ", "出": "で", "見": "み", "自": "じ", "意": "い", "可": "か", "知": "ち", "寝": "ね",
             "加": "か", "義": "ぎ", "負": "ふ", "褻": "け", "だ": "だ", "ほ": "ほ"}
KANJI = re.compile(r"[一-鿿々]")
KATA = re.compile(r"[ァ-ヺー]+")
SHORT_KANA = re.compile(r"[ぁ-ゟ]{1,2}")
hira = S.hira


def tube(name):
    with lzma.open(os.path.join(SRC, "tubelex", name), "rt", encoding="utf-8") as f:
        head = next(f).rstrip("\n").split("\t")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] != "[TOTAL]":
                yield dict(zip(head, p))


def drop_reason(r):
    """Why a TUBELEX row is not a word for the list, or None. Its pos is the lemma's commonest use."""
    pos, w = r["pos"], r["word"]
    lem, top = w.split("-")[0], pos.split("-")[0]
    if w[:1] in ("[", "<"):
        return "markup"
    if "助動詞語幹" in pos:
        return "grammar_stem"        # そう-様態 "looks like", そう-伝聞 "I hear": grammar, not words
    if top in ("助詞", "助動詞"):
        return "particle_or_auxiliary"
    if top in ("記号", "補助記号", "空白", "UNK", "NUM"):
        return "symbol"
    if top == "接頭辞":
        return "prefix"
    if pos == "感動詞-フィラー":
        return "filler"
    if top == "感動詞" and re.fullmatch(r"[ぁ-ゟァ-ヺー]{1,2}", lem):
        return "interjection"        # はい, うん, ああ, えっ: not tested by meaning
    if top == "接尾辞" and not pos.endswith("助数詞") and lem not in SUFFIX_KEEP:
        return "suffix"              # 的, 性, 達: counted mostly as -的, -性
    if "固有名詞" in pos and not pos.endswith("国"):
        return "proper_noun"
    if top == "副詞" and re.fullmatch(r"[ぁ-ゟァ-ヺ]{1,3}っ", lem):
        return "onomatopoeia_fragment"   # ぱっ, すっ, ぐっ
    return None


def keep(r):
    return drop_reason(r) is None


def unpack(b, i=0):
    """Just enough msgpack for wordfreq's file: arrays, maps, strings, small ints."""
    t = b[i]
    if t <= 0x7f:
        return t, i + 1
    if 0x80 <= t <= 0x8f or t in (0xde, 0xdf):
        n, i = (t & 0x0f, i + 1) if t <= 0x8f else ((struct.unpack(">H", b[i + 1:i + 3])[0], i + 3) if t == 0xde else (struct.unpack(">I", b[i + 1:i + 5])[0], i + 5))
        d = {}
        for _ in range(n):
            k, i = unpack(b, i); v, i = unpack(b, i); d[k] = v
        return d, i
    if 0x90 <= t <= 0x9f or t in (0xdc, 0xdd):
        n, i = (t & 0x0f, i + 1) if t <= 0x9f else ((struct.unpack(">H", b[i + 1:i + 3])[0], i + 3) if t == 0xdc else (struct.unpack(">I", b[i + 1:i + 5])[0], i + 5))
        out = []
        for _ in range(n):
            v, i = unpack(b, i); out.append(v)
        return out, i
    if 0xa0 <= t <= 0xbf or t in (0xd9, 0xda, 0xdb):
        if t <= 0xbf:
            n, i = t & 0x1f, i + 1
        else:
            w = {0xd9: 1, 0xda: 2, 0xdb: 4}[t]
            n, i = int.from_bytes(b[i + 1:i + 1 + w], "big"), i + 1 + w
        return b[i:i + n].decode("utf-8"), i + n
    if t == 0xcc:
        return b[i + 1], i + 2
    if t == 0xcd:
        return struct.unpack(">H", b[i + 1:i + 3])[0], i + 3
    raise ValueError(f"msgpack type {t:#x} at {i}")


def wordfreq():
    """word -> centibels below 1 (frequency = 10 ** (-cB / 100))."""
    data, _ = unpack(gzip.open(os.path.join(SRC, "wordfreq", "large_ja.msgpack.gz")).read())
    assert data[0].get("format") == "cB", data[0]
    return {w: cb for cb, words in enumerate(data[1:]) for w in words}


_common = {}


def common(w):
    if w not in _common:
        _common[w] = S._dict().execute("SELECT 1 FROM form WHERE form=? AND common=1", (w,)).fetchone() is not None
    return _common[w]


def in_dict(w):
    return S._dict().execute("SELECT 1 FROM form WHERE form=?", (w,)).fetchone() is not None


def readings(w, only_common=False):
    q = "SELECT e.kana FROM form f JOIN entry e ON e.id=f.id WHERE f.form=?" + (" AND e.common=1" if only_common else "")
    return {hira(k) for ek, in S._dict().execute(q, (w,)) for k in json.loads(ek or "[]")}


def entry_of(form, reading=None):
    """The JMdict entry a written form belongs to: one with that reading if given, a common one first."""
    best = None
    for i, ek, c in S._dict().execute("SELECT e.id, e.kana, e.common FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? ORDER BY e.common DESC, e.id", (form,)):
        if reading is None or reading in {hira(k) for k in json.loads(ek or "[]")}:
            return i
        best = best or i
    return best


def kana_entries(k):
    """How many common JMdict words are written or read with this kana."""
    return S._dict().execute("SELECT count(DISTINCT e.id) FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? AND e.common=1", (k,)).fetchone()[0]


def kana_is_listed(k, agg):
    """Is this kana a reading of a word the list has under a kanji key? (ほう: 方; とる: 取る; くま: 熊)"""
    ks = {k, hira(k), "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in hira(k))}
    for kana in ks:
        for (form,) in S._dict().execute("SELECT f.form FROM entry e JOIN form f ON f.id=e.id WHERE instr(e.kana, ?)", ('"' + kana + '"',)):
            if form != k and KANJI.search(form) and form in agg:
                return True
    return False


def key(w):
    """The tutor's key for a dictionary form (v1; still used for compounds). S.modern_form() re-tags its input, and a
    lone kanji out of context comes back as a name or a suffix (時 -> ジ), so a form JMdict calls common is kept."""
    if common(w):
        return w
    m = S.modern_form(w)
    return w if KATA.fullmatch(m) and not KATA.fullmatch(w) else m


def key2(lem, spr):
    """-> (key, how). As key(), but a lemma is not moved onto a word with another reading: modern_form re-tags 為る as
    成る and 行成 (いきなり) as 劫. spr: how the lemma's commonest written form is said. A verb's stem noun stays merged
    with its verb (取り -> 取る, 諦め -> 諦める)."""
    if common(lem):
        return lem, "same"
    m = S.modern_form(lem)
    if m == lem or (KATA.fullmatch(m) and not KATA.fullmatch(lem)):
        return lem, "same"
    rm = readings(m)
    if not rm:
        return m, "respelled"
    if spr is None:  # no everyday written form seen apart from the lemma itself (彼の: subtitles write あの, tagged alone a filler)
        rl = readings(lem)
        return (m, "respelled") if not rl or rl & rm else (lem, "kept_apart")
    if spr in rm or (entry_of(lem) is not None and entry_of(lem) == entry_of(m)):
        return m, "respelled"   # 矢張り -> やはり: one dictionary word, said やっぱり or やはり
    if len(spr) >= 2 and any(r.startswith(spr[:-1]) and abs(len(r) - len(spr)) <= 1 for r in rm):
        return m, "stem_merged"
    return lem, "kept_apart"


def said(w):
    if w in S.EAR_SAY:
        return S.EAR_SAY[w]
    if len(w) == 1 and KANJI.match(w):  # a lone kanji is tagged as a suffix or a name (時 -> じ): read it after その,
        t = S.tokens("その" + w)       # and keep that only if a common JMdict entry has it (階: かい, not きざはし)
        r = t[1].get("r") if len(t) == 2 and t[1]["s"] == w else ""
        ks = [json.loads(k or "[]") for k, in S._dict().execute(
            "SELECT e.kana FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? AND e.common=1 ORDER BY e.id", (w,))]
        if r and any(S.hira(r) == S.hira(x) for k in ks for x in k):
            return r
        if ks and ks[0]:
            return S.hira(ks[0][0])
    ts = S.tokens(w)
    return "".join(S.EAR_SAY.get(x["s"], x.get("r") or S.hira(x["s"])) for x in ts) if ts else w


def reading(m, kana):
    """The tagger reads a word alone, out of context (日曜日 -> にちようひ, 達 -> とおる): when JMdict does not list that
    reading for the word, its own first reading is used."""
    ks = [S.hira(k) for ek, in S._dict().execute("SELECT e.kana FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? ORDER BY e.common DESC", (m,))
          for k in json.loads(ek or "[]")]
    return kana if not ks or S.hira(kana) in ks or KATA.fullmatch(m) else ks[0]


def gloss(m, kana):
    en = ""
    for ek, sens in S._dict().execute("SELECT e.kana, e.senses FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? ORDER BY e.common DESC, e.id", (m,)):
        match = S.hira(kana) in [S.hira(x) for x in json.loads(ek or "[]")]
        if match or not en:
            try:
                en = "; ".join(json.loads(sens)[0]["gloss"][:3])
            except Exception:  # noqa: BLE001
                pass
            if match:
                break
    return en


def infl(pos):
    return pos.startswith(("動詞", "形容詞"))


def wid(ja, kana):
    return f"w:{ja}[{hira(kana)}]"


def tanaka_readings(words):
    """For one-kanji lemmas: lemma -> Counter(reading), and Counter(reading) of uses right after a number."""
    kj = sqlite3.connect(os.path.join(DICT, "kanji.sqlite"))
    cnt, after_num = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for (ja,) in kj.execute("SELECT ja FROM sent"):
        prev = None
        for t in S.RAW_TAGGER(ja):
            lem = (t.feature.lemma or "").split("-")[0]
            if lem in words:
                r = hira(t.feature.lForm or "")
                cnt[lem][r] += 1
                if prev is not None and (prev.feature.pos2 == "数詞" or re.fullmatch(r"[0-9０-９]+", prev.surface)):
                    after_num[lem][r] += 1
            prev = t
    return cnt, after_num


def tanaka_count(w, kj):
    return kj.execute("SELECT count(*) FROM sw WHERE word=?", (w,)).fetchone()[0]


def main():
    old = json.load(open(OLD, encoding="utf-8"))
    old_rank = {wid(r["ja"], r["kana"]): r["rank"] for r in old}
    old_by_ja = {r["ja"]: r for r in old}
    evid = set()
    if os.path.exists(EVID):
        for line in open(EVID, encoding="utf-8"):
            try:
                evid.add(json.loads(line)["item"])
            except (ValueError, KeyError):
                pass
    excluded, notes = [], collections.defaultdict(set)   # notes: key -> causes

    # 0. written forms per UniDic lemma (する under 為る, 帰る under 返る), by videos
    lspell = collections.defaultdict(collections.Counter)
    lforms = collections.defaultdict(list)   # lemma -> (form, videos, count, pos): each written form's own use
    base_v = collections.Counter()   # every written form, also those the tagger splits (十分 -> 十 + 分)
    for r in tube("tubelex-ja-base-pos.tsv.xz"):
        base_v[r["word"]] += int(r["videos"])
        if int(r["videos"]) >= MIN_VIDEOS and keep(r):
            t = list(S.RAW_TAGGER(r["word"]))
            if len(t) == 1:
                lspell[(t[0].feature.lemma or r["word"]).split("-")[0]][r["word"]] += int(r["videos"])
                lforms[(t[0].feature.lemma or r["word"]).split("-")[0]].append((r["word"], int(r["videos"]), int(r["count"]), r["pos"]))

    # 1. single words: TUBELEX lemmas under their key
    agg, lem_key, dropped = {}, {}, {}
    for r in tube("tubelex-ja-lemma-pos.tsv.xz"):
        v = int(r["videos"])
        if v < MIN_VIDEOS:
            continue
        lem = r["word"].split("-")[0]
        why = drop_reason(r)
        if why:
            dropped[lem] = why
            if v >= LIST_EXCLUDED_FROM:
                excluded.append((lem, lspell[lem].most_common(1)[0][0] if lspell[lem] else lem, v, r["pos"], why))
            continue
        if not lem or lem.isascii():
            continue
        sp = lspell[lem].most_common(1)[0][0] if lspell[lem] else lem
        if r["pos"].startswith("接尾辞"):  # a counter: its own lemma (re-tagging made the counter つ into つう)
            if not KANJI.search(lem):
                if v >= LIST_EXCLUDED_FROM:
                    excluded.append((lem, lem, v, r["pos"], "kana_counter"))
                continue
            m, how = lem, "same"
        else:
            m, how = key2(lem, hira(said(sp)) if sp != lem else None)
        if SHORT_KANA.fullmatch(m) and not common(m):
            if v >= LIST_EXCLUDED_FROM:
                excluded.append((lem, m, v, r["pos"], "short_kana_not_common"))
            continue
        old_k = key(lem)
        if how in ("kept_apart", "stem_merged"):
            notes[m].add(f"{how}:{lem}")
            if how == "kept_apart" and old_k != m:
                notes[old_k].add(f"lost_lemma:{lem}")
        lem_key[lem] = m
        a = agg.setdefault(m, {"n": 0, "videos": 0, "infl": infl(r["pos"]), "pos": r["pos"], "lemmas": [], "spell": collections.Counter()})
        a["n"] += int(r["count"])
        if v > a["videos"]:
            a["videos"], a["pos"] = v, r["pos"]
        a["lemmas"].append(lem)
        a["spell"].update(lspell[lem])

    # 1b. a lemma dropped for its commonest use can have a written form that is a word of its own: 勝ち "a win" (2,137
    # videos as a noun) under 〜がち "tends to" (4,305), じゃあ "well then" under the particle で, ふう "way" under the
    # interjection ふう. Such a form gets a row at its own count, if JMdict calls it common and no lemma kept gives it
    # already. Pieces are not rescued: one kana alone, and the onomatopoeia / grammar-stem drops (そ, しゅ).
    spelled = {s: m for m, a in agg.items() for s in a["spell"] if s != m}   # a form already counted under another key
    rescued = []
    for lem, why in dropped.items():
        if why not in RESCUE_FROM:
            continue
        for f, fv, fc, fpos in lforms.get(lem, ()):
            if fv < MIN_VIDEOS or f in spelled or f.isascii() or not common(f):
                continue
            if not KANJI.search(f):
                if why == "proper_noun":
                    continue    # メリー, ボー: a name's kana form tagged as a noun is still mostly the name
                # a kana form is mostly a word already in the list, written in kana (とる = 取る, ほう = 方, あう = 会う),
                # and those uses are counted under it: kana verbs and adjectives, and kana read as a listed word, stay out
                if len(hira(f)) == 1 or infl(fpos) or kana_is_listed(f, agg):
                    continue
            a = agg.get(f)
            if a is not None and a["videos"] * 10 > fv:
                continue        # its own lemma already counts it; only a row that clearly misses the word is lifted
                                # (じゃあ: 84 videos as its own lemma, 23,750 as a written form). Not カール, ポール:
                                # a name's forms lifting a listed noun by 2x would move the ruler, not fill a hole
            a = agg.setdefault(f, {"n": 0, "videos": 0, "infl": infl(fpos), "pos": fpos, "lemmas": [], "spell": collections.Counter()})
            a["rescued"] = why
            a["n"] += fc
            a["videos"], a["pos"] = fv, fpos   # じゃあ: its own lemma has 84 videos, the written form 23,750
            a["lemmas"].append(lem)
            a["spell"][f] += fv
            spelled.setdefault(f, f)
            notes[f].add(f"written_form:{lem}({why})")
            rescued.append((f, lem, why, fv))

    # 2. rows: one per key, or one per dictionary word when UniDic files two under one lemma (帰る inside 返る)
    rows, used_ja = [], set()

    def basis_of(a):
        if a.get("rescued"):
            return "written_form"
        if a["pos"].startswith("接尾辞"):
            return "suffix_merged" if any(x in SUFFIX_KEEP for x in a["lemmas"]) else "counter_use"
        return "tubelex"

    def new_row(ja, kana, videos, n, basis, a, key_, causes):
        row = {"ja": ja, "kana": kana, "videos": videos, "n": n, "basis": basis, "a": a, "key": key_, "causes": set(causes)}
        rows.append(row)
        used_ja.add((ja, hira(kana)))
        return row

    def potential(s_r, r):
        """A form of the same word, not another word: 言える (いう -> いえる), 多く (おおい -> おおく), 縛り (しばる -> しばり)."""
        return len(r) >= 2 and s_r != r and s_r.startswith(r[:-1]) and abs(len(s_r) - len(r)) <= 1

    for m, a in agg.items():
        sp = a["spell"].most_common(1)[0][0] if a["spell"] else m
        groups = collections.defaultdict(collections.Counter)
        own = entry_of(m) if KANJI.search(m) else None
        # 感ずる / 感じる: one verb. UniDic files every 感じ- form (感じた, 感じて) under 感ずる, so the base-form counts
        # can't tell them apart: no split, and the row is written the way people say it now, 感じる
        zuru = m[:-2] + "じる" if m.endswith("ずる") and KANJI.search(m) and common(m[:-2] + "じる") else None
        if own is not None and len(m) > 1:  # a one-kanji word is shared out by reading instead (step 3)
            r_m = hira(old_by_ja[m]["kana"]) if m in old_by_ja else hira(reading(m, said(sp)))
            for s, v in a["spell"].items():
                if KANJI.search(s) and not potential(hira(said(s)), r_m):
                    e = own if s == zuru else entry_of(s)
                    if e is not None:
                        groups[e][s] += v
        tot = sum(sum(c.values()) for c in groups.values())
        big = sorted((e for e, c in groups.items() if tot and (e == own or sum(c.values()) / tot >= SPLIT_SHARE)),
                     key=lambda e: -sum(groups[e].values()))
        parts = [(None, 1.0)]
        if len(big) >= 2 and own in big:
            parts = [(e, sum(groups[e].values()) / sum(sum(groups[x].values()) for x in big)) for e in big]
        for e, share in parts:
            causes = set(notes.get(m, ()))
            basis = basis_of(a)
            if e is not None:
                basis, causes = "spelling_split", causes | {"spelling_split"}
            keeps_old = e is None or e == own
            if keeps_old and m in old_by_ja:
                o = old_by_ja[m]
                ja, kana = m, o["kana"]
                d = sp if e is None else groups[e].most_common(1)[0][0]
                # the everyday spelling of the SAME dictionary word (見付ける -> 見つける); another word is a split
                # ... and only when people write it at least 3 times as often (十分 stays: 充分 isn't that far ahead)
                if zuru and e in (None, own):
                    if wid(m, kana) in evid:
                        causes.add(f"respell_skipped_evidence:{zuru}")
                    elif zuru not in old_by_ja:
                        ja, kana = zuru, hira(reading(zuru, said(zuru)))
                        causes.add(f"respelled:{m}[{hira(old_by_ja[m]['kana'])}]")
                elif (d != m and KANJI.search(d) and common(d) and entry_of(m, hira(kana)) in (None, entry_of(d, hira(kana)))
                        and hira(reading(d, said(d))) == hira(kana) and base_v[d] >= 3 * base_v[m]):
                    if wid(m, kana) in evid:
                        causes.add(f"respell_skipped_evidence:{d}")
                    elif (d, hira(kana)) not in used_ja and d not in old_by_ja:
                        ja = d
                        causes.add(f"respelled:{m}")
            else:
                d = sp if e is None else groups[e].most_common(1)[0][0]
                # the written form only if it says the same word (彼の's commonest spelling is かの; あの is tagged a filler)
                rm = readings(m)
                ja = d if in_dict(d) and (e is not None or d == m or not rm or hira(said(d)) in rm) else m
                kana = reading(ja, said(ja))
                if ja == m and m in old_by_ja:
                    kana = old_by_ja[m]["kana"]
                elif wid(ja, kana) not in old_rank:
                    causes.add("added")
            new_row(ja, kana, a["videos"] * share, round(a["n"] * share), basis, a, m, causes)

    # 3. one-kanji words: every reading of the lemma was counted together; share the count out by Tanaka's readings
    one = {r["ja"] for r in rows if len(r["ja"]) == 1 and KANJI.match(r["ja"])}
    tcnt, after_num = tanaka_readings(one | {l for r in rows if r["ja"] in one for l in r["a"]["lemmas"]})
    for r in list(rows):
        j = r["ja"]
        if j not in one or j in S.EAR_SAY or r["basis"] == "spelling_split":
            continue
        c = collections.Counter()
        for l in set(r["a"]["lemmas"]):
            c.update(tcnt.get(l, {}))
        n = sum(c.values())
        if n < READ_SPLIT_MIN:
            continue
        top, k = c.most_common(1)[0]
        mine = hira(r["kana"])
        if top == mine or top not in readings(j, only_common=True) or (j, top) in used_ja:
            continue
        sh_top, sh_mine = k / n, c.get(mine, 0) / n
        cu = lambda rd: sum(after_num[l][rd] for l in set(r["a"]["lemmas"])) / max(1, c[rd]) >= 0.5  # noqa: E731
        new_row(j, top, r["videos"] * sh_top, round(r["n"] * sh_top),
                "counter_use" if cu(top) else "reading_split", r["a"], r["key"],
                {"reading_split", f"share:{sh_top:.2f}"} | ({"added"} if wid(j, top) not in old_rank else set()))
        r["videos"] *= sh_mine
        r["n"] = round(r["n"] * sh_mine)
        r["basis"] = "counter_use" if cu(mine) and sh_mine else "reading_split"
        r["causes"] |= {"reading_split", f"share:{sh_mine:.2f}"}
        if sh_mine == 0:
            r["minor"] = True

    # 3b. one dictionary word reached from two lemmas (其 and 其れ both それ): one row, the one with an old id first
    by_entry = collections.defaultdict(list)
    for r in rows:
        e = entry_of(r["ja"], hira(r["kana"]))
        if e is not None:
            by_entry[e, hira(r["kana"])].append(r)
    for group in by_entry.values():
        if len(group) > 1:
            group.sort(key=lambda r: (wid(r["ja"], r["kana"]) not in old_rank, -r["videos"]))
            win = group[0]
            for r in group[1:]:
                if wid(r["ja"], r["kana"]) in old_rank or wid(r["ja"], r["kana"]) in evid:
                    continue   # two old ids stay two rows: renaming one is not this build's call
                if not KANJI.search(r["ja"]) and kana_entries(r["ja"]) > 1:
                    continue   # かち may be 勝ち or 価値: a kana row is only folded in when its kana is one word
                win["videos"] += r["videos"]
                win["n"] += r["n"]
                win["causes"].add(f"merged:{r['ja']}")
                r["merged"] = True
    rows = [r for r in rows if not r.get("merged")]

    # 4. tokenizer pieces: a one-kana "word" written mostly in kana is a piece of something else (ろ -> 櫓, す -> 巣)
    for r in rows:
        if len(hira(r["kana"])) == 1 and KANJI.search(r["ja"]):
            sp = r["a"]["spell"]
            tot = sum(sp.values())
            kana_v = sum(v for s, v in sp.items() if not KANJI.search(s))
            if tot and kana_v / tot >= 0.8:
                r["fragment"] = round(kana_v / tot, 2)

    keep_rows = []
    for r in rows:
        if r.get("fragment") is not None:
            excluded.append((r["key"], r["ja"], int(r["a"]["videos"]), r["a"]["pos"], f"tokenizer_fragment (written in kana {r['fragment']:.0%})"))
        elif FRAGMENTS.get(r["ja"]) == hira(r["kana"]) and wid(r["ja"], r["kana"]) not in evid:
            excluded.append((r["key"], r["ja"], int(r["a"]["videos"]), r["a"]["pos"], "tokenizer_fragment (read by hand)"))
        elif r.get("minor") and wid(r["ja"], r["kana"]) not in evid:
            excluded.append((r["key"], f"{r['ja']}[{r['kana']}]", 0, r["a"]["pos"], "minor_reading (no share after the reading split)"))
        else:
            keep_rows.append(r)
    rows = keep_rows
    rows.sort(key=lambda r: (-r["videos"], -r["n"]))
    place = {}
    for i, r in enumerate(rows):
        r["place"] = i + 1
        place.setdefault(r["key"], i + 1)

    # 5. compounds from wordfreq, placed by the single words as frequent as they are
    wf = wordfreq()
    shared = {False: collections.defaultdict(list), True: collections.defaultdict(list)}
    comp = {}
    have = {r["ja"] for r in rows} | set(agg)
    for w, cb in wf.items():
        if cb > 760 or not (KANJI.search(w) or KATA.fullmatch(w)):
            continue
        t = list(S.RAW_TAGGER(w))
        if len(t) == 1:
            m = key(w)
            if m in place and w == m and agg[m]["videos"] and rows[place[m] - 1]["basis"] == "tubelex":
                shared[agg[m]["infl"]][cb].append(place[m])
            continue
        if len(t) > 3 or any(x.feature.pos1 in ("助詞", "助動詞", "補助記号", "記号") for x in t):
            continue
        if not in_dict(w):
            continue
        if t[0].feature.pos2 == "数詞" and not common(w):  # 三人, 二十分: counted, not a word to learn
            continue
        m = key(w)
        if m in have or SHORT_KANA.fullmatch(m):
            continue
        is_infl = (t[-1].feature.pos1 or "").startswith(("動詞", "形容詞"))
        if m not in comp or cb < comp[m]["cb"]:
            comp[m] = {"cb": cb, "infl": is_infl, "form": w}
    est = {}
    for kind in (False, True):
        acc = 0.0
        for cb in range(0, 761):
            win, k = [], 0
            while len(win) < 15 and k < 40:
                win = [p for c in range(cb - k, cb + k + 1) for p in shared[kind].get(c, [])]
                k += 1
            if win:
                acc = max(acc, statistics.median(win))  # less frequent never ranks higher
            est[kind, cb] = acc
    items = [(r["place"], 0, r) for r in rows]
    for m, c in comp.items():
        kana = old_by_ja[m]["kana"] if m in old_by_ja else reading(m, said(c["form"]))   # an old id keeps its reading
        cause = {"added"} if wid(m, kana) not in old_rank else set()
        items.append((est[c["infl"], c["cb"]] or 99999, 1, {"ja": m, "kana": kana, "n": round(10 ** (-c["cb"] / 100) * TUBE_TOKENS),
                                                           "basis": "compound_estimate", "key": m, "causes": cause, "a": None, "form": c["form"]}))
    items.sort(key=lambda x: (x[0], x[1]))

    # 6. the list
    out, seen = [], set()
    for _, is_comp, r in items:
        ja, kana = r["ja"], r["kana"]
        if (ja, hira(kana)) in seen:
            continue
        if len(S.tokens(ja)) > 3 or (len(ja) == 1 and KATA.fullmatch(ja)):  # ア, ザ, デ: syllables, not words
            continue
        sp = r["a"]["spell"].most_common(1)[0][0] if r.get("a") and r["a"]["spell"] else ""
        en = gloss(ja, kana) or (gloss(r["key"], kana) if r["key"] != ja else "") or gloss(r.get("form") or sp, kana)
        if not en:
            continue
        seen.add((ja, hira(kana)))
        out.append({"ja": ja, "kana": kana, "en": en, "n": int(r["n"]), "rank_basis": r["basis"], "_causes": r["causes"]})
        if len(out) >= N:
            break

    # 7. must-have words: placed from Tanaka if no source counts them whole (私たち), else the build fails
    must = []
    for line in open(MUST, encoding="utf-8"):
        f = line.split("#")[0].strip()
        if f:
            must.append(f)
    kj = sqlite3.connect(os.path.join(DICT, "kanji.sqlite"))
    present = lambda f: any(x["ja"] == f or (not KANJI.search(f) and hira(x["kana"]) == hira(f)) for x in out)  # noqa: E731
    excl_forms = {x[0] for x in excluded} | {x[1] for x in excluded}
    calib = None
    for f in must:
        if present(f) or f in excl_forms:
            continue
        if calib is None:
            calib = sorted((tanaka_count(x["ja"], kj), i + 1) for i, x in enumerate(out) if x["rank_basis"] == "tubelex")
        tc = tanaka_count(f, kj)
        if tc < READ_MIN:
            continue
        lo, hi = tc / 1.25, tc * 1.25
        while True:
            win = [rk for c, rk in calib if lo <= c <= hi]
            if len(win) >= 15 or lo < 1:
                break
            lo, hi = lo / 1.25, hi * 1.25
        at = int(statistics.median(win)) if win else len(out)
        est_n, how = 0, f"tanaka_window:{at}"
        # with a head word in the list (私 for 私たち) its share is better ground: Tanaka is textbook Japanese, and
        # its 私-sentences put 私たち at 14 by the window. Estimate = head's TUBELEX count x Tanaka(word)/Tanaka(head),
        # placed among the tubelex rows by count (彼ら/彼 checks it: Tanaka .12, TUBELEX .24, so it errs low)
        heads = [x for x in out if len(x["ja"]) < len(f) and f.startswith(x["ja"]) and x["rank_basis"] == "tubelex"]
        if heads:
            h = max(heads, key=lambda x: len(x["ja"]))
            th = tanaka_count(h["ja"], kj)
            if th:
                est_n = round(h["n"] * tc / th)
                at = 1 + sum(1 for x in out if x["rank_basis"] == "tubelex" and x["n"] > est_n)
                at = max(at, out.index(h) + 2)
                how = f"head:{h['ja']} x {tc}/{th}"
        ks = [json.loads(k or "[]") for k, in S._dict().execute(
            "SELECT e.kana FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? ORDER BY e.common DESC, e.id", (f,))]
        kana = hira(ks[0][0]) if ks and ks[0] else reading(f, said(f))   # 私たち: わたしたち, JMdict's first
        out.insert(at - 1, {"ja": f, "kana": kana, "en": gloss(f, kana), "n": est_n, "rank_basis": "tanaka_estimate",
                            "_causes": {"added", f"tanaka_sentences:{tc}", how}})
    out = out[:N] if len(out) > N and all(x["rank_basis"] != "tanaka_estimate" for x in out[N:]) else out
    for i, x in enumerate(out):
        x["rank"] = i + 1
    missing = [f for f in must if not present(f) and f not in excl_forms]
    must_excl = [f for f in must if not present(f) and f in excl_forms]

    # 8. files
    with open(EXCL, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("lemma\tform\tvideos\tpos\treason\n")
        for x in sorted(excluded, key=lambda x: -x[2]):
            fh.write("\t".join(str(y) for y in x) + "\n")
    new_ids = {wid(x["ja"], x["kana"]): x for x in out}
    renamed_from = {}
    for x in out:
        for c in x["_causes"]:
            if c.startswith("respelled:"):
                o = c.split(":", 1)[1]   # 見付ける, or 感ずる[かんずる] when the reading changes too
                oid = "w:" + o if "[" in o else wid(o, x["kana"])
                renamed_from[oid] = wid(x["ja"], x["kana"])
    with open(CHG, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\told_id\told_rank\tnew_rank\trank_basis\tcause\n")
        for i, x in new_ids.items():
            oid = next((o for o, n in renamed_from.items() if n == i), i)
            orank = old_rank.get(oid, "")
            cause = sorted(x["_causes"]) or (["same"] if orank == x["rank"] else ["shifted"] if orank else ["added"])
            if orank != x["rank"] or oid != i or cause != ["same"]:
                fh.write(f"{i}\t{oid if oid != i else ''}\t{orank}\t{x['rank']}\t{x['rank_basis']}\t{';'.join(cause)}\n")
        excl_by = {(x[1]): x[4] for x in excluded}
        for o, rk in sorted(old_rank.items(), key=lambda t: t[1]):
            if o not in new_ids and o not in renamed_from:
                ja = o[2:o.index("[")]
                why = (excl_by.get(ja) or excl_by.get(f"{ja}[{o[o.index('[') + 1:-1]}]")
                       or (f"merged into {lem_key[ja]}" if lem_key.get(ja, ja) != ja else f"past {N}"))
                fh.write(f"\t{o}\t{rk}\t\t\tgone: {why}{' (HAS EVIDENCE)' if o in evid else ''}\n")
    for x in out:
        x.pop("_causes", None)
    if missing:
        print("FAIL: must-have words neither in the list nor excluded:", " ".join(missing))
        sys.exit(1)
    json.dump(out, open(OUT, "w", encoding="utf-8", newline="\n"), ensure_ascii=False)
    # the step from the list in use: what a bank rebuild on this list would change
    live = {wid(x["ja"], x["kana"]): x for x in json.load(open(LIVE, encoding="utf-8"))}
    now = {wid(x["ja"], x["kana"]): x for x in out}
    with open(DIFF, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tlive_rank\tnew_rank\trank_basis\tnote\n")
        for i, x in now.items():
            if i not in live:
                fh.write(f"{i}\t\t{x['rank']}\t{x['rank_basis']}\tnew\n")
            elif live[i]["rank"] != x["rank"] or live[i]["rank_basis"] != x["rank_basis"]:
                fh.write(f"{i}\t{live[i]['rank']}\t{x['rank']}\t{x['rank_basis']}\t\n")
        for i, x in live.items():
            if i not in now:
                fh.write(f"{i}\t{x['rank']}\t\t\tgone{' (HAS EVIDENCE)' if i in evid else ''}\n")
    moved = [abs(live[i]["rank"] - x["rank"]) for i, x in now.items() if i in live]
    print(f"against the live list: {sum(1 for i in now if i not in live)} new, {sum(1 for i in live if i not in now)} gone, "
          f"{sum(1 for d in moved if d)} moved (most {max(moved)}) -> {os.path.relpath(DIFF, HERE)}")
    print("written forms rescued:", " ".join(f"{f}({lem},{why},{v})" for f, lem, why, v in sorted(rescued, key=lambda t: -t[3])))
    report(out, old, old_rank, evid, must, must_excl, renamed_from)


def report(out, old, old_rank, evid, must, must_excl, renamed_from):
    new_ids = {wid(x["ja"], x["kana"]): x["rank"] for x in out}
    print(f"{len(out)} rows -> {os.path.relpath(OUT, HERE)}; rank_basis:", dict(collections.Counter(x["rank_basis"] for x in out)))
    kept = [o for o in old_rank if o in new_ids or o in renamed_from]
    print(f"old ids kept {len(kept)}/{len(old_rank)}, renamed {len(renamed_from)}, added {sum(1 for i in new_ids if i not in old_rank and i not in renamed_from.values())}")
    moved = sum(1 for o in kept if new_ids.get(renamed_from.get(o, o)) != old_rank[o])
    print(f"old ids whose rank moved: {moved}")
    lost = [o for o in evid if o.startswith("w:") and o in old_rank and o not in new_ids and o not in renamed_from]
    print("ids with evidence gone from the list:", lost or "none")
    print(f"must-have: {len(must)} words, {len(must) - len(must_excl)} in the list, excluded with a reason: {must_excl or 'none'}")
    print("top 100:", " ".join(f"{x['ja']}[{x['kana']}]" if x["rank_basis"] != "tubelex" else x["ja"] for x in out[:100]))


if __name__ == "__main__":
    main()
