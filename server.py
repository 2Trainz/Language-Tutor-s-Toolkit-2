"""Japanese tutor: a local web page that teaches a pasted Japanese text by voice.

The browser does the audio (Chrome/Edge Web Speech API: Japanese TTS + speech recognition).
This server does the rest, stdlib only:
  - splits the text, adds furigana (fugashi + unidic-lite if importable, else none),
  - asks the local LLM (Ollama, gemma4:12b by default) to prepare the lesson and grade free answers,
  - scores shadowing by comparing kana (no LLM),
  - keeps history in data/ (progress.json, texts/, sessions.jsonl) and feeds it back into the next lesson.

Run: python server.py   (serves http://127.0.0.1:7220)
"""
import base64
import functools
import collections
import datetime as dt
import difflib
import hashlib
import io
import glob
import shutil
import wave
import jaconv
import json
import logging
import math
import unicodedata
import os
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
TEXTS = os.path.join(DATA, "texts")
PROGRESS = os.path.join(DATA, "progress.json")
SESSIONS = os.path.join(DATA, "sessions.jsonl")
STATIC = os.path.join(HERE, "static")
os.makedirs(TEXTS, exist_ok=True)

PORT = int(os.environ.get("JT_PORT", "7220"))
OLLAMA = os.environ.get("JT_OLLAMA", "http://127.0.0.1:11434")
MODEL = os.environ.get("JT_MODEL", "gemma4:12b")  # same model as the manga helper: no second model in VRAM
THINK = os.environ.get("JT_THINK", "") == "1"  # let the model reason before it answers (slower); off unless a test asks
NUM_CTX = 8192  # same as the manga helper's translate call, so switching between the apps doesn't reload the model

logging.basicConfig(filename=os.path.join(HERE, "tutor.log"), level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tutor")
lock = threading.Lock()
PROBE_LOCK = threading.Lock()  # the probe runner's writes to the picture, one at a time

LEARNER = ("The learner: native English speaker. Kana solid; kanji 'bad compared to fluent, good compared to beginners'; "
           "grammar, vocabulary and listening weak. Currently reading One Piece. Explain simply, in English, briefly. "
           "Whenever you quote Japanese, write it in Japanese script (なりたかった), never in Latin letters (no romaji).")

# ---------------------------------------------------------------- text tools
try:
    import fugashi  # noqa: E402
    RAW_TAGGER = fugashi.Tagger()
except Exception as e:  # noqa: BLE001
    RAW_TAGGER = None
    log.warning("no fugashi (%s): no furigana, shadowing compares raw text", e)

_JM_POS1 = (("adverb", "副詞"), ("pronoun", "代名詞"), ("adjective (keiyoushi)", "形容詞"), ("adjectival noun", "形状詞"),
            ("conjunction", "接続詞"), ("interjection", "感動詞"), ("pre-noun", "連体詞"), ("noun", "名詞"))


class _JoinedTagger:
    """#109: the splitter joins a
    word the dictionary has whole (怪しから + ん = 怪しからん, 急 + に = 急に) into one token, so furigana (けしからん, not
    あやしから), the speech scorer, the grammar list, the word lookups and the dig-in panel all see the same word. The
    joined token carries the dictionary's reading and part of speech (feature.whole = True, feature.jmpos)."""

    def __init__(self, raw):
        self.raw = raw

    def __call__(self, text):
        toks = self.raw(text)
        if not _dict():
            return _counter_fix(_voicing_fix(toks))
        out, k = [], 0
        while k < len(toks):
            run = _whole_run(toks, k)
            if not run:
                out.append(toks[k]); k += 1
                continue
            n, word, rd = run
            out.append(_joined(toks[k:k + n], word, rd)); k += n
        return _counter_fix(_voicing_fix(out))


class _Tok:
    def __init__(self, surface, feature, white_space):
        self.surface, self.feature, self.white_space = surface, feature, white_space

    def __str__(self):
        return self.surface


def _joined(run, word, rd):
    f = dict(run[0].feature._asdict()) if hasattr(run[0].feature, "_asdict") else dict(vars(run[0].feature))
    row = _dict().execute("SELECT e.senses FROM form f JOIN entry e ON e.id = f.id WHERE f.form = ?", (word,)).fetchone()
    jmpos = ((json.loads(row[0])[0].get("pos") or [""])[0]) if row else ""
    pos1 = next((u for j, u in _JM_POS1 if jmpos.startswith(j)), run[0].feature.pos1)
    same = rd == hira("".join((getattr(x.feature, "kana", None) or x.surface) for x in run))
    pron = "".join((getattr(x.feature, "pron", None) or "") for x in run) if same else rd
    f.update(pos1=pos1, pos2="", pos3="", lemma=word, orthBase=word, kana=rd, kanaBase=rd, pron=pron, whole=True, jmpos=jmpos)
    import types
    return _Tok(word, types.SimpleNamespace(**f), run[0].white_space)



# #112: a number and its counter change sound where they meet (一疋 いっぴき, 二三発 にさんぱつ, 三本 さんぼん). The dictionary
# reads each piece alone (いち + ひき) and only half-encodes the change (三匹 and 三分 carry the same "mixed" marker, yet
# one is さんびき and the other さんぷん), so the reader's furigana, the speech scorer and the dig-in all said いちひき.
# This is the textbook table, applied at the join. 分 is left out on purpose: 三分 is さんぷん (minutes) but 三分の一 is
# さんぶん; a wrong "fix" is worse than the plain reading.
# 足 is left out too: 一足 is far more often ひとあし ("one step", 一足先に) than いっそく (a pair of shoes).
# counter: (row, base reading, what follows 三/何/千/万: "b"/"p"/"g"/"z" = voiced or half-voiced, "" = unchanged)
COUNTERS = {
    "匹": ("h", "ひき", "b"), "疋": ("h", "ひき", "b"), "本": ("h", "ほん", "b"), "杯": ("h", "はい", "b"),
    "発": ("h", "はつ", "p"), "歩": ("h", "ほ", "p"), "泊": ("h", "はく", "p"), "遍": ("h", "へん", "b"),
    "個": ("k", "こ", ""), "回": ("k", "かい", ""), "階": ("k", "かい", "g"), "軒": ("k", "けん", "g"), "箇": ("k", "か", ""),
    "曲": ("k", "きょく", ""), "巻": ("k", "かん", ""), "件": ("k", "けん", ""), "缶": ("k", "かん", ""),
    "冊": ("s", "さつ", ""), "歳": ("s", "さい", ""), "才": ("s", "さい", ""), "隻": ("s", "せき", ""),
    "頭": ("t", "とう", ""), "着": ("t", "ちゃく", ""), "点": ("t", "てん", ""), "通": ("t", "つう", ""), "丁": ("t", "ちょう", ""),
}
NUMERALS = {"一": "いち", "二": "に", "三": "さん", "四": "よん", "五": "ご", "六": "ろく", "七": "なな", "八": "はち",
            "九": "きゅう", "十": "じゅう", "百": "ひゃく", "千": "せん", "万": "まん", "何": "なん"}
_GEM = {"一": "いっ", "六": "ろっ", "八": "はっ", "十": "じゅっ", "百": "ひゃっ"}  # numbers that close up (っ) before a counter
_GEM_ROWS = {"一": "hkst", "八": "hkst", "十": "hkst", "六": "hk", "百": "hk"}
_VOICE = {"b": dict(zip("はひふへほ", "ばびぶべぼ")), "p": dict(zip("はひふへほ", "ぱぴぷぺぽ")),
          "g": dict(zip("かきくけこ", "がぎぐげご")), "z": dict(zip("さしすせそ", "ざじずぜぞ"))}


def counter_reading(num: str, ctr: str, whole: str = ""):
    """(number's reading, counter's reading) where they meet, or None when nothing changes or it is not a pair.
    whole: the whole number (二十 before 歳 is usually はたち, so it is left alone)."""
    if num not in NUMERALS or ctr not in COUNTERS or (whole == "二十" and ctr in ("歳", "才")):
        return None
    row, base, after3 = COUNTERS[ctr]
    nr, cr = NUMERALS[num], base
    if num in _GEM and row in _GEM_ROWS[num]:
        nr = _GEM[num]
        if row == "h":
            cr = _VOICE["p"].get(base[0], base[0]) + base[1:]
    elif num in ("三", "何", "千", "万") and after3:
        cr = _VOICE[after3].get(base[0], base[0]) + base[1:]
    return None if (nr, cr) == (NUMERALS[num], base) else (nr, cr)


def _kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in s)


def _num_reading(surface: str, kana: str):
    """A number token read as a plain number: (its reading, its last numeral), else None (一つ ひと, 一人 ひとり)."""
    if not surface or any(c not in NUMERALS for c in surface):
        return None
    plain = "".join(NUMERALS[c] for c in surface)
    return (plain, surface[-1]) if hira(kana or "") in (plain, "") else None


def _retok(tok, r: str, **more):
    import types
    f = dict(tok.feature._asdict()) if hasattr(tok.feature, "_asdict") else dict(vars(tok.feature))
    f.update(kana=_kata(r), pron=_kata(r), **more)
    return _Tok(tok.surface, types.SimpleNamespace(**f), tok.white_space)


def _voicing_fix(toks: list) -> list:
    """#115: the dictionary picks a voiced variant (箱 ばこ, as in 本箱) even for a word standing alone (あの箱, 箱の中).
    Voicing belongs to a compound: a kanji word in its voiced form, after anything it can't join with (start, particle,
    ending, あの/その, punctuation), takes its plain reading. Kana words are left alone: they spell their own sound
    (どころ, さまがた)."""
    out = list(toks)
    for k, w in enumerate(out):
        f = w.feature
        if getattr(f, "iForm", "") not in ("濁音形", "半濁音形") or not KANJI.search(w.surface):
            continue
        prev = getattr(out[k - 1].feature, "pos1", "") if k else ""
        if prev in ("名詞", "接頭辞", "形状詞"):
            continue
        base = getattr(f, "kanaBase", "") or ""
        if base and base != getattr(f, "kana", "") and len(base) == len(f.kana) and base[1:] == f.kana[1:]:
            out[k] = _retok(w, hira(base), iForm="基本形")
    return out


def _counter_fix(toks: list) -> list:
    out = list(toks)
    for k in range(len(out)):
        a = out[k]
        s = a.surface
        # one token holding both (三階, 三足, 三本 which the dictionary otherwise reads as the surname みもと)
        if len(s) >= 2 and s[-1] in COUNTERS and all(c in NUMERALS for c in s[:-1]):
            num = s[:-1]
            plain = "".join(NUMERALS[c] for c in num)
            # only a plain count: a word of its own keeps its reading (千曲 ちくま the river, 一足 ひとあし "one step");
            # a surname (三本 みもと) is taken as the count, which a story nearly always means
            have = hira(getattr(a.feature, "kana", "") or "")
            if have != plain + COUNTERS[s[-1]][1] and getattr(a.feature, "pos3", "") != "人名":
                continue
            cr = counter_reading(num[-1], s[-1]) or (NUMERALS[num[-1]], COUNTERS[s[-1]][1])
            r = plain[:len(plain) - len(NUMERALS[num[-1]])] + cr[0] + cr[1]
            if hira(getattr(a.feature, "kana", "") or "") != r:
                out[k] = _retok(a, r, pos1="名詞", pos2="数詞")
            continue
        if k + 1 >= len(out):
            continue
        nr = _num_reading(s, getattr(a.feature, "kana", ""))  # the number must be read as a number here
        nxt = out[k + 1].surface
        if nr and nr[1] in _GEM and re.fullmatch(r"[ぱぴぷぺぽ][ぁ-ゖ]*", nxt):  # a counter written in kana (一ぺん, 六ぴき)
            out[k] = _retok(a, nr[0][:len(nr[0]) - len(NUMERALS[nr[1]])] + _GEM[nr[1]])
            continue
        cr = counter_reading(nr[1], nxt, s) if nr else None
        if not cr:
            continue
        out[k] = _retok(a, nr[0][:len(nr[0]) - len(NUMERALS[nr[1]])] + cr[0])  # 二三 keeps its に, 三 its さん
        out[k + 1] = _retok(out[k + 1], cr[1])
    return out


TAGGER = _JoinedTagger(RAW_TAGGER) if RAW_TAGGER else None

KANJI = re.compile(r"[㐀-鿿豈-﫿々〆ヶ]")
PUNCT = re.compile(r"[\s、。，．,.!?！？「」『』（）()…・ー〜~―\-:：;；\"'“”‘’【】\[\]]")


def hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in s)


def kana_only(s: str) -> str:
    """'' unless s is all kana (the model sometimes writes a reading in romaji)."""
    return s if re.fullmatch(r"[ぁ-ゟー]+", s or "") else ""


CLOSE = "」』）)】"
END = "。！？!?"


def split_sentences(text: str) -> list:
    """[(paragraph number, sentence)]. One line of the paste = one paragraph."""
    text = text.replace("\r", "")
    out = []
    para = -1
    for line in text.split("\n"):
        line = line.strip()
        if not PUNCT.sub("", line):
            continue
        para += 1
        buf = ""
        for i, ch in enumerate(line):
            buf += ch
            # ――…―― marks a thought (picture books: ――これはおもしろい！――). The dashes come in pairs: with one open, a
            # ―― after ！ closes it and stays with its sentence; with none open, a ―― starts the next one (2026-12-16)
            dash_open = len(re.findall(r"―+", line[:i + 1])) % 2 == 1
            closes_dash = ch == "―" and not dash_open and buf.rstrip("―")[-1:] in tuple(END) and buf.endswith("――")
            if ch in END or closes_dash or (ch in CLOSE and buf.rstrip(CLOSE)[-1:] in tuple(END)):
                nxt = line[i + 1] if i + 1 < len(line) else ""
                if nxt and (nxt in CLOSE or nxt in END or (nxt == "―" and (dash_open or ch == "―"))):
                    continue  # 。」 / ！！ / ！―― closing a thought : end after the last of the run
                if ch in CLOSE and nxt and nxt in "とっ、，":
                    continue  # 「行く。」と言った : the quote is inside the sentence
                out.append((para, buf.strip()))
                buf = ""
        if buf.strip():
            out.append((para, buf.strip()))
    return [(p, s) for p, s in out if PUNCT.sub("", s)]


# ---------------------------------------------------------------- whole-page pastes (Ctrl+A, Ctrl+V)
JP_CHAR = re.compile(r"[぀-ヿ㐀-鿿豈-﫿々〆ー]")
JUNK = re.compile(r"https?://|www\.|©|copyright|ログイン|会員登録|新規登録|シェア|ツイート|ポスト|はてな|ブックマーク|"
                  r"関連記事|関連リンク|次のページ|前のページ|ページ目|^\d+(\s+\d+)*$|広告|^PR$|おすすめ|ランキング|"
                  r"コメント|フォロー|メルマガ|メールマガジン|利用規約|プライバシー|お問い合わせ|会社概要|cookie|"
                  r"もっと見る|続きを読む|一覧|カテゴリ|トップへ|ホーム|写真[:：]|撮影[:：/／]|提供[:：/／]|出典|©",
                  re.I)
WIDGET = re.compile(r"に聞いてください|に聞いてみよう|に聞いてみる|に質問(する|しよう|してみよう)|AIに聞く|AIアシスタント")


def clean_paste(text: str) -> dict:
    """Split a pasted page into lines and guess which are the article's body.
    body = a Japanese prose line (has sentence punctuation, or is long) inside the biggest run of such lines.
    Menus, related-article titles, credits and share buttons come back as 'other' (shown unticked)."""
    seen, lines = set(), []
    for raw in text.replace("\r", "").split("\n"):
        t = re.sub(r"[ \t　]+", " ", raw).strip()
        if not t or t in seen:
            continue
        seen.add(t)
        lines.append(t)
    info = []
    for t in lines:
        chars = len(t.replace(" ", ""))
        jp = len(JP_CHAR.findall(t))
        ratio = jp / chars if chars else 0
        junk = bool(JUNK.search(t)) and chars < 60
        prose = ratio >= 0.5 and not junk and jp >= 8 and (re.search(r"[。！？]", t) or chars >= 60)
        heading = not prose and ratio >= 0.6 and not junk and 6 <= chars <= 60
        info.append({"text": t, "prose": bool(prose), "heading": heading, "chars": chars})
    # "Ask the site / AI" boxes: "文春オンライン に聞いてください" followed by sample questions ending in ？.
    # They look like prose, but aren't the article (on Bunshun they became the first part of the lesson).
    widget = False
    for x in info:
        if WIDGET.search(x["text"]) and x["chars"] < 40:
            widget, x["prose"], x["heading"] = True, False, False
        elif widget and re.search(r"[？?]$", x["text"]) and x["chars"] < 80:
            x["prose"] = x["heading"] = False
        else:
            widget = False
    # the article = the run of prose lines (gaps of up to 4 other lines allowed) holding the most Japanese
    best, run, best_len, run_len, gap = (0, -1), None, 0, 0, 0
    for i, x in enumerate(info):
        if x["prose"]:
            if run is None:
                run, run_len = [i, i], 0
            run[1] = i
            run_len += x["chars"]
            gap = 0
            if run_len > best_len:
                best, best_len = tuple(run), run_len
        elif run is not None:
            gap += 1
            if gap > 4:
                run, gap = None, 0
    a, b = best
    while a > 0 and b >= a and info[a - 1]["heading"] and best[0] - a < 2:
        a -= 1  # a subheading right above the first paragraph belongs to the article
    out = []
    for i, x in enumerate(info):
        inside = a <= i <= b
        kind = "body" if x["prose"] and inside else "heading" if x["heading"] and inside else \
            "prose" if x["prose"] else "other"
        out.append({"text": x["text"], "kind": kind})
    # title guess: the longest heading-like line before the article starts
    heads = [x["text"] for x in info[:a] if x["heading"] and x["chars"] >= 10]
    title = max(heads, key=len) if heads else ""
    return {"lines": out, "title": re.sub(r"\s*[|｜].*$", "", title)[:60],
            "body_chars": sum(x["chars"] for x, o in zip(info, out) if o["kind"] == "body")}


def furi_parts(surface: str, reading: str) -> list:
    """行き + いき -> [{t:行, r:い}, {t:き}]: ruby only over the kanji."""
    if not reading or not KANJI.search(surface) or hira(surface) == reading:
        return [{"t": surface}]
    s, r = surface, reading
    pre = ""
    while s and r and not KANJI.match(s[0]) and hira(s[0]) == r[0]:
        pre += s[0]; s, r = s[1:], r[1:]
    post = ""
    while s and r and not KANJI.match(s[-1]) and hira(s[-1]) == r[-1]:
        post = s[-1] + post; s, r = s[:-1], r[:-1]
    parts = []
    if pre:
        parts.append({"t": pre})
    parts.append({"t": s, "r": r} if r else {"t": s})
    if post:
        parts.append({"t": post})
    return parts


def tokens(sentence: str) -> list:
    if not TAGGER:
        return [{"s": sentence, "r": "", "parts": [{"t": sentence}]}]
    out = []
    for w in TAGGER(sentence):
        kana = getattr(w.feature, "kana", None) or ""
        r = hira(kana) if KANJI.search(w.surface) else ""
        out.append({"s": w.surface, "r": r, "lemma": getattr(w.feature, "lemma", "") or "",
                    "pos": getattr(w.feature, "pos1", "") or "", "pos2": getattr(w.feature, "pos2", "") or "",
                    "whole": getattr(w.feature, "jmpos", None),
                    "parts": furi_parts(w.surface, r)})
        # keep the whitespace between tokens (fugashi drops it)
        if w.white_space:
            out[-1]["ws"] = w.white_space
    return out


def say_kana(text: str, known: dict = None) -> str:
    """How it sounds, in hiragana (は->わ, とうきょう->とおきょお), punctuation dropped. Used to score speech.
    known: surface -> reading for words whose reading was fixed in the lesson (実 -> み)."""
    if not TAGGER:
        return PUNCT.sub("", hira(text))
    out = []
    for w in TAGGER(text):
        p = getattr(w.feature, "pron", None)
        if known and w.surface in known:
            p = known[w.surface]
        out.append(p if p and p != "*" else w.surface)
    return long_vowels(PUNCT.sub("", hira("".join(out)).replace("ー", "－")).replace("－", "ー"))


_VOWEL = {}
for _row, _v in (("あかさたなはまやらわがざだばぱぁゃ", "あ"), ("いきしちにひみりぎじぢびぴぃ", "い"),
                 ("うくすつぬふむゆるぐずづぶぷぅゅ", "う"), ("えけせてねへめれげぜでべぺぇ", "え"),
                 ("おこそとのほもよろをごぞどぼぽぉょ", "お")):
    for _c in _row:
        _VOWEL[_c] = _v


def long_vowels(k: str) -> str:
    """とーきょー / とうきょう / おう / えい all spell the same sound: write long vowels one way."""
    out = ""
    for c in k:
        v = _VOWEL.get(out[-1], "") if out else ""
        if c == "ー" or (c == "う" and v == "お") or (c == "い" and v == "え"):
            c = v
        out += c
    return out


def compare_speech(target: str, heard: str, toks=None) -> dict:
    """Score how much of the target was heard, and mark which tokens were missed."""
    toks = toks or tokens(target)
    known = {t["s"]: t["r"] for t in toks if t.get("fixed")}
    spans, t_kana = [], ""
    for i, t in enumerate(toks):
        # a fixed reading is used as is (a merged ruby token like 首肯く would split again in the tagger)
        k = long_vowels(PUNCT.sub("", hira(t["r"]))) if t.get("fixed") and t.get("r") else say_kana(t["s"], known)
        spans.append((len(t_kana), len(t_kana) + len(k), i))
        t_kana += k
    h_kana = say_kana(heard, known)
    sm = difflib.SequenceMatcher(None, t_kana, h_kana, autojunk=False)
    hit = [False] * len(t_kana)
    for a, b, n in sm.get_matching_blocks():
        for j in range(a, a + n):
            hit[j] = True
    marks = []
    for a, b, i in spans:
        if b == a:
            marks.append({"s": toks[i]["s"], "ok": True})
        else:
            marks.append({"s": toks[i]["s"], "ok": sum(hit[a:b]) / (b - a) >= 0.6, "hit": round(sum(hit[a:b]) / (b - a), 2)})
    matched = sum(hit)
    recall = matched / len(t_kana) if t_kana else 0
    precision = matched / len(h_kana) if h_kana else 0
    score = round(100 * (2 * recall * precision / (recall + precision)) if recall + precision else 0)
    return {"score": score, "target_kana": t_kana, "heard_kana": h_kana, "marks": marks}


# ---------------------------------------------------------------- dictionary (JMdict, since 2026-12-07)
# JMdict by the Electronic Dictionary Research and Development Group (EDRDG), CC BY-SA 4.0,
# https://www.edrdg.org/edrdg/licence.html . data/dict/jmdict.sqlite is built by tools/build_dict.py.
# Why: the model made up meanings for small grammar words (とも "(quotation)", そう "like that", 見た "saw" in 聞いて見た);
# JMdict has the right sense for each. The model now picks a sense from the dictionary instead of inventing one.
DICT_DB = os.path.join(DATA, "dict", "jmdict.sqlite")
_dict_local = threading.local()
_POS_KEYS = {"助詞": ("particle",), "助動詞": ("auxiliary",), "動詞": ("verb",), "形容詞": ("adjective (keiyoushi)", "auxiliary adjective"),
             "形状詞": ("adjectival noun",), "名詞": ("noun",), "代名詞": ("pronoun",), "副詞": ("adverb",), "連体詞": ("pre-noun",),
             "接続詞": ("conjunction",), "感動詞": ("interjection",), "接尾辞": ("suffix",), "接頭辞": ("prefix",),
             "助動詞語幹": ("auxiliary", "suffix"), "補助動詞": ("auxiliary",)}
_PLAIN = {"は", "が", "を", "に", "の", "で", "へ", "と", "も", "や", "た", "だ", "です", "ます", "て", "ば", "か", "ね", "よ", "ない"}


def _dict():
    if not os.path.exists(DICT_DB):
        return None
    c = getattr(_dict_local, "c", None)
    if c is None:
        c = _dict_local.c = sqlite3.connect(f"file:{DICT_DB}?mode=ro", uri=True)
    return c


def dict_entries(forms: list, pos1: str = "", n_entries: int = 2, n_senses: int = 4, strict: bool = False,
                 reading: str = "", prefer: str = "") -> list:
    """[(headword, [(glosses, note)])] for the first form with an entry that fits: UniDic's part of speech (only the
    senses of that part of speech are kept) and, when given, UniDic's reading (潤 read うるおい is not 閏 うるう).
    With no such form, the first form found with all its senses (nothing at all when `strict`)."""
    db = _dict()
    if not db:
        return []
    keys = _POS_KEYS.get(pos1, ())
    reading = hira(reading or "")
    first = None  # the first form's rows, used only when no form has an entry that fits
    seen = set()
    for form in [f for f in forms if f]:
        if form in seen:
            continue
        seen.add(form)
        rows = db.execute("SELECT e.kanji, e.kana, e.senses, e.common FROM form f JOIN entry e ON e.id = f.id WHERE f.form = ?",
                          (form,)).fetchall()
        if not rows:
            continue
        scored = []
        for kanji, kana, senses, common in rows:
            ss = json.loads(senses)
            fit = [x for x in ss if keys and any(k in p for p in x["pos"] for k in keys)]
            read_ok = not reading or reading in {hira(r) for r in json.loads(kana)}
            ok = (bool(fit) or not keys) and read_ok
            heads = json.loads(kanji) or json.loads(kana)
            scored.append((ok, bool(fit), common, heads[0], fit or ss, bool(prefer) and prefer in heads))
        # UniDic's own headword breaks ties (よう in ように is 様, not 用 or 酔う)
        scored.sort(key=lambda r: (not r[0], not r[1], not r[5], -r[2]))
        if not scored[0][0]:  # e.g. 見え found as 見栄 (noun) while UniDic says verb: try the next form (見える)
            first = first or scored
            continue
        first = [r for r in scored if r[0]]
        break
    if not first or (strict and not first[0][0]):
        return []
    return [(head, [("; ".join(x["gloss"][:4]), "; ".join(x["info"])[:60]) for x in ss[:n_senses]])
            for _, _, _, head, ss, _ in first[:n_entries]]


def _token_forms(w) -> list:
    f = w.feature
    lemma = (getattr(f, "lemma", "") or "").split("-")[0]
    kana = hira(getattr(f, "kanaBase", "") or getattr(f, "kana", "") or "")
    base = getattr(f, "orthBase", "") or ""
    kana = kana if kana != "*" else ""
    if f.pos1 in ("動詞", "形容詞", "助動詞"):  # inflected: the dictionary form first (見え -> 見える, いる -> 居る not 射る)
        return [lemma, base, w.surface, kana]
    return [w.surface, base, lemma, kana]


def _token_reading(w) -> str:
    r = getattr(w.feature, "kanaBase", "") or ""
    return hira(r) if r and r != "*" else ""


_KANJI_ONLY = re.compile(r"^[一-龯々]+$")


def _whole_run(toks: list, k: int):
    """(n, word, reading) when toks[k:k+n] is one word the dictionary has whole, else None.
    #107: a word UniDic splits into a kanji piece and an ending (怪しから + ん) is one word: JMdict has 怪しからん
    "outrageous", and the piece alone is another word (怪しい "suspicious"), which the tutor then taught.
    Not a verb plus its ending (押して is 押す, not the adverb "forcibly"); #109: nothing with a verb, a case particle or a
    joining particle inside (本の is "the book's", not ほんの "mere"; 所で "at the place"; 気がする, 目の前: the particle
    does its own job in the sentence); only an entry read the way the sentence reads it (二時 にじ, not
    ふたとき), except a word plus a negative ending the dictionary lists as one word (怪しからん, read あやしから by the
    tagger; the word is けしからん)."""
    w = toks[k]
    if not (KANJI.search(w.surface) and w.feature.pos1 not in ("助詞", "助動詞", "動詞", "補助記号", "空白")):
        return None
    for n in (3, 2):
        run = toks[k:k + n]
        if len(run) < n or any(x.feature.pos1 in ("補助記号", "空白") for x in run):
            continue
        last = run[-1].feature
        # a phrase with a verb or a case particle inside stays in pieces (気がする, 声をかける, 目の前, 本の): the learner
        # needs to see が/を/に/の at work, and the verb's own form
        if any(x.feature.pos1 == "動詞" or getattr(x.feature, "pos2", "") in ("格助詞", "接続助詞") for x in run):
            continue
        # で before ある is "is" (である): 感嘆する所である is "it is a thing that", not 所で "by the way"; 一人であった
        nxt = toks[k + n] if k + n < len(toks) else None
        if run[-1].surface == "で" and nxt is not None and (getattr(nxt.feature, "lemma", "") or "").split("-")[0] in ("有る", "ある"):
            continue
        joined = "".join(x.surface for x in run)
        rd = hira("".join((getattr(x.feature, "kana", None) or x.surface) for x in run))
        if dict_entries([joined], reading=rd, strict=True, n_entries=1, n_senses=1):
            return n, joined, rd
        neg = last.pos1 == "助動詞" and (getattr(last, "lemma", "") or "").split("-")[0] in ("ぬ", "ない", "ず")
        if neg and any(e[0] == joined for e in dict_entries([joined], n_entries=1, n_senses=1)):
            row = _dict().execute("SELECT e.kana FROM form f JOIN entry e ON e.id = f.id WHERE f.form = ?", (joined,)).fetchone()
            return n, joined, hira(json.loads(row[0])[0]) if row else rd
    return None


def _token_entries(toks: list, k: int, **kw) -> tuple:
    """(entries, tokens used) for toks[k]. A run of bare kanji tokens is tried as one word first: UniDic cuts words it
    doesn't know into single kanji (仰向 -> 仰 + 向), and JMdict often has the word (仰向け)."""
    w = toks[k]
    run = _whole_run(toks, k)
    if run:
        ents = [e for e in dict_entries([run[1]], reading=run[2], **kw) if e[0] == run[1]]
        if ents:
            return ents, run[0]
    if _KANJI_ONLY.match(w.surface):
        for n in (3, 2):
            run = toks[k:k + n]
            if len(run) == n and all(_KANJI_ONLY.match(x.surface) for x in run):
                joined = "".join(x.surface for x in run)
                nxt = toks[k + n].surface if k + n < len(toks) else ""
                forms = [joined] + ([joined + nxt[0]] if nxt and re.match(r"[ぁ-ん]", nxt) else [])
                ents = dict_entries(forms, **kw) or dict_entries([joined + "け", joined + "き"], **kw)
                if ents:
                    return ents, n
        if w.feature.pos1 == "名詞" and not dict_entries([w.surface]):
            # an old spelling with the okurigana left off, which UniDic reads as another word (潤 as 閏 うるう, where
            # the text means 潤い): try the common nouns written with this kanji plus one kana
            rows = _dict().execute("SELECT DISTINCT f.form FROM form f JOIN entry e ON e.id = f.id WHERE f.form LIKE ? "
                                   "AND e.common = 1", (w.surface + "_",)).fetchall()
            ents = dict_entries([f for (f,) in rows if re.match(r"[ぁ-ん]", f[-1])], "名詞", strict=True, **kw)
            if ents:
                return ents, 1
    prev = toks[k - 1].surface if k > 0 else ""
    return dict_entries(_token_forms(w), _pos_key(w, prev), reading=_token_reading(w),
                        prefer=(getattr(w.feature, "lemma", "") or "").split("-")[0], **kw), 1


def _pos_key(w, prev: str = "") -> str:
    """UniDic's part of speech as a _POS_KEYS key. よう in ように is a 形状詞 that works as an ending (様, not 酔う); a
    helper verb right after て (聞いて見た, 坐っている) is the auxiliary sense (見る = try, いる = be ...-ing)."""
    pos2 = getattr(w.feature, "pos2", "")
    if pos2 == "助動詞語幹":
        return "助動詞語幹"
    if w.feature.pos1 == "動詞" and pos2 == "非自立可能" and prev in ("て", "で"):
        return "補助動詞"
    return w.feature.pos1


def dict_line(word: str, context: str = "") -> str:
    """One line of dictionary senses for a word as it is used in `context` (a sentence), for the tutor or a card."""
    if not word or not _dict():
        return ""
    bare = word.strip("〜~～ ")
    ents = []
    if TAGGER:
        toks = [w for w in TAGGER(bare) if w.feature.pos1 not in ("補助記号",)]
        line, at = toks, 0  # the token list the word sits in, and where it starts
        if context and toks:  # the word's tokens as tagged in its sentence (part of speech depends on context)
            ctx = [w for w in TAGGER(context)]
            for k in range(len(ctx)):
                if "".join(x.surface for x in ctx[k:k + len(toks)]) == "".join(x.surface for x in toks):
                    toks, line, at = ctx[k:k + len(toks)], ctx, k
                    break
        content = [k for k, w in enumerate(toks) if w.surface not in _PLAIN] or list(range(len(toks)))
        if content:
            w = toks[content[0]]
            prev = line[at + content[0] - 1].surface if at + content[0] > 0 else ""
            # the whole word first, but only an entry of the part of speech (and reading) it has here (とも the
            # particle, not 友), then its main token's dictionary form (死にます -> 死ぬ, 見え -> 見える)
            ents = dict_entries([bare], _pos_key(w, prev), strict=True, n_entries=1,
                                reading=_token_reading(w) if len(toks) == 1 else "",
                                prefer=(getattr(w.feature, "lemma", "") or "").split("-")[0])
            if not ents and len(toks) > 1:  # #107: a split word that is a headword as a whole (怪しからん), any part of speech
                ents = [e for e in dict_entries([bare], n_entries=1) if e[0] == bare]
            if not ents:
                ents = _token_entries(line, at + content[0], n_entries=1)[0]
                # and the grammar ending the item is about (死にますとも: とも, 云いながら: ながら, ようにして: よう)
                gram = [k for k in content[1:] if toks[k].feature.pos1 in ("助詞", "助動詞")
                        or _pos_key(toks[k], toks[k - 1].surface) in ("助動詞語幹", "補助動詞")]
                if ents and gram:
                    more = _token_entries(line, at + gram[-1], n_entries=1)[0]
                    if more and more[0][0] != ents[0][0]:
                        ents = ents + more
    ents = ents or dict_entries([bare])
    out = []
    for head, ss in ents[:2]:  # each entry gets its share of the room, so a grammar ending isn't cut off
        line = f"{head}: " + " | ".join(f"{k + 1}) {g}" + (f" [{note}]" if note else "") for k, (g, note) in enumerate(ss))
        out.append(line[:420 // len(ents[:2])])
    return " // ".join(out)


def dict_block(sents: list) -> str:
    """Dictionary senses for the words of some sentences, for the model to choose from (prepare and plan prompts)."""
    if not TAGGER or not _dict():
        return ""
    lines = []
    for x in sents:
        seen, rows = set(), []
        toks = list(TAGGER(x["ja"]))
        k = 0
        while k < len(toks):
            w = toks[k]
            if (w.feature.pos1 in ("補助記号", "空白") or w.surface in _PLAIN or w.surface in seen
                    or not re.search(r"[ぁ-んァ-ン一-龯]", w.surface)):
                k += 1
                continue
            ents, n = _token_entries(toks, k, n_entries=1, n_senses=3)
            surface = "".join(t.surface for t in toks[k:k + n])
            seen.add(surface)
            k += n
            # plain nouns found as written are left out to keep the prompt short: the measured gloss errors were all
            # grammar words and endings, never nouns (kept: nouns UniDic cut up or misread, like 仰向 and 潤)
            if n == 1 and w.feature.pos1 in ("名詞", "代名詞") and dict_entries([w.surface], w.feature.pos1, strict=True):
                continue
            if ents:
                head, ss = ents[0]
                rows.append(f"  {surface} ({head}): " + " | ".join(g + (f" [{note}]" if note else "") for g, note in ss))
        if rows:
            lines.append(f"{x['ja']}\n" + "\n".join(rows[:20]))
    return ("\n\nDICTIONARY (JMdict) senses of the words, in UniDic's part of speech. For glosses and meanings, PICK the "
            "sense that fits the sentence; don't invent one when a listed sense fits. Grammar words matter most: a particle "
            "at the end of a statement, a verb used after て (見る = try), an ending like そう (= looks like). The headword in "
            "brackets is the dictionary's spelling, for meaning only: spell every word with THE TEXT's kanji or kana (云う "
            "not 言う, とうてい not 到底, 潤 not 潤い), but give verbs and adjectives in their full dictionary form as "
            "usual (包む, not the stem 包ま).\n" + "\n".join(lines)) if lines else ""


# ---------------------------------------------------------------- lesson history
HISTORY = os.path.join(DATA, "history")


def history_add(d: dict) -> dict:
    if sim_run():
        return {"ok": True}
    tid = re.sub(r"[^\w-]", "", str(d.get("text_id", ""))) or "_none"
    rows = [r for r in (d.get("entries") or []) if isinstance(r, dict)][:50]
    if rows:
        os.makedirs(HISTORY, exist_ok=True)
        with lock, open(os.path.join(HISTORY, tid + ".jsonl"), "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: (str(v)[:600] if isinstance(v, str) else v) for k, v in r.items()}, ensure_ascii=False) + "\n")
    return {"ok": True}


def history_get(d: dict) -> dict:
    tid = re.sub(r"[^\w-]", "", str(d.get("text_id", ""))) or "_none"
    fn = os.path.join(HISTORY, tid + ".jsonl")
    if not os.path.exists(fn):
        return {"entries": []}
    with open(fn, encoding="utf-8") as f:
        lines = f.readlines()[-int(d.get("limit", 600)):]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return {"entries": out}


# ---------------------------------------------------------------- pitch accent (dictionary)
_SMALLK = set("ゃゅょぁぃぅぇぉゎ")


def morae(k: str) -> list:
    out = []
    for c in k:
        if c in _SMALLK and out:
            out[-1] += c
        else:
            out.append(c)
    return out


def _acc_rule(con: str, prev_pos: str):
    """UniDic aConType of a particle or ending, for the word before it: ('F4', 1) etc., or None."""
    for part in (con or "").split(","):
        m = re.match(r"(?:(\S+?)%)?(F\d)(?:@(-?\d+))?", part.strip())
        if m and (not m.group(1) or m.group(1) == prev_pos):
            return m.group(2), int(m.group(3) or 0)
    return None


def _acc_high(acc: int, n: int) -> list:
    """High/low per mora for a phrase of n morae whose pitch falls after mora acc (0: never, 平板)."""
    acc = min(acc, n)
    return ([False] + [True] * (n - 1) if acc == 0 else [True] + [False] * (n - 1) if acc == 1 else
            [False] + [True] * (acc - 1) + [False] * (n - acc))


# ---------------------------------------------------------------- numbers, read aloud
# The tagger gives digits no reading, so accent() dropped them and the voice said 「9時15分です」 as 「じ ふんです」
# (found on the probe, 2026-12-12). A number is read here, together with the counter after it when the counter
# changes the sound (いっぷん, さんぼん, よじ). Counters not listed keep the tagger's reading after the plain number.
_DIG = "ぜろ いち に さん よん ご ろく なな はち きゅう".split()


def _num4(n: int) -> str:
    """0 < n < 10000 in kana, with the sound changes of 百 and 千 (さんびゃく, はっせん)."""
    th, hu, te, on = n // 1000, n // 100 % 10, n // 10 % 10, n % 10
    out = ""
    if th:
        out += {1: "せん", 3: "さんぜん", 8: "はっせん"}.get(th, _DIG[th] + "せん")
    if hu:
        out += {1: "ひゃく", 3: "さんびゃく", 6: "ろっぴゃく", 8: "はっぴゃく"}.get(hu, _DIG[hu] + "ひゃく")
    if te:
        out += ("" if te == 1 else _DIG[te]) + "じゅう"
    if on:
        out += _DIG[on]
    return out


def num_kana(n: int) -> str:
    if n == 0:
        return "ぜろ"
    out, units = "", ["", "まん", "おく", "ちょう"]
    for k in range(3, -1, -1):
        g = n // 10 ** (4 * k) % 10000
        if g:
            out += ("いっ" if g == 1 and k == 3 else _num4(g)) + units[k] if k else _num4(g)
    return out


def _gem(n: int) -> str:
    """The number with its last sound cut short before a counter that doubles the next consonant (いっ, ろっ, はっ, じゅっ,
    ひゃっ). '' when it doesn't change."""
    s = num_kana(n)
    for a, b in (("いち", "いっ"), ("ろく", "ろっ"), ("はち", "はっ"), ("じゅう", "じゅっ"), ("ひゃく", "ひゃっ")):
        if s.endswith(a):
            return s[: -len(a)] + b
    return ""


def num_counter(n: int, c: str):
    """Kana for number n with counter c when the pair has its own sound, else None."""
    s, g, last = num_kana(n), _gem(n), n % 10
    h_row = {"分": ("ふん", "ぷん", "ぷん"), "本": ("ほん", "ぽん", "ぼん"), "匹": ("ひき", "ぴき", "びき"), "杯": ("はい", "ぱい", "ばい")}
    if c in h_row:
        plain, gemmed, after3 = h_row[c]
        if g:
            return g + gemmed
        if last == 3 or (c == "分" and last == 4):  # さんぼん, さんぷん, よんぷん
            return s + after3
        return s + plain
    k_row = {"回": "かい", "個": "こ", "階": "かい", "歳": "さい", "冊": "さつ", "か月": "かげつ", "ヶ月": "かげつ", "カ月": "かげつ"}
    if c in k_row:
        if n == 20 and c == "歳":
            return "はたち"
        if c == "階" and last == 3:
            return s + "がい"
        return (g or s) + k_row[c]
    if c in ("時", "年", "円", "人", "月"):
        if c == "人" and n in (1, 2):
            return {1: "ひとり", 2: "ふたり"}[n]
        if c == "月" and not 1 <= n <= 12:
            return None
        tail = {"時": "じ", "年": "ねん", "円": "えん", "人": "にん", "月": "がつ"}[c]
        if s.endswith("よん"):
            s = s[:-2] + ("し" if c == "月" else "よ")
        if c in ("時", "月") and s.endswith("なな"):
            s = s[:-2] + "しち"
        if c in ("時", "月") and s.endswith("きゅう"):
            s = s[:-3] + "く"
        return s + tail
    if c == "日":
        days = {2: "ふつか", 3: "みっか", 4: "よっか", 5: "いつか", 6: "むいか", 7: "なのか", 8: "ようか", 9: "ここのか",
                10: "とおか", 14: "じゅうよっか", 20: "はつか", 24: "にじゅうよっか"}
        return days.get(n, s + "にち")
    return None


_READ_FIX = {"私": ("わたし", "0"), "日本": ("にほん", "2")}


def accent(text: str) -> list:
    """Dictionary pitch accent (Tokyo, from UniDic) of each phrase of `text`: [{s, morae[], high[], drop}], drop = the
    mora after which the pitch falls (0 = never: 平板). A phrase = a content word plus the particles and endings after it.
    Rough: the word's own accent and the dictionary's joining rules (ます moves the fall: しにま↓す); no sentence intonation."""
    if not TAGGER or not text.strip():
        return []
    phrases = []
    toks, skip = list(TAGGER(text)), False
    for i, w in enumerate(toks):
        if skip:
            skip = False
            continue
        f = w.feature
        pron = hira(getattr(f, "pron", "") or getattr(f, "kana", "") or "")
        pron = "" if pron == "*" else pron
        mo = morae(pron) if pron else []
        pos = getattr(f, "pos1", "") or ""
        digits = unicodedata.normalize("NFKC", w.surface)
        if not mo and digits.isdigit() and len(digits) <= 16:  # a number: its own phrase, with its counter (see num_counter)
            n, nxt = int(digits), toks[i + 1] if i + 1 < len(toks) else None
            c = nxt.surface if nxt is not None else ""
            both, two = (num_counter(n, c) if c else None), False
            if both is None and nxt is not None and c + (toks[i + 2].surface if i + 2 < len(toks) else "") in ("か月", "ヶ月", "カ月"):
                both, c, two = num_counter(n, "か月"), c + toks[i + 2].surface, True  # か + 月 as two tokens
            s = w.surface
            if both:
                kana, s, skip = both, s + c, True
                if two:
                    toks.pop(i + 2)
            else:
                kana = num_kana(n)
            phrases.append({"s": s, "morae": list(morae(kana)), "accs": [], "pos": "名詞"})
            continue
        if not mo:
            continue
        # UniDic (lite) readings that are rarely the spoken ones: 私 as わたくし, 日本 as にっぽん (and 日本人 as
        # にっぽんにん). The voice said them that way (found on the probe, 2026-12-12).
        fix = _READ_FIX.get(w.surface) if pos == "代名詞" or w.surface != "私" else None
        a_type = getattr(f, "aType", "*")
        if fix:
            pron, mo, a_type = fix[0], list(morae(fix[0])), fix[1]
        elif w.surface == "人" and pron == "にん" and phrases and phrases[-1]["s"].endswith("日本"):
            pron, mo = "じん", ["じ", "ん"]
        # UniDic lists every accepted accent, most usual first: もう "0,1" (flat, or falling after も). All are kept:
        # strict pitch passes any of them (21:2x: the judge took only the first and wanted もう flat).
        a_all = [int(x) for x in str(a_type or "*").split(",") if x.strip().isdigit()]
        if pos in ("助詞", "助動詞") and phrases:
            ph = phrases[-1]
            r = _acc_rule(str(getattr(f, "aConType", "") or ""), ph["pos"])
            n0 = len(ph["morae"])
            if r:
                kind_, n = r
                for k_, acc in enumerate(ph["accs"]):
                    if kind_ == "F2" and acc == 0 and n:
                        acc = n0 + n
                    elif kind_ == "F3" and acc != 0 and n:
                        acc = n0 + n
                    elif kind_ == "F4" and n:
                        acc = n0 + (n if n > 0 else len(mo) + n + 1)
                    elif kind_ == "F5":
                        acc = 0
                    ph["accs"][k_] = acc
            ph["morae"] += mo
            ph["s"] += w.surface
            continue
        phrases.append({"s": w.surface, "morae": list(mo), "accs": a_all, "pos": pos})
    out = []
    _high = _acc_high
    for ph in phrases:
        n, accs = len(ph["morae"]), list(dict.fromkeys(ph["accs"]))
        if not accs:
            out.append({"s": ph["s"], "morae": ph["morae"], "high": [], "drop": 0, "known": False, "alts": []})
            continue
        highs = [_high(a, n) for a in accs]
        alts = [{"high": h, "drop": min(a, n)} for a, h in zip(accs[1:], highs[1:]) if h != highs[0]]
        out.append({"s": ph["s"], "morae": ph["morae"], "high": highs[0], "drop": min(accs[0], n), "known": True, "alts": alts})
    return out


# ---------------------------------------------------------------- local listening (hear.py)
# Chrome listens for one language, so a Japanese word inside an English answer came back as "moshinemas". hear.py
# (its own process, Whisper on this PC) reads the same audio as English and as Japanese; here the Japanese reading is
# matched by sound against the words of the part being studied, and each answer is kept in data/answers/ so what was
# said can be checked against what was heard. Kept for good (#156): a row can only be judged again if its sound is there.
HEAR = "http://127.0.0.1:7221"
HEAR_VENV = os.path.join(HERE, ".venv-hear", "Scripts", "python.exe")  # its own Python: faster-whisper + CUDA libraries
HEAR_PY = os.environ.get("JT_HEAR_PY") or (HEAR_VENV if os.path.isfile(HEAR_VENV) else r"C:\Python314\python.exe")
ANSWERS = os.path.join(DATA, "answers")
CONTENT_POS = ("名詞", "動詞", "形容詞", "副詞", "形状詞", "代名詞", "連体詞", "感動詞")
_hear_tried = 0.0


def hear_state():
    try:
        return json.loads(urllib.request.urlopen(HEAR + "/", timeout=1).read())
    except Exception:  # noqa: BLE001
        return None


def hear_start():
    """Start hear.py if it isn't answering (at most one try per 30 s). It stops by itself when this server is gone."""
    global _hear_tried
    if time.time() - _hear_tried < 30 or not os.path.isfile(HEAR_PY):
        return
    _hear_tried = time.time()
    try:
        err = open(os.path.join(DATA, "hear.err.log"), "ab")
        # this server runs on a venv's Python; the venv marker must not follow the child or it looks for its
        # packages (numpy, faster-whisper) in that venv and finds none
        env = {k: v for k, v in os.environ.items() if k not in ("__PYVENV_LAUNCHER__", "VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
        # faster-whisper was installed from inside the Claude app, so Windows keeps it in that app's private copy of
        # AppData\Roaming, which a normally started Python cannot see (found 2026-12-07). Point the child at it.
        import glob
        real = os.path.join(os.environ.get("APPDATA", ""), "Python", "Python314", "site-packages")
        if HEAR_PY != HEAR_VENV and not os.path.isdir(os.path.join(real, "faster_whisper")):
            for c in glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Packages", "Claude_*", "LocalCache", "Roaming",
                                            "Python", "Python314", "site-packages")):
                if os.path.isdir(os.path.join(c, "faster_whisper")):
                    env["PYTHONPATH"] = c
        subprocess.Popen([HEAR_PY] + (["-I"] if HEAR_PY == HEAR_VENV else []) + [os.path.join(HERE, "hear.py")], cwd=HERE, stdin=subprocess.DEVNULL, env=env,
                         stdout=subprocess.DEVNULL, stderr=err, creationflags=0x08000000 | 0x00000200)  # no window, own group
        log.info("hear: started")
    except Exception:  # noqa: BLE001
        log.exception("hear: could not start")


def hear_health() -> dict:
    st = hear_state()
    if not st:
        hear_start()
        return {"on": False, "why": "starting" if os.path.isfile(HEAR_PY) else "no Python with Whisper found"}
    return {"on": bool(st.get("ready")), "why": st.get("error") or ("" if st.get("ready") else "loading"),
            "model": st.get("model"), "device": st.get("device"), "last_ms": st.get("last_ms"), "answers": st.get("answers")}


def _span_p(words, a, b):
    """Mean word confidence of the reading between seconds a and b (None when no word falls there)."""
    ps = [w["p"] for w in words if w["e"] > a and w["s"] < b]
    return round(sum(ps) / len(ps), 2) if ps else None


_ROMA = {}
for _k, _r in zip("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉ",
                  "a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no ha hi fu he ho ma mi mu me mo ya yu yo ra ri ru re ro wa o n "
                  "ga gi gu ge go za ji zu ze zo da ji zu de do ba bi bu be bo pa pi pu pe po a i u e o".split()):
    _ROMA[_k] = _r
for _k, _r in (("き", "ky"), ("ぎ", "gy"), ("し", "sh"), ("じ", "j"), ("ち", "ch"), ("に", "ny"), ("ひ", "hy"), ("び", "by"), ("ぴ", "py"), ("み", "my"), ("り", "ry")):
    for _y, _v in (("ゃ", "a"), ("ゅ", "u"), ("ょ", "o")):
        _ROMA[_k + _y] = _r + _v


def _squash(x: str) -> str:
    """Letters only, doubled letters and long vowels written once, the silent u of -masu/-desu dropped: two spellings
    of the same sounds come out close ("Mou shi ni masu" and "moshinimasu" both -> moshinimas)."""
    x = re.sub(r"[^a-z]", "", x.lower()).replace("ou", "o").replace("ei", "e")
    x = re.sub(r"(.)\1+", r"\1", x)
    return x[:-1] if x.endswith("su") else x


def romaji(kana: str) -> str:
    """Hiragana (as say_kana writes it) -> rough letters, for matching by sound against an English reading."""
    out, i = "", 0
    while i < len(kana):
        if kana[i:i + 2] in _ROMA:
            out += _ROMA[kana[i:i + 2]]; i += 2
        else:
            out += _ROMA.get(kana[i], ""); i += 1  # っ and ー add nothing: doubles are squashed anyway
    return _squash(out)


def said_words(doc: dict, start: int, end: int, ja: dict, en: dict) -> list:
    """Words and phrases of this part that the learner said in Japanese, longest first. Two ways in:
    - by kana, in the Japanese reading and in any Japanese writing inside the English reading;
    - by letters, where the English reading wrote a Japanese word the way it sounded ("Udegumi", "Mou shi ni masu").
    A kana match from the Japanese reading is checked against the English reading of the same seconds: where that
    was sure of itself he was speaking English and the Japanese reading is only a translation, so it is dropped."""
    ja, en = ja or {}, en or {}
    en_text = en.get("text", "")
    readings = [("ja", ja.get("text", ""))] + [("en", m) for m in re.findall(r"[぀-ヿ㐀-鿿々ー]+", en_text)]
    cands = {}
    for i in range(start, end):
        sent = doc["sentences"][i]
        toks = sent.get("tokens") or tokens(sent["ja"])
        known = {t["s"]: t["r"] for t in toks if t.get("fixed")}
        ks = [(long_vowels(PUNCT.sub("", hira(t["r"]))) if t.get("fixed") and t.get("r") else say_kana(t["s"], known)) for t in toks]
        for a in range(len(toks)):
            if not ks[a] or toks[a].get("pos") in ("助詞", "助動詞"):
                continue
            k = ""
            for b in range(a, min(a + 6, len(toks))):
                if not ks[b]:
                    break
                k += ks[b]
                run = toks[a:b + 1]
                if any(t.get("pos") in CONTENT_POS for t in run) and len(k) >= 2:
                    cands.setdefault(k, ("".join(t["s"] for t in run), i, b - a + 1))
    out = []
    jw, ew = ja.get("words") or [], en.get("words") or []
    # ---- by kana
    for src, heard in readings:
        hk = say_kana(heard)
        if len(hk) < 2:
            continue
        found = []
        for k, (surface, i, ntok) in cands.items():
            if len(k) < 3 and not (KANJI.search(surface) and surface in heard):
                continue
            pos = hk.find(k)
            if pos >= 0:
                found.append((1.0, len(k), pos, k, surface, i))
            elif len(k) >= 4 and ntok <= 3 and sum(c in hk for c in k) >= 0.7 * len(k):  # near miss: one sound off
                best = (0.0, 0)
                for L in (len(k) - 1, len(k), len(k) + 1):
                    for q in range(0, max(1, len(hk) - L + 1)):
                        r = difflib.SequenceMatcher(None, k, hk[q:q + L], autojunk=False).ratio()
                        if r > best[0]:
                            best = (r, q)
                if best[0] >= 0.8:
                    found.append((round(best[0], 2), len(k), best[1], k, surface, i))
        found.sort(key=lambda f: (-f[1], -f[0]))
        # where each word of the Japanese reading sits in hk (its own kana length, scaled), to turn a match into seconds
        wk = [len(say_kana(w["w"])) for w in jw]
        scale, acc, spans = (len(hk) / sum(wk)) if sum(wk) else 0, 0, []
        for n_ in wk:
            spans.append((acc * scale, (acc + n_) * scale)); acc += n_
        # a Japanese reading with English words left in it is writing down what it hears, not translating
        literal = bool(re.search(r"[A-Za-z]{3,}", heard))
        used = [False] * len(hk)
        for sc, n, pos, k, surface, i in found:
            if any(used[pos:pos + n]):
                continue
            for j in range(pos, min(len(hk), pos + n)):
                used[j] = True
            item = {"ja": surface, "kana": k, "score": sc, "sentence": i, "how": "kana", "p_ja": None, "p_en": None, "kept": True}
            if src == "ja":
                hit = [w for w, (x, y) in zip(jw, spans) if y > pos and x < pos + n]
                a, b = (hit[0]["s"] - 0.15, hit[-1]["e"] + 0.15) if hit else (0.0, 0.0)
                item["p_ja"] = round(sum(w["p"] for w in hit) / len(hit), 2) if hit else None
                item["p_en"] = _span_p(ew, a, b)
                # Kept when the Japanese reading was writing down what it heard (literal), or was itself sure of these
                # words, or the English reading was unsure / wrote Japanese itself in those seconds. Dropped when the
                # English reading was sure there: he was speaking English and the Japanese is the reader's translation.
                en_there = "".join(w["w"] for w in ew if w["e"] > a and w["s"] < b)
                sure_en = item["p_en"] is not None and item["p_en"] >= SAID_EN_SURE and not JP_CHAR.search(en_there)
                item["kept"] = literal or (item["p_ja"] or 0) >= SAID_JA_SURE or not sure_en
            out.append(item)
    # ---- by letters, in the English reading
    lw = [(n, _squash(w["w"]), w["p"]) for n, w in enumerate(ew) if re.fullmatch(r"[A-Za-z'.,!?\-]+", w["w"])]
    lw = [x for x in lw if x[1]]
    wins = []
    for a in range(len(lw)):
        for b in range(a, min(a + 4, len(lw))):
            if lw[b][0] - lw[a][0] != b - a:
                break  # not next to each other
            wins.append((a, b, "".join(x[1] for x in lw[a:b + 1]), sum(x[2] for x in lw[a:b + 1]) / (b - a + 1)))
    found = []
    for k, (surface, i, ntok) in cands.items():
        r = romaji(k)
        if len(r) < 5 or ntok > 4:
            continue
        for a, b, letters, p in wins:
            if not 0.7 <= len(letters) / len(r) <= 1.4:
                continue
            sc = difflib.SequenceMatcher(None, r, letters, autojunk=False).ratio()
            # sound-alike and the reader unsure of those words, or a near-exact spelling
            if sc >= 0.9 or (sc >= ROMA_NEAR and p < ROMA_UNSURE):
                found.append((round(sc, 2), len(r), a, b, k, surface, i, round(p, 2)))
    found.sort(key=lambda f: (-f[0], -f[1]))
    used = set()
    for sc, n, a, b, k, surface, i, p in found:
        if used & set(range(a, b + 1)) or any(surface in o["ja"] or o["ja"] in surface for o in out if o["kept"]):
            continue
        used |= set(range(a, b + 1))
        out.append({"ja": surface, "kana": k, "score": sc, "sentence": i, "how": "letters", "p_ja": None, "p_en": p, "kept": True,
                    "as": " ".join(ew[lw[j][0]]["w"] for j in range(a, b + 1))})
    # one entry per thing said: of two kept matches that share three kana in a row, the better (then the longer) stays
    kept = sorted((o for o in out if o["kept"]), key=lambda o: (-o["score"], -len(o["kana"])))
    for n_, o in enumerate(kept):
        for q in kept[:n_]:
            m = difflib.SequenceMatcher(None, o["kana"], q["kana"], autojunk=False).find_longest_match()
            if not q.get("inside") and m.size >= min(3, len(o["kana"]), len(q["kana"])):
                o["kept"] = False; o["inside"] = True
                break
    return [o for o in out if not o.get("inside")][:12]


SAID_EN_SURE = 0.8   # a kana match is dropped when the English reading of those seconds was at least this sure ...
SAID_JA_SURE = 0.65  # ... unless the Japanese reading was at least this sure of the words itself
ROMA_NEAR = 0.75     # letters: how close a sound-alike must be ...
ROMA_UNSURE = 0.85   # ... when the English reader's confidence in those words was below this


_STOCK = ("ご視聴ありがとうございました", "次の動画でお会いしましょう", "チャンネル登録", "最後までご視聴")
_LOOP_CH = re.compile(r"(.)\1{7,}")
_LOOP_RUN = re.compile(r"(.{1,6}?)\1{3,}")


def cleaned_reading(t: str) -> str:
    """'' for a local reading that is a known hallucination: a letter repeated 8+ times, a short piece repeated 4+ times
    in a row, or a stock video line. Otherwise t as it was."""
    t = (t or "").strip()
    if not t or _LOOP_CH.search(t) or _LOOP_RUN.search(t.replace(" ", "")) or any(s in t for s in _STOCK):
        return ""
    return t


PROBE_SAID = os.path.join(HERE, "data", "probe_said")  # the probe's recall answers as sound, kept (for good, #156) to check the judge


_EN_STOP = {"to", "a", "an", "the", "be", "of", "one's", "someone", "something", "etc", "or", "in", "on", "for", "it", "is",
            "and", "with", "by", "at", "as", "that", "this", "its", "like", "kind", "sort", "thing", "um", "uh", "i", "you",
            "think", "maybe", "means", "mean", "word", "esp", "e.g", "not", "very", "some", "get", "do", "have"}


def _en_root(t):
    """like / liking / liked -> lik; pass / passes -> pass: one ending off, then a final e."""
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[:-len(suf)]
            break
    return t[:-1] if t.endswith("e") and len(t) > 3 else t


def _en_same(a, b):
    """Two English words, one meaning: write / writing, pass / passes, book / books, like / liking."""
    if a == b or _en_root(a) == _en_root(b) or _EN_SOUND.get(a, a) == _EN_SOUND.get(b, b):
        return True
    lo, hi = sorted((a, b), key=len)
    if len(lo) <= 3:
        return hi in (lo + "s", lo + "es")
    p = 0
    while p < len(lo) and lo[p] == hi[p]:
        p += 1
    return p >= 4 and p >= len(lo) - 2


_EN_SHORT = {"u": "you", "ur": "your", "r": "are"}  # the listener writes "you" said alone as "U." (map 4, 2026-12-13)
# Words that sound the same: from speech the listener can only pick one spelling ("write" came out "Right.", "need"
# "Knead": the known-answer check, 2026-12-13), so the judge takes any spelling of the sound. Each set -> its first word.
_EN_SOUND = {}
for _set in ("right write rite wright", "need knead kneed", "one won", "two too", "four fore", "eight ate", "by buy bye",
             "see sea", "hear here", "know no", "new knew", "meet meat", "wait weight", "week weak", "son sun", "made maid",
             "mail male", "pair pear", "peace piece", "red read", "road rode", "sale sail", "sell cell", "wear where",
             "wood would", "whole hole", "our hour", "flower flour", "night knight", "tail tale", "blue blew", "dear deer",
             "plain plane", "pain pane", "steal steel", "through threw", "way weigh", "be bee", "die dye", "allowed aloud",
             "bored board", "break brake", "cent scent sent", "fair fare", "hair hare", "higher hire", "it's its",
             "led lead", "missed mist", "not knot", "past passed", "real reel", "right rite", "role roll", "seen scene",
             "some sum", "stair stare", "their there they're", "wait weight", "warn worn", "whether weather", "which witch"):
    _w = _set.split()
    for _x in _w:
        _EN_SOUND.setdefault(_x, _w[0])
_EN_NUM = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_EN_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def _en_digits(s):
    """The listener writes a number said in English as digits ("one" -> "1"): back to words, up to 99."""
    def w(m):
        n = int(m.group())
        return _EN_NUM[n] if n < 20 else (_EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + _EN_NUM[n % 10])) if n < 100 else m.group()
    return re.sub(r"\d+", w, s)


def _en_toks(s, keep_common=False):
    toks = [_EN_SHORT.get(t, t) for t in re.findall(r"[a-z']+", re.sub(r"\([^)]*\)", " ", _en_digits((s or "").lower())))]
    return {t for t in toks if len(t) > 1 and (keep_common or t not in _EN_STOP)}


def meaning_judge(said, senses):
    """A meaning said back in English against the word's dictionary senses -> match | other | silent. Any sense counts
    (a real meaning of the word is a right answer). Words, not phrases: one shared content word is a match, so it is
    generous; the learner confirms what was heard, and the rows keep his words for a later read."""
    if not (said or "").strip():
        return "silent"
    a = _en_toks(said)
    if not a:  # only small words ("to be", "like", "you"): every one must be in the same sense
        a = _en_toks(said, keep_common=True)
        return "match" if a and any(all(any(_en_same(x, y) for y in _en_toks(g, keep_common=True)) for x in a) for g in senses) else "other"
    return "match" if any(_en_same(x, y) for g in senses for y in _en_toks(g) for x in a) else "other"


def _edit1(a, b):
    """True if a and b differ by one kana (swapped, added or dropped)."""
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def probe_say(d: dict) -> dict:
    """A recall answer (probe.py). Two directions:
    form (format say): d = wav (base64 16 kHz) or typed text, and the word asked (show, kana, rivals). -> the judge's
      call: match (the word, any inflection: 書きます for 書く) | rival (a word sharing the cue's meaning: another right
      word, not this one) | close (one kana off: たつ / たす) | other | silent.
    meaning (format tell-meaning, d.mode "meaning"): the learner heard the word and says its meaning in English;
      d.senses = the word's dictionary senses. -> match | other | silent.
    The learner confirms what was heard on the page (or types what he said); the call is the judge's, kept with it."""
    show, kana = str(d.get("show") or ""), str(d.get("kana") or "")
    if d.get("mode") == "meaning":
        return _probe_meaning(d)
    rawh = None
    if d.get("typed") is not None:
        ja, en, ms, p = str(d["typed"]).strip(), "", 0, 1.0
    else:
        st = hear_state()
        if not st or not st.get("ready"):
            if not st:
                hear_start()
            return {"error": (st or {}).get("error") or "local listening is starting"}
        body = {"wav": d["wav"], "lang": "ja", "both": True}
        req = urllib.request.Request(HEAR + "/", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=20).read())
        if r.get("error"):
            return {"verdict": "silent", "ja": "", "en": "", "error": r["error"]}
        rawh = r
        ja, en = cleaned_reading((r.get("ja") or {}).get("text", "")), cleaned_reading((r.get("en") or {}).get("text", ""))
        ws = (r.get("ja") or {}).get("words") or []
        p, ms = (round(sum(w["p"] for w in ws) / len(ws), 2) if ws else 0.0), r.get("ms")
        if (r.get("ja") or {}).get("no_speech", 0) > 0.8 and p < 0.4:
            ja = ""
    # Romaji (typed, or the listener writing what it heard in Latin letters: "hon", "jidai", "Suki一番") -> kana, so it is
    # judged like kana. "yen" is how English spells えん. The page still shows what was heard or typed (map 4, 2026-12-13).
    if re.search(r"[A-Za-z]", ja):
        ja = re.sub(r"[A-Za-z']+", lambda m: "えん" if m.group().lower() == "yen" else jaconv.alphabet2kana(m.group().lower()), ja)
    heard_k, want_k = say_kana(ja) if ja else "", say_kana(kana) if kana else ""
    # Whole words only, never a piece of one (たつか is not たつ; 絵 is not inside 映画): any word heard whose form,
    # dictionary form or reading is the word asked (書きます -> 書く; 立ちます -> lemma reading たつ for 経つ).
    cands = set()
    if ja and TAGGER:
        for t in TAGGER(ja):
            f = t.feature
            cands |= {v for v in (t.surface, getattr(f, "orthBase", None), getattr(f, "lemma", None)) if v and v != "*"}
            cands |= {hira(v) for v in (getattr(f, "kana", None), getattr(f, "lForm", None), getattr(f, "kanaBase", None)) if v and v != "*"}
            n = unicodedata.normalize("NFKC", t.surface)
            if n.isdigit() and len(n) <= 12:  # the listener writes いち as 1
                cands.add(num_kana(int(n)))
    whole = PUNCT.sub("", ja)
    is_ = lambda sh, ka: bool(ja) and bool((sh and (sh in cands or whole == sh)) or (ka and hira(ka) in cands) or (ka and heard_k == say_kana(ka)))
    match = is_(show, kana)
    rival = None if match else next((r for r in (d.get("rivals") or []) if isinstance(r, dict) and is_(str(r.get("show") or ""), str(r.get("kana") or ""))), None)
    close = not match and not rival and len(want_k) >= 3 and _edit1(heard_k, want_k)
    verdict = "match" if match else "rival" if rival else "close" if close else "other" if (ja or en) else "silent"
    out = {"verdict": verdict, "ja": ja, "kana": heard_k, "en": en if not ja or verdict == "other" else "", "p": p, "ms": ms}
    if rival:
        out["rival"] = {"show": rival.get("show"), "kana": rival.get("kana")}
    if rawh and (lp := sum(int((rawh.get(k) or {}).get("looped") or 0) for k in ("ja", "en"))):
        out["looped"] = lp  # #149: the listener cut a repeat loop from this reading (characters cut)
    if d.get("raw") and rawh:  # the net (#133): both readings whole, with each word's time
        out["heard"] = {k: {"text": (rawh.get(k) or {}).get("text", ""), "words": (rawh.get(k) or {}).get("words") or []} for k in ("ja", "en")}
    if d.get("wav") and not d.get("dry"):
        try:  # keep the sound (bounded): the only way to check the judge against what he really said
            os.makedirs(PROBE_SAID, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
            import base64
            with open(os.path.join(PROBE_SAID, stamp + ".wav"), "wb") as f:
                f.write(base64.b64decode(d["wav"]))
            save_json(os.path.join(PROBE_SAID, stamp + ".json"), {"at": stamp, "learner": d.get("learner"), "item": d.get("item"),
                                                                 "want": kana, "show": show, **out})
        except Exception:  # noqa: BLE001
            log.exception("probe_say: could not keep the answer")
    log.info("probe say %s", json.dumps({"want": f"{show}[{kana}]", **{k: out[k] for k in ("verdict", "ja", "en", "p")}}, ensure_ascii=False))
    return out


def _probe_meaning(d: dict) -> dict:
    """Meaning recall: what the learner said (English, or typed) against the word's senses."""
    senses = [str(x) for x in (d.get("senses") or [])]
    if d.get("typed") is not None:
        en, ms, p = str(d["typed"]).strip(), 0, 1.0
    else:
        st = hear_state()
        if not st or not st.get("ready"):
            if not st:
                hear_start()
            return {"error": (st or {}).get("error") or "local listening is starting"}
        req = urllib.request.Request(HEAR + "/", json.dumps({"wav": d["wav"], "lang": "en", "both": False}).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=20).read())
        if r.get("error"):
            return {"verdict": "silent", "ja": "", "en": "", "error": r["error"]}
        e = r.get("en") or {}
        en, ms = cleaned_reading(e.get("text", "")), r.get("ms")
        ws = e.get("words") or []
        p = round(sum(w["p"] for w in ws) / len(ws), 2) if ws else 0.0
        if e.get("no_speech", 0) > 0.8 and p < 0.4:
            en = ""
    out = {"verdict": meaning_judge(en, senses), "ja": "", "en": en, "kana": "", "p": p, "ms": ms}
    log.info("probe meaning %s", json.dumps({"item": d.get("item"), **{k: out[k] for k in ("verdict", "en", "p")}}, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- the listener's known-answer check (2026-12-13)
# Each server start (and POST /api/selfcheck) plays words with known answers into the listener and keeps every detail:
# what it heard, how sure it was, how long it took, and what changed since the last run. Japanese in the probe's own
# voice (VOICEVOX), English in Windows' built-in voice (System.Speech, no download). Chosen from the listener's known
# weak spots on his voice (map 4: 本 "Horn", 時代 "G-Date", "write" as "Right."). A miss is said loudly: the log, the
# health line, and the probe page before a map starts. It tests the instrument, never the learner.
SELFCHECK_DIR = os.path.join(DATA, "selfcheck")
SELF_JA = [("本", "ほん"), ("円", "えん"), ("一", "いち"), ("声", "こえ"), ("時代", "じだい"), ("書く", "かく"),
           ("お願い", "おねがい"), ("山", "やま"), ("経つ", "たつ"), ("大丈夫", "だいじょうぶ")]
SELF_EN = ["write", "one", "yen", "you", "like", "need", "say", "today"]
_selfcheck = {"state": "not run yet"}
_selfcheck_lock = threading.Lock()


def _en_wav(word: str) -> bytes:
    """An English word in Windows' own voice, 16 kHz mono, cached in data/selfcheck/."""
    os.makedirs(SELFCHECK_DIR, exist_ok=True)
    f = os.path.join(SELFCHECK_DIR, f"en_{re.sub(r'[^a-z]', '', word.lower())}.wav")
    if not os.path.isfile(f):
        ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
              "[System.Speech.AudioFormat.AudioChannel]::Mono); "
              f"$s.SetOutputToWaveFile('{f}', $fmt); $s.Speak('{word}'); $s.SetOutputToNull()")
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], timeout=60, capture_output=True,
                       creationflags=0x08000000)
    with open(f, "rb") as fh:
        return fh.read()


def listener_selfcheck(wait_s: int = 600) -> dict:
    """Known answers through the listener -> every detail, appended to data/selfcheck/history.jsonl."""
    global _selfcheck
    if not _selfcheck_lock.acquire(blocking=False):
        return {"state": "running"}
    try:
        _selfcheck = {**_selfcheck, "state": "waiting for the listener and the voice"}
        t0 = time.time()
        while time.time() - t0 < wait_s:
            st = hear_state()
            if st and st.get("ready") and vv_up(wait=0):
                break
            if not st:
                hear_start()
            time.sleep(3)
        else:
            _selfcheck = {"state": "did not run", "why": "the listener or the voice never came up", "at": dt.datetime.now().isoformat(timespec="seconds")}
            log.warning("listener check: did not run (listener or voice not up)")
            return _selfcheck
        _selfcheck = {**_selfcheck, "state": "running"}
        out = {"at": dt.datetime.now().isoformat(timespec="seconds"), "ja": [], "en": []}
        for show, kana in SELF_JA:
            wav = probe_wav(kana)
            r = probe_say({"wav": base64.b64encode(wav).decode(), "show": show, "kana": kana, "dry": 1, "item": "selfcheck"}) if wav else {"error": "no voice"}
            out["ja"].append({"word": show, "kana": kana, "heard": r.get("ja") or r.get("en") or "", "heard_kana": r.get("kana", ""),
                              "verdict": r.get("verdict") or "error", "p": r.get("p"), "ms": r.get("ms"), "error": r.get("error")})
        for word in SELF_EN:
            try:
                wav = _en_wav(word)
                r = _probe_meaning({"wav": base64.b64encode(wav).decode(), "senses": [word], "item": "selfcheck"})
            except Exception as e:  # noqa: BLE001
                r = {"error": str(e)}
            out["en"].append({"word": word, "heard": r.get("en", ""), "verdict": r.get("verdict") or "error", "p": r.get("p"),
                              "ms": r.get("ms"), "error": r.get("error")})
        for k in ("ja", "en"):
            out[f"right_{k}"], out[f"n_{k}"] = sum(x["verdict"] == "match" for x in out[k]), len(out[k])
        out["missed"] = [f"{x['word']} (heard {x['heard'] or 'nothing'}{', p ' + str(x['p']) if x['p'] is not None else ''})"
                         for k in ("ja", "en") for x in out[k] if x["verdict"] != "match"]
        hist = os.path.join(SELFCHECK_DIR, "history.jsonl")
        last = None
        try:
            with open(hist, encoding="utf-8") as f:
                last = json.loads([x for x in f if x.strip()][-1])
        except (OSError, IndexError, ValueError):
            pass
        if last:  # what moved since the last run: a word it now gets, or now misses
            was = {x["word"]: x["verdict"] == "match" for k in ("ja", "en") for x in last.get(k, [])}
            out["changed"] = [f"{x['word']}: {'now right' if x['verdict'] == 'match' else 'now missed'}"
                              for k in ("ja", "en") for x in out[k] if x["word"] in was and was[x["word"]] != (x["verdict"] == "match")]
        os.makedirs(SELFCHECK_DIR, exist_ok=True)
        with open(hist, "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        _selfcheck = {"state": "done", **out}
        msg = f"listener check: Japanese {out['right_ja']}/{out['n_ja']}, English {out['right_en']}/{out['n_en']}"
        (log.warning if out["missed"] else log.info)("%s%s", msg, ("; missed " + "; ".join(out["missed"])) if out["missed"] else "")
        return _selfcheck
    except Exception as e:  # noqa: BLE001
        log.exception("listener check")
        _selfcheck = {"state": "failed", "why": str(e), "at": dt.datetime.now().isoformat(timespec="seconds")}
        return _selfcheck
    finally:
        _selfcheck_lock.release()


# #157: the learner's record is backed up at each start and when a day is closed (tools/backup_record.py: a git commit of
# data/, a copy on another disk, the history as one file). A failure shows on the page, not only here.
_backup = {"state": "not run yet"}
_backup_lock = threading.Lock()


def record_backup(reason: str) -> dict:
    global _backup
    if sim_run() or not _backup_lock.acquire(blocking=False):
        return _backup
    try:
        sys.path.insert(0, os.path.join(HERE, "tools"))
        import backup_record
        _backup = {"state": "done", **backup_record.backup(reason)}
        (log.info if _backup.get("ok") else log.error)("record backup %s", json.dumps(_backup, ensure_ascii=False))
    except Exception as e:  # noqa: BLE001
        log.exception("record backup")
        _backup = {"state": "failed", "ok": False, "problems": [f"{type(e).__name__}: {e}"],
                   "at": dt.datetime.now().isoformat(timespec="seconds")}
    finally:
        _backup_lock.release()
    return _backup


def selfcheck_view() -> dict:
    hist = []
    try:
        with open(os.path.join(SELFCHECK_DIR, "history.jsonl"), encoding="utf-8") as f:
            hist = [json.loads(x) for x in f if x.strip()][-10:]
    except OSError:
        pass
    return {"latest": _selfcheck, "history": [{k: h.get(k) for k in ("at", "right_ja", "n_ja", "right_en", "n_en", "missed", "changed")} for h in hist]}


def hear_answer(d: dict) -> dict:
    """d: wav (base64, 16 kHz mono 16-bit), text_id, part, lang (what Chrome was set to), chrome (Chrome's text)."""
    st = hear_state()
    if not st or not st.get("ready"):
        if not st:
            hear_start()
        return {"error": (st or {}).get("error") or "local listening is starting"}
    doc = load_json(text_path(d.get("text_id", "")), None)
    plan = ((doc or {}).get("plans") or {}).get(d.get("part", ""))
    start, end = (plan["start"], plan["end"]) if plan else (int(d.get("start") or 0), int(d.get("end") or 0))
    if doc:
        start, end = max(0, min(start, len(doc["sentences"]))), max(0, min(end, len(doc["sentences"])))
    body = {"wav": d["wav"], "lang": d.get("lang", "en"), "both": bool(d.get("both"))}
    req = urllib.request.Request(HEAR + "/", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=20).read())
    if r.get("error"):
        return r
    allsaid = said_words(doc, start, end, r["ja"], r["en"]) if plan else []
    said = [x for x in allsaid if x["kept"]]
    en, ja, lang = (r.get("en") or {}).get("text", ""), (r.get("ja") or {}).get("text", ""), d.get("lang", "en")
    # A reading stuck in a loop is no reading (2026-12-07 20:48: "…" ×600 was sent as his answer and its one
    # unbroken line broke the page; 顔の顔の顔の…, and the stock ご視聴ありがとうございました): Chrome's text instead.
    en, ja = cleaned_reading(en), cleaned_reading(ja)
    if not en and lang != "ja":
        en = str(d.get("chrome") or "")
    if lang == "ja":  # asked for Japanese; if he plainly answered in English, that is the answer
        mp = lambda x: (sum(w["p"] for w in x["words"]) / len(x["words"])) if x and x.get("words") else 0.0  # noqa: E731
        best = en if mp(r.get("en")) >= 0.92 and mp(r.get("en")) > mp(r.get("ja")) + 0.2 else ja
    else:  # the English reading, with the Japanese he said written properly after it
        best = en + (f" [in Japanese: {'、'.join(x['ja'] for x in said)}]" if said else "")
    _w = (r.get("ja") or {}).get("words") or []
    out = {"en": en, "ja": ja, "said": said, "best": best, "ms": r.get("ms"), "seconds": r.get("seconds"),
           "ja_p": round(sum(w["p"] for w in _w) / len(_w), 2) if _w else 0.0}  # how sure the Japanese reading is
    if d.get("dry"):  # tools/hear_check.py: show everything, keep nothing
        return {**out, "dropped": [x for x in allsaid if not x["kept"]]}
    try:  # keep the answer (bounded): the only way to check hearing against what he really said
        os.makedirs(ANSWERS, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        import base64
        with open(os.path.join(ANSWERS, stamp + ".wav"), "wb") as f:
            f.write(base64.b64decode(d["wav"]))
        save_json(os.path.join(ANSWERS, stamp + ".json"), {"at": stamp, "text": d.get("text_id"), "part": d.get("part"), "lang": lang,
                                                           "chrome": d.get("chrome", ""), "en": r["en"], "ja": r["ja"],
                                                           "matches": allsaid, "best": best, "ms": r.get("ms")})
    except Exception:  # noqa: BLE001
        log.exception("hear: could not save the answer")
    if said:
        touch(d, [x["ja"] for x in said], "said")
    log.info("hear %s", json.dumps({"lang": lang, "chrome": d.get("chrome", "")[:120], "en": en[:120], "ja": ja[:120],
                                    "said": [x["ja"] for x in said], "dropped": [x["ja"] for x in allsaid if not x["kept"]],
                                    "ms": r.get("ms"), "s": r.get("seconds")}, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- storage
def load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def save_json(path, obj):
    if sim_run() and os.path.abspath(path) == os.path.abspath(PROGRESS):
        return  # the simulated student's progress lives in SIM_PROGRESS only
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


_ctx = threading.local()       # per request: the simulation run this request belongs to ("" = the real learner)
SIM_PROGRESS = {}               # run id -> that simulated student's own progress, in memory only
LAST_REAL = [0.0]               # when the real learner last answered the tutor (the simulator keeps off the GPU then)


def said_share(turns: list, en: str) -> float:
    """How much of a sentence's meaning (its content words, by their first four letters) his replies in a circle hold."""
    cw = {x[:4] for x in _words(en) if x not in _STOPW and len(x) > 2}
    mine = {x[:4] for t in turns if not t.get("meta") for x in _words(str(t.get("reply", "")))}
    return len(cw & mine) / len(cw) if cw else 1.0


def first_sense(m: str) -> str:
    """One meaning to say aloud from a dictionary line: '1) to see | 2) to look at' -> 'to see'."""
    return re.sub(r"^\s*\d+\)\s*", "", str(m).split("|")[0]).strip() or str(m)


def sim_run() -> str:
    return getattr(_ctx, "sim", "")


def progress():
    if sim_run():  # a simulated student has its own record: nothing of the learner's is read or written
        return SIM_PROGRESS.setdefault(sim_run(), {"items": {}, "texts": {}, "next_plan": "", "updated": ""})
    return load_json(PROGRESS, {"items": {}, "texts": {}, "next_plan": "", "updated": ""})


# ---------------------------------------------------------------- the learning record: per learner, per language
# 
# progress.json holds where each word stands NOW (right, wrong, streak, due). It keeps no record over time, so "am I
# getting better" could not be answered from it. The record is that: one line per thing that happened (a word answered,
# a circle ended, a tool done, a shadow score, a check verdict), appended and never rewritten.
#   data/learners/<user>/<lang>/events.jsonl      {"at", "user", "lang", "text", "kind", ...the event as the page sent it}
# One learner and one language today (data/learner.json; made on first use). The door left open: every line carries
# user and lang, the folder is per user and per language, and a request may name another learner ("user", "lang").
# NOT done yet: progress.json itself and the texts are still one shared set (see PLAN.md, 2026-12-08).
LEARNER_FILE = os.path.join(DATA, "learner.json")
LEARNERS = os.path.join(DATA, "learners")
_SAFE_ID = re.compile(r"[^a-z0-9_-]+")


def learner(d: dict = None) -> tuple:
    """(user, lang) for a request: its own "user"/"lang" when given, else the one in data/learner.json."""
    base = load_json(LEARNER_FILE, None)
    if not base:
        base = {"user": "main", "lang": "ja"}
        try:
            save_json(LEARNER_FILE, base)
        except Exception:
            pass
    clean = lambda v, dflt: _SAFE_ID.sub("", str(v or "").lower())[:32] or dflt
    return (clean((d or {}).get("user") or base.get("user"), "main"), clean((d or {}).get("lang") or base.get("lang"), "ja"))


def ledger_path(user: str, lang: str) -> str:
    return os.path.join(LEARNERS, user, lang, "events.jsonl")


def ledger_add(d: dict, events: list) -> int:
    """Append events to the learner's record. Never raises: a lesson must not stop because the record could not be
    written (it logs instead). Call with the lock NOT held or held: it takes no lock, appends are one write each."""
    if not events or sim_run():
        return 0
    try:
        user, lang = learner(d)
        fn = ledger_path(user, lang)
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        at = time.strftime("%Y-%m-%dT%H:%M:%S")
        lines = []
        for e in events:
            if not isinstance(e, dict) or not e.get("kind"):
                continue
            row = {"at": at, "user": user, "lang": lang, "text": str((d or {}).get("text_id", ""))}
            row.update({k: v for k, v in e.items() if k not in row})
            lines.append(json.dumps(row, ensure_ascii=False))
        if lines:
            with open(fn, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        return len(lines)
    except Exception as e:
        log.info("ledger failed: %s", e)
        return 0


def today():
    return dt.date.today()


INTERVALS = [1, 3, 7, 21, 60]


# ---- returning to the same part often. He reopened part 0-3 again and again today and was asked for things he had
# already said ("…").
#   Checkmarks last a while: `hours` (the page's setting, default 48) and the text's "wiped" time (✓ Clear).
#   While fresh: steps crossed stay done (the part picks up at the first open step; a done step still runs when he
#   clicks it). Words he got are skipped, words he missed come first.
#   After that: every step runs again; words follow the review schedule (what's due is recalled, then new).
#   In a part's Check, the tutor knows what he said in its Gist while it is fresh.
CHECK_HOURS = 48


def _fresh_since(p: dict, tid: str, hours) -> str:
    """The time (iso, to the minute) after which a result still counts as a checkmark."""
    try:
        h = max(1.0, min(24 * 60.0, float(hours or CHECK_HOURS)))
    except (TypeError, ValueError):
        h = CHECK_HOURS
    since = (dt.datetime.now() - dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M")
    wiped = str(((p["texts"].get(tid) or {}).get("wiped")) or "")
    return max(since, wiped)


def word_status(p: dict, ja: str, since: str = "") -> str:
    """'ok' (right, fresh), 'miss' (missed, fresh), 'due' (due for review), 'rest' (right before, not due), '' (new)."""
    bare = ja.strip("〜~～ ")
    it = p["items"].get("w:" + bare) or p["items"].get("g:" + bare)
    if not it or not it.get("last"):
        return ""
    if it["last"][:16] >= (since or today().isoformat()):
        return "ok" if it.get("streak", 0) > 0 else "miss"
    return "due" if (it.get("due") or "") <= today().isoformat() else "rest"


def sent_marks(t: dict) -> dict:
    """{sentence number: {tool: {at, said}}}: the ✓ of a text, kept on its sentences. A part is only a way of cutting
    the text and means nothing by itself. Marks written before that sat on parts ("0-6"):
    they are read here as marks on each of that part's sentences; the newer mark wins."""
    out = {}
    for key, steps in (t.get("parts") or {}).items():
        try:
            a, b = (int(x) for x in key.split("-"))
        except ValueError:
            continue
        for i in range(a, b):
            for k, v in steps.items():
                cur = out.setdefault(i, {}).get(k)
                if not cur or v.get("at", "") > cur.get("at", ""):
                    out[i][k] = v
    for i, steps in (t.get("sent") or {}).items():
        for k, v in steps.items():
            cur = out.setdefault(int(i), {}).get(k)
            if not cur or v.get("at", "") >= cur.get("at", ""):
                out[int(i)][k] = v
    return out


def part_memory(p: dict, tid: str, key: str, since: str = "") -> dict:
    """What is crossed in these sentences: {tool: {at, said, fresh}}. A tool counts for a part when EVERY sentence of
    it carries that tool's mark; the oldest of them decides whether it is still fresh. What he said then is passed on
    only when one crossing covered all of these sentences."""
    marks = sent_marks((p["texts"].get(tid) or {}))
    try:
        a, b = (int(x) for x in key.split("-"))
    except ValueError:
        return {}
    s = since or today().isoformat()
    out = {}
    for k in {k for i in range(a, b) for k in marks.get(i, {})}:
        vs = [marks.get(i, {}).get(k) for i in range(a, b)]
        if not vs or not all(vs):
            continue
        at = min(v.get("at", "") for v in vs)
        said = vs[0].get("said", "") if all(v.get("said", "") == vs[0].get("said", "") and v.get("at") == vs[0].get("at") for v in vs) else ""
        out[k] = {"at": at, "said": said, "fresh": at[:16] >= s}
    return out


def wipe_checks(d: dict) -> dict:
    """✓ Clear: from now on nothing before this moment counts as a checkmark for this text (history stays)."""
    with lock:
        p = progress()
        t = p["texts"].setdefault(d["text_id"], {"title": "", "sessions": 0, "last": "", "shadow": {}})
        t["wiped"] = dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        save_json(PROGRESS, p)
    log.info("checks wiped %s", d["text_id"])
    return {"ok": True, "wiped": t["wiped"]}


def record(p: dict, kind: str, ja: str, ok: bool, text_id: str = "", reading: str = "", en: str = "", note: str = "",
           first=None, sides: dict = None, more: dict = None):
    """One graded event for a word ("word") or grammar form ("grammar"). Wrong -> due again next session."""
    ja = ja.strip()
    if not ja:
        return
    # words and phrases share w:; 〜とともに, ～とともに and とともに are one item
    key = ("g:" if kind == "grammar" else "w:") + (ja.strip("〜~～ ") or ja)
    it = p["items"].setdefault(key, {"kind": kind, "ja": ja, "reading": "", "en": "", "right": 0, "wrong": 0,
                                      "streak": 0, "due": "", "last": "", "texts": [], "notes": []})
    if reading and not it["reading"]:
        it["reading"] = reading
    if en and not it["en"]:
        it["en"] = en
    if note:
        it["notes"] = (it["notes"] + [note])[-3:]
    if text_id and text_id not in it["texts"]:
        it["texts"].append(text_id)
    if ok:
        it["right"] += 1
        it["streak"] += 1
        it["due"] = (today() + dt.timedelta(days=INTERVALS[min(it["streak"] - 1, len(INTERVALS) - 1)])).isoformat()
    else:
        it["wrong"] += 1
        it["streak"] = 0
        it["due"] = today().isoformat()
    it["last"] = dt.datetime.now().isoformat(timespec="seconds")
    met_add(it, ok, first, text_id, sides, at=it["last"], more=more)


# ---------------------------------------------------------------- his history with each word (PATCHES #73, 2026-12-08)
# So two things, kept apart:
#   THE RECORD  it["met"]: one row per meeting with the word, newest last, the last MET_KEEP kept. Plain facts only:
#               {"at", "text", "via" (words / recall / review / quick / given / check), "ok" (ended right, not given),
#                "first" (right on the first reply), "turns", "misses", "ladder" (a kept hint was used),
#                "ear" / "sight" / "say" (true or false, only when that side was tried)}
#               word_facts(it) counts them up (meetings, days, gaps, texts ...) without judging.
#   A READING   standing(it): the six stages of LEARNING.md, worked out from the rows each time it is asked for and
#               never stored. It is one way to read the record, not the record; change a rule here and every word
#               moves; another reading can sit beside it. Nothing in the lesson acts on it yet.
# Until now an item held totals only (right, wrong, streak, due): it could not say whether two right answers were a
# minute apart or a night apart.
# The rules are judgment (the note says so). A miss sets the count back: only meetings after the last one that did
# not end right count toward stages 3 and up; a word that was ever right stays at 2.
MET_KEEP = 30
STAGES = ["", "met", "understood once", "recalled the same day", "kept overnight", "known elsewhere", "yours"]
STAGE_NEXT = ["", "working out the meaning in its sentence", "pulling it back a few minutes later",
              "pulling it back after a night", "wider gaps, and meeting it in another text", "use, by ear, eye and mouth", ""]
RECALL_GAP = 600      # seconds with other things in between before a right first reply counts as a recall
YOURS_SPAN = 21       # days the right first replies must span before a word can be "yours"


def met_add(it: dict, ok: bool, first=None, text_id: str = "", sides: dict = None, at: str = "", more: dict = None):
    row = {"at": at or dt.datetime.now().isoformat(timespec="seconds"), "ok": bool(ok),
           "first": bool(ok if first is None else first), "text": text_id or ""}
    m = more or {}
    if m.get("via"):
        row["via"] = str(m["via"])[:12]
    for k in ("turns", "misses"):
        if isinstance(m.get(k), int):
            row[k] = m[k]
    if m.get("used_ladder"):
        row["ladder"] = True
    if m.get("eased"):  # #188
        row["eased"] = True
    for k in ("ear", "sight", "say"):
        v = (sides or {}).get(k)
        if v is True or v is False:
            row[k] = v
    it["met"] = (it.get("met", []) + [row])[-MET_KEEP:]


def _stage(rows: list) -> int:
    """rows: [(at datetime, ok, first, text)], oldest first -> 0 (nothing) .. 5."""
    if not rows:
        return 0
    if not any(r[1] for r in rows):
        return 1
    last_miss = max((i for i, r in enumerate(rows) if not r[1]), default=-1)
    live = rows[last_miss + 1:]            # since the last meeting that did not end right
    stage = 2
    for j, r in enumerate(live):
        if not r[2]:
            continue
        before = rows[:last_miss + 1 + j]  # an earlier meeting of any kind is what it is recalled from
        if any((r[0] - b[0]).total_seconds() >= RECALL_GAP for b in before):
            stage = max(stage, 3)
        if any(b[1] and b[0].date() < r[0].date() for b in before):
            stage = max(stage, 4)
    if stage >= 4:
        home = next((r[3] for r in rows if r[3]), "")
        if any(r[2] and r[3] and r[3] != home for r in live):
            stage = 5
    return stage


def standing(it: dict) -> dict:
    """{stage 1-6, name, next, ear, eye, mouth (0 = never tested, else 1-5), thin}. thin: no dated meetings on record
    (an item from before 2026-12-08 that the log could not fill in), so the stage is only 'at least'."""
    met = []
    for m in it.get("met") or []:
        try:
            met.append((dt.datetime.fromisoformat(m["at"]), m))
        except (KeyError, ValueError):
            pass
    met.sort(key=lambda x: x[0])
    thin = not met
    if thin:
        stage = 2 if it.get("right") else 1
    else:
        stage = _stage([(a, m.get("ok"), m.get("first"), m.get("text", "")) for a, m in met])
    side = {}
    for k, name in (("ear", "ear"), ("sight", "eye"), ("say", "mouth")):
        rows = [(a, m[k], m[k], m.get("text", "")) for a, m in met if k in m]
        tally = (it.get("sides") or {}).get(k) or [0, 0]
        side[name] = _stage(rows) if rows else 2 if tally[0] else 1 if tally[1] else 0
    if stage == 5 and min(side.values()) >= 4:
        firsts = [a for a, m in met if m.get("first")]
        if firsts and (firsts[-1] - firsts[0]).days >= YOURS_SPAN:
            stage = 6
    return {"stage": stage, "name": STAGES[stage], "next": STAGE_NEXT[stage], **side, "thin": thin}


# ---- every other kind of contact with a word (LEARNING.md piece 2, PATCHES ).
# A meeting (above) is an exercise that ended. His history with a word is wider: he asks about it, hears its sentence,
# says it in his own answer, marks it soft, saves it to look into. Each is kept as a fact, with no verdict:
#   it["touch"]  {"at", "how" (asked / heard / said / soft / saved), "text", "n" (times, when the same thing repeats
#                within TOUCH_MERGE seconds), "note"}; the last TOUCH_KEEP kept. standing() does not read these.
# asked and saved start a record for a word that has none (the history begins there); heard and said only add to a
# word already on record, since a sentence played once holds many words and the ear that hears "said" can be wrong.
TOUCH_KEEP = 60
TOUCH_MERGE = 600
TOUCH_HOW = ("asked", "heard", "said", "soft", "saved")


def touch_add(p: dict, ja: str, how: str, text_id: str = "", note: str = "", create: bool = False, at: str = "") -> bool:
    """Add one contact to the word's record (caller holds the lock and saves). -> whether anything was written."""
    bare = str(ja or "").strip().strip("〜~～ ")
    if not bare or how not in TOUCH_HOW or len(bare) > 40:
        return False
    it = p["items"].get("w:" + bare) or p["items"].get("g:" + bare)
    if it is None:
        if not create:
            return False
        it = p["items"].setdefault("w:" + bare, {"kind": "word", "ja": bare, "reading": "", "en": "", "right": 0, "wrong": 0,
                                                  "streak": 0, "due": "", "last": "", "texts": [], "notes": []})
    if text_id and text_id not in it["texts"]:
        it["texts"].append(text_id)
    now = at or dt.datetime.now().isoformat(timespec="seconds")
    rows = it.setdefault("touch", [])
    last = rows[-1] if rows else None
    try:
        near = last and last["how"] == how and last.get("text", "") == (text_id or "") and \
            (dt.datetime.fromisoformat(now) - dt.datetime.fromisoformat(last["at"])).total_seconds() < TOUCH_MERGE
    except (KeyError, ValueError):
        near = False
    if near:
        last["n"] = int(last.get("n", 1)) + 1
        last["at"] = now
    else:
        row = {"at": now, "how": how, "text": text_id or ""}
        if note:
            row["note"] = str(note)[:120]
        rows.append(row)
        it["touch"] = rows[-TOUCH_KEEP:]
    return True


def touch(d: dict, words: list, how: str, note: str = "", create: bool = False):
    """The same, from a request, taking the lock itself. Never raises: a lesson must not stop for the record."""
    try:
        with lock:
            p = progress()
            if any([touch_add(p, w, how, str((d or {}).get("text_id", "")), note, create) for w in words]):
                save_json(PROGRESS, p)
    except Exception as e:  # noqa: BLE001
        log.info("touch failed: %s", e)


def sentence_items(p: dict, doc: dict, i: int) -> list:
    """Words on record that stand in sentence i of this text (as tokens, so 中 is not found inside その中's kana)."""
    try:
        s = doc["sentences"][i]
    except (IndexError, KeyError, TypeError):
        return []
    toks = [t.get("s", "") for t in s.get("tokens") or []]
    out = []
    for key, it in p["items"].items():
        bare = key[2:]
        if doc.get("id") in it.get("texts", []) and bare in s.get("ja", "") and \
                any("".join(toks[a:b]) == bare for a in range(len(toks)) for b in range(a + 1, min(len(toks), a + 6) + 1)):
            out.append(bare)
    return out


def word_facts(it: dict) -> dict:
    """Counts over the meetings, with no judgment in them: what a later reading (or he himself) can interpret."""
    met = sorted((m for m in it.get("met") or [] if m.get("at")), key=lambda m: m["at"])
    days = sorted({m["at"][:10] for m in met})
    gaps = []
    for a, b in zip(met, met[1:]):
        try:
            gaps.append((dt.datetime.fromisoformat(b["at"]) - dt.datetime.fromisoformat(a["at"])).total_seconds() / 3600)
        except ValueError:
            pass
    held = [g for g, b in zip(gaps, met[1:]) if b.get("first")]
    side = lambda k: [sum(1 for m in met if m.get(k) is True), sum(1 for m in met if m.get(k) is False)]
    return {"meetings": len(met), "days": len(days), "first_met": met[0]["at"] if met else "", "last_met": met[-1]["at"] if met else "",
            "texts": len({m["text"] for m in met if m.get("text")}) or len(it.get("texts", [])),
            "ended_right": sum(1 for m in met if m.get("ok")), "right_at_once": sum(1 for m in met if m.get("first")),
            "turns": sum(m.get("turns", 0) for m in met), "via": sorted({m["via"] for m in met if m.get("via")}),
            "longest_gap_h": round(max(gaps), 1) if gaps else 0, "longest_gap_held_h": round(max(held), 1) if held else 0,
            "ear": side("ear"), "eye": side("sight"), "mouth": side("say"),
            "touch": {h: sum(int(t.get("n", 1)) for t in it.get("touch") or [] if t.get("how") == h)
                      for h in TOUCH_HOW if any(t.get("how") == h for t in it.get("touch") or [])}}


def words_view() -> dict:
    """Every word and form on record with its meetings, the counts, and the six-stage reading beside them."""
    p = progress()
    titles = {}
    rows = []
    for key, it in p["items"].items():
        for t in it.get("texts", []):
            if t not in titles:
                titles[t] = (text_info(t) or {}).get("title", "") or t
        rows.append({"key": key, "ja": it.get("ja", ""), "reading": it.get("reading", ""), "en": it.get("en", ""),
                     "kind": it.get("kind", "word"), "due": it.get("due", ""), "texts": it.get("texts", []),
                     "ladder": (it.get("ladder") or {}).get("text", "") if (it.get("ladder") or {}).get("up") else "",
                     "notes": it.get("notes", []), "met": it.get("met", []), "touch": it.get("touch", []), "facts": word_facts(it), "reading_of_it": standing(it)})
    rows.sort(key=lambda r: max(r["facts"]["last_met"], max((t.get("at", "") for t in r["touch"]), default="")), reverse=True)
    return {"words": rows, "titles": titles, "stage_names": STAGES, "today": today().isoformat()}


def stage_counts(p: dict) -> list:
    """How many words and forms stand at each stage: [0, n1 .. n6]."""
    out = [0] * 7
    for it in p["items"].values():
        out[standing(it)["stage"]] += 1
    return out


def soft(d: dict) -> dict:
    """Words he crossed but says he is soft on: the ✓ stays,
    and each comes back tomorrow at the latest. -> {ok, marked: [ja]}"""
    marked = []
    tomorrow = (today() + dt.timedelta(days=1)).isoformat()
    with lock:
        p = progress()
        for ja in [str(x).strip("〜~～ ") for x in (d.get("items") or [])][:6]:
            it = p["items"].get("w:" + ja) or p["items"].get("g:" + ja)
            if not it:
                continue
            if (it.get("due") or "9999") > tomorrow:
                it["due"] = tomorrow
            it["notes"] = (it.get("notes", []) + ["soft (his words), " + today().isoformat()])[-3:]
            marked.append(ja)
            touch_add(p, ja, "soft", str(d.get("text_id", "")))
        save_json(PROGRESS, p)
    log.info("soft %s", marked)
    return {"ok": True, "marked": marked}


def ladder_update(it: dict, ok: bool, unaided: bool, used: bool, new: str):
    """A ladder = the step that got him across a gap, kept with the item (his framing, 2026-12-07: "help me cross
    knowledge gaps then put up ladders"). Shown first when the item comes back and he misses. Two unaided crossings
    take it down; a miss after that puts it back up."""
    lad = it.get("ladder")
    now = today().isoformat()
    if new and not unaided:  # crossed with help just now: this is the ladder (a newer one replaces an older)
        it["ladder"] = {"text": new[:160], "built": now, "up": True, "unaided": 0, "used": 0}
        return
    if not lad:
        return
    if used:
        lad["used"] = int(lad.get("used", 0)) + 1
    if ok and unaided:
        lad["unaided"] = int(lad.get("unaided", 0)) + 1
        if lad["up"] and lad["unaided"] >= 2:
            lad.update(up=False, down=now)
    elif not ok and not lad.get("up"):
        lad.update(up=True, unaided=0, back_up=now)


def side_update(it: dict, sides: dict):
    """By ear (hear it, know the meaning), by sight (see it written, know the meaning), saying it (reading right)."""
    sd = it.setdefault("sides", {})
    for k in ("ear", "sight", "say", "pitch", "use"):  # pitch: only with strict pitch on (2026-12-07); use: grammar goal "use"
        v = sides.get(k)
        if v is True or v is False:
            sd.setdefault(k, [0, 0])[0 if v else 1] += 1


def item_key(kind: str, ja: str) -> str:
    return ("g:" if kind == "grammar" else "w:") + (ja.strip().strip("〜~～ ") or ja.strip())


# ---------------------------------------------------------------- #171 the review's rules (Tutor chat, to_build 18, 12-16)
# One count everywhere: due_items has no cap (it was 12 while 17 were due, so the top button hid the lag). Off the list
# on meaning: a failed say-back keeps a word only as a say-back ("say_again"), asked on its own. Stuck words stay, in a
# SLOW LANE (his correction, 12-16 evening: the hard words are "the ground"; "we shouldn't review my most frustrating
# words every single day"): an item missed SLOW_AFTER times in a row with no unaided right, or carrying the Tutor chat's
# "slow lane" note. A miss there sets a growing gap (SLOW_GAPS) instead of tomorrow; at most SLOW_PER_REVIEW of them are
# due at once, placed among easier ones, and they start by sight (sentence and kanji first). A right answer puts the
# item back in the normal lane (lane "normal" outranks the note). A short reading, or one another item shares, also
# starts by sight (底 そこ by ear is "there").
SLOW_AFTER = 3
SLOW_GAPS = (2, 4, 7, 10, 14)
SLOW_PER_REVIEW = 2


def misses_in_a_row(it: dict) -> int:
    """Meetings that did not end right, since the last unaided right one."""
    n = 0
    for m in reversed(it.get("met") or []):
        if m.get("ok") and m.get("first", True):
            break
        if not m.get("ok"):
            n += 1
    return n


def slow_lane(it: dict) -> bool:
    if it.get("lane") in ("slow", "normal"):
        return it["lane"] == "slow"
    return any("slow lane" in str(n) for n in it.get("notes") or []) or misses_in_a_row(it) >= SLOW_AFTER


def slow_lane_update(it: dict, ok: bool):
    """After record(): a right answer -> normal lane; a miss in the slow lane -> the next gap, not tomorrow."""
    if ok:
        if slow_lane(it):
            it["lane"] = "normal"
            it.pop("slow_gap", None)
        return
    if not slow_lane(it):
        return
    prev = it.get("slow_gap")
    gap = SLOW_GAPS[min(SLOW_GAPS.index(prev) + 1, len(SLOW_GAPS) - 1)] if prev in SLOW_GAPS else SLOW_GAPS[0]
    it.update(lane="slow", slow_gap=gap, due=(today() + dt.timedelta(days=gap)).isoformat())


def _plain_reading(v: dict) -> str:
    r = hira(str(v.get("reading") or ""))
    if not r and re.fullmatch(r"[\u3040-\u30ffー]+", str(v.get("ja") or "")):
        r = hira(v["ja"])
    return r


def due_items(p: dict, limit=None, d: dict = None) -> list:
    t = today().isoformat()
    sounds = collections.Counter(_plain_reading(v) for v in p["items"].values())
    plain, slow = [], []
    for k, v in p["items"].items():
        if not v.get("wrong"):
            continue
        if v.get("due") and v["due"] <= t:
            mode = "meaning"
        elif v.get("say_again") and v["say_again"] <= t:
            mode = "say"
        else:
            continue
        r = _plain_reading(v)
        lane = "slow" if mode == "meaning" and slow_lane(v) else "normal"
        row = dict(v, key=k, mode=mode, lane=lane, sight_first=lane == "slow" or (bool(r) and (len(r) <= 2 or sounds[r] > 1)))
        (slow if lane == "slow" else plain).append(row)
    key = lambda v: (v["mode"] == "say", v["due"] if v["mode"] == "meaning" else v["say_again"], -v["wrong"], v["streak"])
    plain.sort(key=key)
    slow.sort(key=lambda v: v["due"])
    slow = slow[:SLOW_PER_REVIEW]  # the rest stay due for another day
    items = list(plain)
    for n, v in enumerate(slow):  # among the easier ones: a third and two thirds of the way in
        items.insert(min(len(items), (n + 1) * len(items) // (len(slow) + 1) + n), v)
    return items if limit is None else items[:limit]


def weak_items(p: dict, limit=15) -> list:
    items = [dict(v, key=k) for k, v in p["items"].items() if v["wrong"]]
    items.sort(key=lambda v: (v["streak"], -(v["wrong"] - v["right"]), v["last"]), reverse=False)
    return items[:limit]


def history_brief(p: dict) -> str:
    """A few lines about past sessions for the LLM: what they struggle with, what the last session planned."""
    lines = []
    weak = weak_items(p, 12)
    if weak:
        lines.append("Words/grammar the learner has struggled with before (wrong/right): " + "; ".join(
            f"{w['ja']}{'(' + w['reading'] + ')' if w['reading'] else ''} {w['wrong']}/{w['right']}" for w in weak))
    if p.get("next_plan"):
        lines.append("Note from the end of the last session: " + p["next_plan"])
    recent = sorted(p.get("texts", {}).values(), key=lambda t: t.get("last", ""), reverse=True)[:3]
    if recent:
        lines.append("Recent texts: " + "; ".join(f"{t['title']} ({t.get('sessions', 0)} sessions)" for t in recent))
    return "\n".join(lines)


BOOKS = os.path.join(DATA, "books")  # picture books on their pages (tools/build_book.py); git-ignored


def book_view(tid: str):
    """A book's pages and regions, with its library text's sentences (ja, en) and recording."""
    if not re.fullmatch(r"[\w-]+", tid or ""):
        return None
    book = load_json(os.path.join(BOOKS, tid, "book.json"), None)
    doc = load_json(text_path(tid), None)
    if not book or not doc:
        return None
    book["sentences"] = [{"ja": x.get("ja", ""), "en": x.get("en", "")} for x in doc.get("sentences") or []]
    book["audio"] = doc.get("audio") and {k: doc["audio"][k] for k in ("file", "times") if k in doc["audio"]}
    return book


_BOOK_BANK = None


def book_look(d: dict) -> dict:
    """A word looked up on a book page: kept per learner in book_log.jsonl, joined to the word bank (as
    tools/text_index.py joins words) so the later checks can find it by item."""
    global _BOOK_BANK
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "kind": "look", "text": str(d.get("text_id", ""))[:40],
           "page": d.get("page"), "sentence": d.get("sentence"), "ja": str(d.get("ja", ""))[:40],
           "lemma": str(d.get("lemma", ""))[:40], "reading": str(d.get("reading", ""))[:40], "item": None}
    try:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        tools = os.path.join(HERE, "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import text_index as TI
        if _BOOK_BANK is None:
            _BOOK_BANK = TI.Bank("ja")
        w, how = _BOOK_BANK.join(row["lemma"] or row["ja"], TI.hira(row["reading"]), TI.CONTENT.get(str(d.get("pos", "")), "other"))
        row["item"], row["joined"] = (w["id"] if w else None), how
    except Exception as e:  # the lookup is still kept without its item
        row["join_error"] = str(e)[:120]
    if d.get("dry") or _ctx.sim:
        return {"ok": True, "dry": True, "row": row}
    path = os.path.join(LEARNERS, *learner(d), "book_log.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True, "item": row["item"]}


def text_path(tid):
    return os.path.join(TEXTS, re.sub(r"[^0-9a-f]", "", tid) + ".json")


# ---------------------------------------------------------------- LLM
def ollama_up() -> bool:
    try:
        urllib.request.urlopen(OLLAMA + "/api/version", timeout=2).read()
        return True
    except Exception:  # noqa: BLE001
        return False


_prewarm = {"t": 0.0}


def model_prewarm():
    """#98: when he starts a block, load the tutor model in the background if Ollama does not hold it, so the first
    question that needs it does not wait ~12 s. Costs nothing when it is already loaded; at most once a minute."""
    if time.time() - _prewarm["t"] < 60:
        return
    _prewarm["t"] = time.time()

    def go():
        try:
            ps = json.load(urllib.request.urlopen(OLLAMA + "/api/ps", timeout=3))
            if any(m.get("name") == MODEL or m.get("model") == MODEL for m in ps.get("models", [])):
                return
            t = time.time()
            body = {"model": MODEL, "stream": False, "think": THINK, "keep_alive": "30m", "options": {"num_ctx": NUM_CTX, "num_predict": 1},
                    "messages": [{"role": "user", "content": "はい"}]}
            req = urllib.request.Request(OLLAMA + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=120).read()
            log.info("model prewarmed in %.1fs", time.time() - t)
        except Exception as e:  # noqa: BLE001
            log.info("model prewarm skipped: %s", str(e)[:80])
    threading.Thread(target=go, daemon=True).start()


def llm(system: str, user: str, schema: dict, temperature=0.2, tries=2) -> dict:
    if sim_run() and LEARNER in system:  # the tutor's prompts describe the learner: for a simulated one, that one
        system = system.replace(LEARNER, SIM_LEARNER.get(SIMS.get(sim_run(), {}).get("seeded", ""), SIM_LEARNER["none"]))
    body = {"model": MODEL, "stream": False, "think": THINK, "format": schema, "keep_alive": "30m",
            "options": {"temperature": temperature, "num_ctx": NUM_CTX},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    err = None
    for _ in range(tries):
        t = time.time()
        try:
            req = urllib.request.Request(OLLAMA + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=240) as r:
                out = json.load(r)["message"]["content"]
            j = json.loads(out)
            log.info("llm %.1fs", time.time() - t)
            return j
        except Exception as e:  # noqa: BLE001  (an empty or cut-off reply: ask once more)
            err = e
            log.warning("llm try failed: %s", e)
    raise RuntimeError(f"local model failed: {err}")


S = {"type": "string"}


def arr(props, req=None):
    return {"type": "array", "items": {"type": "object", "properties": props, "required": req or list(props)}}


PREP_SCHEMA = {"type": "object", "properties": {"sentences": arr({
    "i": {"type": "integer"}, "en": S, "literal": S,
    "words": arr({"ja": S, "reading": S, "en": S}),
    "grammar": arr({"form": S, "en": S}),
    "reading_fixes": arr({"ja": S, "reading": S}),
})}, "required": ["sentences"]}

PREP_SYSTEM = f"""You prepare a Japanese lesson from a text the learner chose. {LEARNER}
For each numbered sentence give:
- "en": a natural English translation (use the whole text for context: who speaks, what a pronoun or omitted subject means).
  It covers ITS OWN sentence only. A quotation often runs on into the next sentence: still translate only the words in
  this numbered sentence, never the rest of the quotation (the next sentence gets its own translation).
- "literal": a word-by-word gloss in Japanese order, e.g. "腹 = belly / 減った = got empty / なあ = (huh)". Never romaji.
- "words": 2-6 words worth learning, as they appear (dictionary form in "ja" if inflected), "reading" in hiragana, "en" short meaning. Skip plain particles.
- "grammar": 0-3 forms a weak-grammar learner needs, e.g. {{"form": "〜たかった", "en": "wanted to (past of 〜たい)"}}.
- "reading_fixes": the sentence comes with automatic readings in brackets; list ONLY readings that are wrong in this context
  (e.g. 実 read じつ in ゴムゴムの実 should be み). Usually empty.
Never write romaji."""

Q_SCHEMA = {"type": "object", "properties": {
    "summary_en": S,
    "questions": arr({"q_ja": S, "q_en": S, "answer_ja": S, "answer_en": S}),
}, "required": ["summary_en", "questions"]}

Q_SYSTEM = f"""You write comprehension questions about a Japanese text for a learner. {LEARNER}
Give "summary_en" (2-3 sentences) and 3-5 questions. Each question is in simple Japanese ("q_ja", short, using words
from the text), with its English ("q_en"), and a short model answer in Japanese ("answer_ja") and English ("answer_en").
Ask about what happens and why, not trivia. Never write romaji."""

GRADE_SCHEMA = {"type": "object", "properties": {
    "verdict": {"type": "string", "enum": ["right", "partly", "wrong"]},
    "feedback_en": S,
    "say_en": S,
    "corrected_ja": S,
    "struggled": arr({"kind": {"type": "string", "enum": ["word", "grammar"]}, "ja": S, "reading": S, "en": S, "note": S}),
    "got_right": arr({"kind": {"type": "string", "enum": ["word", "grammar"]}, "ja": S}),
}, "required": ["verdict", "feedback_en", "say_en", "corrected_ja", "struggled", "got_right"]}

GRADE_SYSTEM = f"""You are a warm, direct Japanese tutor grading one answer. {LEARNER}
The answer came through speech recognition, so ignore spelling, odd kanji choices and missing punctuation; judge meaning.
NEVER put a word in "struggled" because of how it was spelled, written or recognized (misheard, wrong kanji, katakana
vs hiragana): only for meaning or grammar the learner actually got wrong.
- "verdict": right / partly / wrong.
- "feedback_en": 1-3 short sentences: what was right, what was missed and why (point at the exact Japanese word or form).
- "say_en": one short sentence the tutor says out loud (no Japanese script in it).
- "corrected_ja": if the learner answered in Japanese, a natural corrected version of their answer; else "".
- "struggled": words or grammar forms from the text the answer shows they missed or misunderstood ("ja" exactly as written
  in the word list or grammar list when it is there, e.g. 〜たかった; dictionary form for other words). Empty if none.
- "got_right": words/forms from the word list that the answer clearly shows they understood.
Use the learner's history: if they miss something they missed before, say so briefly. Never write romaji."""

ASK_SCHEMA = {"type": "object", "properties": {"answer_en": S, "examples": arr({"ja": S, "en": S}), "say_en": S},
              "required": ["answer_en", "examples", "say_en"]}

ASK_SYSTEM = f"""You are a Japanese tutor answering the learner's question during a lesson on a text. {LEARNER}
"answer_en": a clear short answer (max ~5 sentences). "examples": 0-2 short Japanese example sentences with English
(they will be read aloud). "say_en": one short spoken sentence summing up the answer (no Japanese script).
Never write romaji."""

PLAN_SCHEMA = {"type": "object", "properties": {"note": S}, "required": ["note"]}

PLAN_SYSTEM = f"""You are the learner's Japanese tutor writing a note for the start of the next session. {LEARNER}
From this session's results and the history, write 2-4 short sentences: what went well, what to review first next time
(name the words/forms), and one concrete thing to focus on. Never write romaji."""


# ---------------------------------------------------------------- lesson building
# Aozora Bunko ruby: 破片《かけ》 (the kanji run before 《 is the base) or ｜長い間《ながいあいだ》 (｜ marks where it starts).
RUBY_RE = re.compile(r"(?:[｜|]([^｜|《》\n]+)|([㐀-鿿豈-﫿々〆ヶ]+))《([^《》\n]+)》")


def strip_ruby(text: str):
    """-> (plain text, [(start, end, reading)] in plain-text offsets)."""
    out, rubies, last, pos = [], [], 0, 0
    for m in RUBY_RE.finditer(text):
        out.append(text[last:m.start()]); pos += m.start() - last
        base = m.group(1) or m.group(2)
        rubies.append((pos, pos + len(base), hira(m.group(3).strip())))
        out.append(base); pos += len(base); last = m.end()
    out.append(text[last:])
    return "".join(out), rubies


def apply_ruby(toks: list, spans: list) -> list:
    """Give the author's readings to the tokens they cover. A ruby base split over several tokens
    (首肯 + く) is merged into one token. Returns the bases it could not place."""
    failed = []
    for a, b, r in sorted(spans, reverse=True):  # right to left: earlier offsets stay valid
        offs, pos = [], 0
        for t in toks:
            offs.append(pos); pos += len(t["s"]) + len(t.get("ws", ""))
        i = max((k for k in range(len(toks)) if offs[k] <= a), default=None)
        j = max((k for k in range(len(toks)) if offs[k] < b), default=None)
        if i is None or j is None or j < i:
            failed.append((a, b, r)); continue
        surface = "".join(t["s"] + (t.get("ws", "") if k < j else "") for k, t in enumerate(toks[i:j + 1], i))
        pre, post = surface[:a - offs[i]], surface[b - offs[i]:]
        if KANJI.search(pre + post):  # other kanji in the same word: can't tell their reading apart
            failed.append((a, b, r)); continue
        reading = hira(pre) + r + hira(post)
        tok = {"s": surface, "r": reading, "lemma": surface, "pos": toks[i].get("pos", ""),
               "parts": furi_parts(surface, reading), "fixed": True, "ruby": True}
        if toks[j].get("ws"):
            tok["ws"] = toks[j]["ws"]
        toks[i:j + 1] = [tok]
    return failed


def ruby_note(sents: list) -> str:
    """Prompt line with the author's readings in these sentences, so the model doesn't re-read them (判然 = はっきり)."""
    seen = []
    for s in sents:
        for t in s["tokens"]:
            if t.get("ruby") and f"{t['s']}={t['r']}" not in seen:
                seen.append(f"{t['s']}={t['r']}")
    return ("\nAUTHOR'S READINGS (the book's own furigana: use exactly these in every reading and explanation, "
            "even where the usual reading differs): " + ", ".join(seen)) if seen else ""


def text_reading(sents: list, ja: str) -> str:
    """The reading of ja from the text's own tokens, when ja covers whole tokens and one of them has a fixed
    (author's or corrected) reading. "" otherwise: then the model's reading stands."""
    ja = ja.strip("〜~～ ")
    for s in sents:
        offs, pos = [], 0
        for t in s["tokens"]:
            offs.append(pos); pos += len(t["s"]) + len(t.get("ws", ""))
        a = s["ja"].find(ja)
        while a >= 0:
            if a in offs:
                i = offs.index(a); j = i; out = []
                while j < len(s["tokens"]) and offs[j] < a + len(ja):
                    out.append(s["tokens"][j]); j += 1
                if out and offs[j - 1] + len(out[-1]["s"]) == a + len(ja) and any(t.get("fixed") for t in out):
                    return "".join(t["r"] or hira(t["s"]) for t in out)
            a = s["ja"].find(ja, a + 1)
    return ""


def make_text(text: str, title: str) -> dict:
    tid = hashlib.sha1(text.strip().encode()).hexdigest()[:12]
    path = text_path(tid)
    old = load_json(path, None)
    if old:
        return old
    plain, rubies = strip_ruby(text.strip())
    sents = split_sentences(plain)
    sentences, cursor, unplaced = [], 0, []
    for p, s in sents:
        at = plain.find(s, cursor)
        toks = tokens(s)
        if at >= 0 and rubies:
            cursor = at + len(s)
            spans = [(a - at, b - at, r) for a, b, r in rubies if at <= a and b <= at + len(s)]
            unplaced += [s[a:b] for a, b, r in apply_ruby(toks, spans)]
        sentences.append({"ja": s, "p": p, "tokens": toks, "prepared": False})
    if unplaced:
        log.warning("ruby not placed: %s", " ".join(unplaced))
    doc = {"id": tid, "title": title or (sents[0][1][:20] if sents else ""), "text": plain,
           "created": dt.datetime.now().isoformat(timespec="seconds"),
           "sentences": sentences, "questions": None, "summary_en": ""}
    if rubies:
        doc["ruby_source"] = text.strip()
        doc["ruby_unplaced"] = unplaced
    save_json(path, doc)
    return doc


# #115: a reading fix is refused when it can only be a dictionary form overwriting the reading in context. The word
# list's readings are dictionary forms (発 はつ, 待つ まつ) and were applied as fixes: 二三発 went back to はつ, 待っ to
# ま, 見 to みる, 箱 (in 本箱) to はこ, and the speech scorer then expected the wrong sounds.
_UNVOICE = str.maketrans("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ", "かきくけこさしすせそたちつてとはひふへほはひふへほ")


def _in_counter_join(toks: list, k: int) -> bool:
    s = toks[k]["s"]
    num = lambda x: bool(x) and all(c in NUMERALS for c in x)
    if len(s) >= 2 and s[-1] in COUNTERS and num(s[:-1]):
        return True
    if num(s) and k + 1 < len(toks) and (counter_reading(s[-1], toks[k + 1]["s"], s)
                                         or (s[-1] in _GEM and re.fullmatch(r"[ぱぴぷぺぽ][ぁ-ゖ]*", toks[k + 1]["s"]))):
        return True
    return k > 0 and num(toks[k - 1]["s"]) and bool(counter_reading(toks[k - 1]["s"][-1], s, toks[k - 1]["s"]))


def fix_refused(toks: list, k: int, r: str) -> str:
    """Why a new reading r for token k can't be right, or ''."""
    t, old = toks[k], toks[k].get("r") or ""
    if _in_counter_join(toks, k):
        return "a number and its counter (read where they meet)"
    if old and t.get("pos") in ("動詞", "形容詞", "助動詞") and r[-1:] != old[-1:]:
        return "an inflected word keeps its ending"
    # voicing belongs to a compound (本箱 ほんばこ): taken away right after a kanji word, it is a dictionary form undoing
    # it; on a word standing alone (あの箱) the splitter's voiced reading is the wrong one and the fix stands
    prev = toks[k - 1] if k > 0 else {}
    if (old and r != old and r.translate(_UNVOICE) == old.translate(_UNVOICE) and r.translate(_UNVOICE) == r
            and KANJI.search(prev.get("s", "")) and prev.get("pos") not in ("助詞", "助動詞", "補助記号")):
        return "only takes away voicing inside a compound (a dictionary form undoing a sound change)"
    return ""


def apply_fixes(sent: dict, fixes: list):
    toks = sent["tokens"]
    for f in fixes or []:
        ja, r = str(f.get("ja", "")).strip(), hira(str(f.get("reading", "")).strip())
        if not ja or not r or not re.fullmatch(r"[ぁ-ゟ]+", r):
            continue
        for k, t in enumerate(toks):
            if t["s"] == ja and t["r"] != r and KANJI.search(t["s"]) and not t.get("ruby"):  # kana words need no reading; the author's ruby wins
                why = fix_refused(toks, k, r)
                if why:
                    log.info("reading fix refused %s: %s -> %s (%s)", ja, t["r"], r, why)
                    continue
                log.info("reading fix %s: %s -> %s", ja, t["r"], r)
                t["r"] = r
                t["fixed"] = True
                t["parts"] = furi_parts(t["s"], r)


def apply_hand(s: dict) -> None:
    """Fixes made by hand outlive a re-prepare. s["hand"] = {"en": ..., "literal": ..., "words": {ja: {reading, en}}};
    each one is also a row in PATCHES.md, and tools/check_patches.py checks they still hold."""
    h = s.get("hand") or {}
    for k in ("en", "literal"):
        if h.get(k):
            s[k] = h[k]
    for w in s.get("words", []):
        w.update(h.get("words", {}).get(w["ja"], {}))


def prepare_batch(tid: str, start: int, n: int = 5) -> dict:
    doc = load_json(text_path(tid), None)
    if not doc:
        raise KeyError(tid)
    idx = [i for i in range(start, min(start + n, len(doc["sentences"]))) if not doc["sentences"][i]["prepared"]]
    if idx:
        lines = []
        for i in idx:
            s = doc["sentences"][i]
            auto = " ".join(f"{t['s']}[{t['r']}]" for t in s["tokens"] if t["r"])
            lines.append(f"{i}. {s['ja']}\n   automatic readings: {auto or '(none)'}")
        # #113: the sentences either side of the batch, marked as not this batch's. Without them the last sentence of a
        # batch that stops mid-quotation took the rest of the quotation from the whole text (注文の多い料理店 s4 said
        # "spin around and then go thud", which is s5; 杜子春 s49 took in s50's cartload of gold).
        edge = []
        if idx[0] > 0:
            edge.append(f"BEFORE (context only, do NOT translate): {doc['sentences'][idx[0] - 1]['ja']}")
        if idx[-1] + 1 < len(doc["sentences"]):
            edge.append(f"AFTER (context only, do NOT translate): {doc['sentences'][idx[-1] + 1]['ja']}")
        user = ("WHOLE TEXT (for context):\n" + doc["text"][:3000] + "\n\nSENTENCES TO PREPARE (use these numbers as i):\n"
                + "\n".join(lines) + ("\n\n" + "\n".join(edge) if edge else "")
                + ruby_note([doc["sentences"][i] for i in idx]) + dict_block([doc["sentences"][i] for i in idx]))
        j = llm(PREP_SYSTEM, user, PREP_SCHEMA)
        got = {int(x.get("i", -1)): x for x in j.get("sentences", [])}
        for k, i in enumerate(idx):
            x = got.get(i) or (j.get("sentences", [])[k] if k < len(j.get("sentences", [])) else None)
            s = doc["sentences"][i]
            if not x:
                continue
            s["en"] = str(x.get("en", "")).strip()
            s["literal"] = str(x.get("literal", "")).strip()
            s["words"] = [{"ja": str(w.get("ja", "")).strip(), "reading": kana_only(hira(str(w.get("reading", "")).strip())),
                           "en": str(w.get("en", "")).strip()} for w in x.get("words", []) if str(w.get("ja", "")).strip()][:6]
            for w in s["words"]:  # the author's ruby beats the model's reading
                w["reading"] = text_reading([s], w["ja"]) or w["reading"]
            s["grammar"] = [{"form": str(g.get("form", "")).strip(), "en": str(g.get("en", "")).strip()}
                            for g in x.get("grammar", []) if str(g.get("form", "")).strip()][:3]
            apply_fixes(s, (x.get("reading_fixes") or []) + s["words"])  # the word list reads words in context too
            apply_hand(s)
            s["prepared"] = True
        with lock:
            fresh = load_json(text_path(tid), doc)
            for i in idx:
                fresh["sentences"][i] = doc["sentences"][i]
            save_json(text_path(tid), fresh)
            doc = fresh
    return {"sentences": {i: doc["sentences"][i] for i in range(start, min(start + n, len(doc["sentences"])))}}


def prepare_questions(tid: str) -> dict:
    doc = load_json(text_path(tid), None)
    if not doc:
        raise KeyError(tid)
    if doc.get("questions") is None:
        j = llm(Q_SYSTEM, "TEXT:\n" + doc["text"][:4000], Q_SCHEMA, temperature=0.3)
        with lock:
            doc = load_json(text_path(tid), doc)
            doc["summary_en"] = str(j.get("summary_en", "")).strip()
            doc["questions"] = [q for q in j.get("questions", []) if str(q.get("q_ja", "")).strip()][:5]
            save_json(text_path(tid), doc)
    return {"questions": doc["questions"], "summary_en": doc["summary_en"]}


# ---------------------------------------------------------------- parts: how much to bite off at once
# A part is a few sentences (about BITE characters, ending at a paragraph break when one is near) taught fully
# before moving on: gist first, then only the few words/forms that carry its meaning, shadow one sentence, a check.
# The bite grows when part checks go right and shrinks when they go wrong.
BITE_DEFAULT, BITE_MIN, BITE_MAX = 150, 70, 300


def part_end(doc: dict, start: int, bite: int) -> int:
    sents = doc["sentences"]
    n, length, end, prev_head = len(sents), 0, start, False
    for i in range(start, n):
        s = sents[i]
        L = len(PUNCT.sub("", s["ja"]))
        head = L <= 40 and not re.search(r"[。！？!?」』]$", s["ja"].strip())  # a heading stays with what follows
        if end > start and not prev_head:
            if length + L > bite:
                break
            if s.get("p") != sents[i - 1].get("p") and length >= 0.6 * bite:
                break  # a paragraph ends close enough to the bite: stop there
        length += L
        end, prev_head = i + 1, head
    rest = sum(len(PUNCT.sub("", s["ja"])) for s in sents[end:])
    return n if 0 < rest < 25 else max(end, start + 1)  # don't leave a scrap for the last part


PART_SCHEMA = {"type": "object", "properties": {
    "context_en": S, "gist_q_en": S, "gist_en": S,
    "key": arr({"ja": S, "kind": {"type": "string", "enum": ["word", "phrase", "grammar"]}, "reading": S, "en": S,
                "why": S, "explain": S, "example_ja": S, "example_en": S}),
    "skim": arr({"ja": S, "en": S}),
    "focus_sentence": {"type": "integer"},
    "check_q_ja": S, "check_q_en": S, "check_a_ja": S, "check_a_en": S,
}, "required": ["context_en", "gist_q_en", "gist_en", "key", "skim", "focus_sentence", "check_q_ja", "check_q_en",
                "check_a_ja", "check_a_en"]}

PART_SYSTEM = f"""You plan how to teach ONE short part of a Japanese text. {LEARNER}
Goal: the learner understands what this part says and how it fits the whole text, and spends effort only where it pays
off. Most words get a quick gloss; only a few get real teaching.
- "context_en": one sentence on how this part fits the text so far (for the first part: what the text is about).
- "gist_q_en": one English question about what this part comes to, answerable in one sentence. "gist_en": its answer:
  the concise meaning of the part when it has one (what happens, what changes, the idea it lands on). A part is
  only where the text was cut, so it may not have one: then "gist_en" is a plain retelling of what the sentences
  say. Never force a point that is not in the text.
- "key": 1-4 items worth real effort, most important first: words, set phrases or grammar forms that carry the meaning
  of this part, or are very common and reusable. "ja" copied exactly as it appears in the part (for grammar, the form as
  it appears, e.g. 〜ことこそが). "reading" in hiragana ('' for grammar). "en" = meaning here. "why" = one short sentence:
  why it matters for understanding this part. "explain" = 2-3 short sentences of teaching (how it's built, nuance).
  "example_ja"/"example_en" = one short new example sentence.
- "skim": up to 8 other words the learner may not know that only need a gloss: names, titles, rare or technical words,
  katakana loanwords, things clear from context. "ja" as in the part, "en" short.
- NEVER make a key item of: anything in the KNOWN list, names or titles, katakana words that just match English,
  anything the learner can skip without losing the point. PREFER items in the WEAK list when they appear.
- "focus_sentence": the number of the sentence that carries the main point (it will be shadowed).
- "check_q_ja": one simple Japanese question whose answer is STATED in one or two sentences of this part (who, what,
  how, why: something the text says, not trivia and not an interpretation of the part as a whole), with "check_q_en",
  and a short model answer "check_a_ja" / "check_a_en" taken from those sentences."""


# Part size. He picks one of three words; where the cuts fall is worked out over the
# WHOLE rest of the text at once, not one part at a time: every way of cutting is scored and the best one taken.
#   - each part near the size's length (in characters without punctuation), and never under a number of sentences that
#     follows from this text's own sentences (a text of long sentences gets parts of fewer sentences, not half ones);
#   - a cut at the end of a paragraph is preferred; a cut that leaves a heading alone is not allowed;
#   - no scrap at the end: the last part is scored like any other, so a short tail is joined to the part before.
# The size no longer moves by itself with the Check results (it had sunk from 150 to 70, the floor, in two days).
PART_SIZES = {"short": (80, 1.5), "medium": (160, 3.0), "long": (320, 6.0)}  # characters, and at least this many median sentences


def part_size(d: dict, p: dict) -> str:
    z = str(d.get("size") or p.get("part_size") or "medium")
    return z if z in PART_SIZES else "medium"


def cut_parts(doc: dict, start: int, size: str) -> list:
    """The ends of the parts from `start` to the end of the text, cut at `size`."""
    sents = doc["sentences"]
    n = len(sents)
    if start >= n:
        return []
    L = [max(1, len(PUNCT.sub("", x["ja"]))) for x in sents]
    med = sorted(L)[len(L) // 2]
    chars, k = PART_SIZES.get(size, PART_SIZES["medium"])
    T = max(chars, k * med)
    head = [L[i] <= 40 and not re.search(r"[。！？!?」』]$", sents[i]["ja"].strip()) for i in range(n)]
    pre = [0]
    for x in L:
        pre.append(pre[-1] + x)
    INF = float("inf")
    best, nxt = [INF] * (n + 1), [n] * (n + 1)
    best[n] = 0.0
    for a in range(n - 1, start - 1, -1):
        for b in range(a + 1, n + 1):
            ln = pre[b] - pre[a]
            if ln > 2.2 * T and b > a + 1:
                break
            if b < n and head[b - 1]:  # a heading stays with what follows
                continue
            c = ((ln - T) / T) ** 2
            if b < n and sents[b].get("p") == sents[b - 1].get("p"):
                c += 0.12  # inside a paragraph
            if best[b] + c < best[a]:
                best[a], nxt[a] = best[b] + c, b
    out, a = [], start
    while a < n:
        a = nxt[a] if nxt[a] > a else a + 1
        out.append(a)
    return out


def heard_target(doc: dict, start: int, end: int, gist: str = "") -> str:
    """Gist's target: the concise meaning of the stretch when it has one, OR what its sentences say. Either crosses it.
    
    and, when #68 dropped the concise meaning altogether: "larger chunks can still have concise meaning that is
    relevant and useful, you seem to be killing that". So it is used where it is there and never required."""
    rows = [f"  {i}. {doc['sentences'][i].get('en', '')}" for i in range(start, end)]
    n = len(rows)
    need = n if n <= 2 else (n + 1) // 2 + (1 if n >= 6 else 0)
    return ((f"the concise meaning of this stretch: {gist}\nOR, just as good, " if gist else "") +
            "what these sentences say, heard by ear, in the learner's own words:\n" + "\n".join(rows) +
            f"\ngot_it = EITHER their words carry " + ("that concise meaning, OR they carry " if gist else "") +
            f"what happens in at least {need} of these {n} sentences, in any words; details, order and exact wording "
            f"don't matter. closer = a right piece of either. A stretch is where the text was cut: it may add up to "
            f"something, and when the learner has the sentences you may ask what they add up to; do not insist on it, "
            f"and do not hold back got_it for it. To go on, pick ONE sentence they have not touched yet, replay it, and "
            f"ask what happens there.")


def part_at(doc: dict, size: str, at: int):
    """(number from 1, start, end, start of the part before or -1) of the part that holds sentence `at`. The parts are
    the cut of the whole text at this size and nothing else: the same text and the same size always give the same
    parts."""
    ends = cut_parts(doc, 0, size)
    starts = [0] + ends[:-1]
    for i, (a, b) in enumerate(zip(starts, ends)):
        if a <= at < b:
            return i + 1, a, b, (starts[i - 1] if i else -1)
    return 0, at, min(at + 1, len(doc["sentences"])), -1


_plan_locks, _plan_guard = {}, threading.Lock()


def part_plan(d: dict) -> dict:
    """The part that holds sentence `start`, planned. With "peek": only where the part is and whether it is planned,
    at once. One planning per part at a time: clicking through the sizes sent the same unplanned part to the model
    several times over (2026-12-08 15:09: seven plans queued, 20-43 s each, the page waiting on all of them)."""
    tid = d["text_id"]
    doc = load_json(text_path(tid), None)
    if not doc:
        raise KeyError(tid)
    n = len(doc["sentences"])
    size = part_size(d, progress())
    no, a, b, prev = part_at(doc, size, max(0, min(int(d.get("start", 0)), n - 1)))
    key = f"{a}-{b}"
    if d.get("peek"):
        return {"start": a, "end": b, "no": no, "prev": prev, "size": size, "total": n, "key_id": key,
                "planned": key in (doc.get("plans") or {})}
    with _plan_guard:
        lk = _plan_locks.setdefault((tid, key), threading.Lock())
    with lk:
        return _part_plan(d)


def _part_plan(d: dict) -> dict:
    tid, start = d["text_id"], int(d.get("start", 0))
    doc = load_json(text_path(tid), None)
    if not doc:
        raise KeyError(tid)
    n = len(doc["sentences"])
    start = max(0, min(start, n - 1))
    p = progress()
    bite = int(p.get("bite", BITE_DEFAULT))
    size = part_size(d, p)
    no, start, end, prev = part_at(doc, size, start)  # any sentence of a part loads that part
    key = f"{start}-{end}"
    for i in range(start, end, 6):  # sentences need their translations and word lists first
        if not all(s["prepared"] for s in doc["sentences"][i:min(i + 6, end)]):
            prepare_batch(tid, i, min(6, end - i))
    doc = load_json(text_path(tid), doc)
    plans = doc.get("plans", {})
    if key not in plans:
        known = [v["ja"] for v in p["items"].values() if v["streak"] >= 2][:80]
        weak = [w["ja"] for w in weak_items(p, 20)]
        part = "\n".join(f"{i}. {doc['sentences'][i]['ja']}\n   ({doc['sentences'][i].get('en', '')})" for i in range(start, end))
        before = "".join(s["ja"] for s in doc["sentences"][max(0, start - 8):start])[-600:]
        user = (f"WHOLE TEXT (for context):\n{doc['text'][:2500]}\n\nJUST BEFORE THIS PART:\n{before or '(this is the start)'}"
                f"\n\nTHIS PART (sentence numbers {start}-{end - 1}):\n{part}\n\nKNOWN (skip): {', '.join(known) or '(none yet)'}"
                f"\nWEAK (prefer): {', '.join(weak) or '(none yet)'}" + ruby_note(doc["sentences"][start:end])
                + text_note(doc) + dict_block(doc["sentences"][start:end]))
        j = llm(PART_SYSTEM, user, PART_SCHEMA)
        text = "".join(s["ja"] for s in doc["sentences"][start:end])
        keys = []
        for x in j.get("key", [])[:4]:
            ja = str(x.get("ja", "")).strip()
            if not ja:
                continue
            keys.append({"ja": ja, "kind": x.get("kind", "word"),
                         "reading": text_reading(doc["sentences"][start:end], ja) or kana_only(hira(str(x.get("reading", "")).strip())),
                         "en": str(x.get("en", "")).strip(), "why": str(x.get("why", "")).strip(),
                         "explain": str(x.get("explain", "")).strip(), "example_ja": str(x.get("example_ja", "")).strip(),
                         "example_en": str(x.get("example_en", "")).strip(), "in_text": ja.strip("〜~～") in text})
        skim = [{"ja": str(x.get("ja", "")).strip(), "en": str(x.get("en", "")).strip()} for x in j.get("skim", [])[:8]
                if str(x.get("ja", "")).strip() and str(x.get("ja", "")).strip() in text]
        focus = int(j.get("focus_sentence", start))
        plan = {"start": start, "end": end, "context_en": str(j.get("context_en", "")).strip(),
                "gist_q_en": str(j.get("gist_q_en", "")).strip(), "gist_en": str(j.get("gist_en", "")).strip(),
                "key": keys, "skim": skim, "focus": focus if start <= focus < end else start,
                "check_q_ja": str(j.get("check_q_ja", "")).strip(), "check_q_en": str(j.get("check_q_en", "")).strip(),
                "check_a_ja": str(j.get("check_a_ja", "")).strip(), "check_a_en": str(j.get("check_a_en", "")).strip()}
        with lock:
            doc = load_json(text_path(tid), doc)
            doc.setdefault("plans", {})[key] = plan
            save_json(text_path(tid), doc)
    plan = dict(doc["plans"][key])
    plan["key"] = [dict(k) for k in plan["key"]]
    for k in plan["key"]:  # the dictionary's senses, as used in its sentence
        home = next((doc["sentences"][i]["ja"] for i in range(start, end) if k["ja"].strip("〜~～ ") in doc["sentences"][i]["ja"]), "")
        k["dict"] = dict_line(k["ja"], home)
    for k in plan["key"]:  # a ladder he built on this item before, if it is still up
        # the same item can be filed as a word and as grammar (the plan may call 死にます grammar, a given word is "word")
        lads = [(p["items"].get(item_key(kd, k["ja"])) or {}).get("ladder") or {} for kd in ("word", "grammar")]
        k["ladder"] = next((x.get("text", "") for x in lads if x.get("up")), "")
    for k in plan["key"]:
        k["status"] = word_status(p, k["ja"], _fresh_since(p, tid, d.get("hours")))
        k["age"] = word_age(k["ja"])  # 云う: an older spelling, today 言う (shown on the card)
    plan["memory"] = part_memory(p, tid, key, _fresh_since(p, tid, d.get("hours")))
    plan["no"], plan["prev"] = no, prev
    plan.update({"key_id": key, "total": n, "bite": bite, "size": size,
                 "sentences": {i: doc["sentences"][i] for i in range(start, end)}})
    return plan


# ---------------------------------------------------------------- depth: gist <-> every word
# "some way for the user to set the depth that they want in the perspective of learning every word of the passage or
# just the gist of it being 2 extremes of the poles". Depth 1 = gist only, 2 = the plan's key items (as before),
# 3 = also the part's other glossed words (the skim list and each sentence's word list), 4 = every content word.
# Nothing here is written: the plan stays as it is (and any hand edits with it); the extra words are worked out live.
_CONTENT_POS = {"名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "接続詞", "感動詞"}


# ---------------------------------------------------------------- how a sentence joins
# "…": of 51 circles the night before, 40 were a
# word's meaning and 1 a grammar piece. A HAND TABLE of multi-token forms and what they do (not the model: it made up
# meanings for small grammar words, see _POS_KEYS above). It feeds sentence_pieces (below): the whole-sentence circle
# asks for how the meaning is built. (A separate one-form-per-sentence step was built first and taken out the same
# morning, The circle kinds "form" (what one form
# does) and "use" (a sentence of his own with it) are kept for a practice mode outside a text: "practicing using it
# could be useful, but it seems maybe too distracting mid learning a text".)
def _gtoks(ja: str) -> list:
    return [(w.surface, w.feature.pos1, getattr(w.feature, "pos2", "") or "", getattr(w.feature, "lemma", "") or "")
            for w in TAGGER(ja)] if TAGGER else []


def _at(T, k, surf=None, pos=None):
    if not 0 <= k < len(T):
        return False
    return (surf is None or T[k][0] in surf) and (pos is None or T[k][1] == pos)


_IRU = ("い", "いる", "いた", "います", "いまし", "いれ", "おり", "おる")
_SAY = re.compile(r"^(云|言|思|聞|申|呟|叫|答|尋)")


def _plus_ta(T, k, n):  # 歩んできた, not でき: a past た right after belongs to what he hears
    return n + 1 if n and _at(T, k + n, ("た", "だ"), "助動詞") else n


def _g_teiru(T, k):
    return _plus_ta(T, k, 2) if _at(T, k, ("て", "で"), "助詞") and k and T[k - 1][1] == "動詞" and _at(T, k + 1, _IRU, "動詞") else 0


def _g_passive(T, k):  # matched at the verb, so the piece is 包まれた, not れ
    return _plus_ta(T, k, 2) if T[k][1] == "動詞" and _at(T, k + 1, None, "助動詞") and T[k + 1][3] in ("れる", "られる") else 0


def _g_causative(T, k):
    return _plus_ta(T, k, 2) if T[k][1] == "動詞" and _at(T, k + 1, None, "助動詞") and T[k + 1][3] in ("せる", "させる") else 0


def _g_after_v(word, pos="助詞"):
    return lambda T, k: 1 if _at(T, k, (word,), pos) and k and T[k - 1][1] in ("動詞", "助動詞") else 0


def _g_younaru(T, k):
    return 3 if _at(T, k, ("よう",)) and _at(T, k + 1, ("に",)) and _at(T, k + 2, None, "動詞") and T[k + 2][3] in ("成る", "なる") else 0


def _g_youni(T, k):
    return 2 if _at(T, k, ("よう",)) and _at(T, k + 1, ("に",)) and not _g_younaru(T, k) else 0


def _g_sou(T, k):
    return 1 if _at(T, k, ("そう",), "形状詞") and T[k][2] == "助動詞語幹" and k and T[k - 1][1] in ("動詞", "形容詞", "形状詞") else 0


def _g_tehelper(helpers):
    return lambda T, k: _plus_ta(T, k, 2) if (_at(T, k, ("て", "で"), "助詞") and k and T[k - 1][1] == "動詞"
                                              and _at(T, k + 1, None, "動詞") and T[k + 1][2] == "非自立可能"
                                              and T[k + 1][0][:1] in helpers) else 0


def _g_zuni(T, k):
    return 2 if T[k][1] == "助動詞" and T[k][3] == "ず" and _at(T, k + 1, ("に",)) else 0


def _g_tamama(T, k):
    return 2 if _at(T, k, ("た", "だ"), "助動詞") and _at(T, k + 1, ("まま",)) else 0


def _g_shika(T, k):
    return 1 if _at(T, k, ("しか",), "助詞") and any(x[3] == "ない" or x[0].startswith("な") and x[1] == "助動詞" for x in T[k + 1:k + 6]) else 0


def _g_noka(T, k):  # のか, and のだろうか / のでしょうか (wondering), before 〜んです takes のだろう
    if not (_at(T, k, ("の", "ん"), "助詞") and T[k][2] == "準体助詞"):
        return 0
    if _at(T, k + 1, ("か",)):
        return 2
    return 3 if _at(T, k + 1, ("だろう", "でしょう"), "助動詞") and _at(T, k + 2, ("か",)) else 0


def _g_ndesu(T, k):
    return 2 if (_at(T, k, ("の", "ん"), "助詞") and T[k][2] == "準体助詞"
                 and _at(T, k + 1, ("です", "だ", "じゃ", "でしょ", "だろう"), "助動詞")) else 0


def _g_nosubj(T, k):  # 輪郭の柔らかな瓜実顔: の marks what a description inside a noun phrase is about
    if not (_at(T, k, ("の",), "助詞") and T[k][2] == "格助詞" and k and T[k - 1][1] in ("名詞", "代名詞")):
        return 0
    if not (_at(T, k + 1, None, "形状詞") or _at(T, k + 1, None, "形容詞") or (_at(T, k + 1, None, "動詞") and T[k + 1][0] != "ある" or _at(T, k + 1, ("ある",)))):
        return 0
    for x in T[k + 2:k + 5]:  # a noun soon after, before any particle: it is a description of that noun
        if x[1] == "名詞":
            return 1
        if x[1] == "助詞" or x[1] == "補助記号":
            return 0
    return 0


def _g_quote(T, k):
    if not (_at(T, k, ("と", "って"), "助詞") and T[k][2] in ("格助詞", "接続助詞", "副助詞")):
        return 0
    nxt = [x for x in T[k + 1:k + 4] if x[1] != "補助記号"]
    if nxt and nxt[0][1] == "副詞" and len(nxt) > 1:  # と判然云った
        nxt = nxt[1:]
    if nxt and nxt[0][1] == "名詞" and len(nxt) > 1 and nxt[1][1] == "動詞":
        nxt = nxt[1:]
    return 1 if nxt and nxt[0][1] == "動詞" and _SAY.match(nxt[0][0]) else 0


def _g_towhen(T, k):
    return 1 if _at(T, k, ("と",), "助詞") and T[k][2] == "接続助詞" and k and T[k - 1][1] == "動詞" and _at(T, k + 1, ("、",)) else 0


def _g_tejoin(T, k):
    return 1 if _at(T, k, ("て", "で"), "助詞") and k and T[k - 1][1] in ("動詞", "助動詞") and _at(T, k + 1, ("、",)) else 0


def _g_final(word):
    return lambda T, k: 1 if _at(T, k, (word,), "助詞") and T[k][2] == "終助詞" else 0


def _g_na(T, k):
    return 1 if _at(T, k, ("な",), "助動詞") and k and T[k - 1][1] == "形状詞" and _at(T, k + 1, None, "名詞") else 0


def _g_nolink(T, k):
    return 1 if (_at(T, k, ("の",), "助詞") and T[k][2] == "格助詞" and k and T[k - 1][1] in ("名詞", "代名詞")
                 and _at(T, k + 1, None, "名詞")) else 0


# (form as filed, what it does = the target, matcher). Earlier = asked first.
GRAMMAR_FORMS = [
    ("〜ている", "an action going on, or a state that holds after it happened: 'is sitting', 'is lying there', 'has been'", _g_teiru),
    ("〜れる/られる", "passive: the one in the sentence has it done to them ('was wrapped in', 'is said to be', 'was supported by')", _g_passive),
    ("〜せる/させる", "makes or lets someone or something do it", _g_causative),
    ("〜ながら", "two things at the same time: while doing one, doing the other", _g_after_v("ながら")),
    ("〜ようになる", "came to: a change that came about ('came to be able to draw')", _g_younaru),
    ("〜ように", "in the way of, as if: doing it like that ('as if peering in')", _g_youni),
    ("〜そう", "looks like, seems about to: how it looks, not what is ('looks like she will die')", _g_sou),
    ("〜てみる", "try doing it and see", _g_tehelper("見み")),
    ("〜てくる", "has kept going up to now, or comes toward ('have walked together until now')", _g_tehelper("来くき")),
    ("〜ずに", "without doing it", _g_zuni),
    ("〜たまま", "still as it was: did one thing and stayed that way", _g_tamama),
    ("しか〜ない", "nothing but, only: しか with a 'not' after it", _g_shika),
    ("〜ほど", "so much that, to the point of", _g_after_v("ほど")),
    ("〜のか", "asking or wondering: is it that …?", _g_noka),
    ("〜んです", "explaining or giving the reason: it's that …, you see", _g_ndesu),
    ("〜の〜 (description)", "の inside a description marks what it is about: 'a face whose outline is soft' (the の works like が there)", _g_nosubj),
    ("〜と (quote)", "marks the words said or thought: 'I'm going to die,' she says", _g_quote),
    ("〜と、 (when)", "when, as: while the first thing was going on, the second happened", _g_towhen),
    ("〜て、", "and then: joins one action to the next, the first leading into the second", _g_tejoin),
    ("〜な (sentence end)", "said to oneself: '… I see', '…, huh' (a thought, not a 'don't')", _g_final("な")),
    ("〜ね", "looking for agreement: right? isn't it?", _g_final("ね")),
    ("〜とも", "of course, certainly: strong agreement at the end of a statement", _g_final("とも")),
    ("〜もの", "giving a reason, a little pleading: because …", _g_final("もの")),
    ("〜わ", "soft emphasis at the end (in older texts mostly a woman speaking)", _g_final("わ")),
    ("〜だけ", "only, just that", _g_after_v("だけ")),
    ("〜な + noun", "joins a な-word to the noun it describes (quiet → a quiet voice)", _g_na),
    ("〜の + noun", "the first noun owns or narrows the second: X's Y, the Y of X", _g_nolink),
]


def sentence_grammar(ja: str) -> list:
    """Every form of the table in a sentence, in table order: {form, what, piece (as written), phrase (around it)}."""
    T = _gtoks(ja)
    out = []
    for form, what, m in GRAMMAR_FORMS:
        for k in range(len(T)):
            n = m(T, k)
            if not n:
                continue
            piece = "".join(x[0] for x in T[k:k + n])
            a = k
            while a > 0 and k - a < 3 and T[a - 1][1] not in ("補助記号",) and not (T[a - 1][1] == "助詞" and a < k):
                a -= 1
            b = min(len(T), k + n + 2)
            while b > k + n and T[b - 1][1] == "補助記号":
                b -= 1
            out.append({"form": form, "what": what, "piece": piece, "phrase": "".join(x[0] for x in T[a:b]).strip("、。「」")})
            break
    return out


# ---------------------------------------------------------------- what a sentence is built of
# "making sure when someone is learning a sentence that they have some amount of understanding of more than just the raw
# basic vocab, but also what all the modification do to the meaning and how the translation is arrived at in almost
# complete sum total" / "the main unit in translating text is usually per sentence … our efforts should be focused on
# mastering the meaning there". So the whole-sentence circle lists every piece that is not a content word (particles,
# endings, joins, a clause describing a noun) and is crossed only when his replies have shown nearly all of them.
# Content words are the word walk's job. What each piece does comes from GRAMMAR_FORMS first, then this basics table;
# a piece neither knows gets "" and the model works it out from the translation.
def _basic(T, k) -> str | None:
    s, p1, p2 = T[k][0], T[k][1], T[k][2]
    prev = T[k - 1] if k else ("", "", "", "")
    nxt = T[k + 1] if k + 1 < len(T) else ("", "", "", "")
    if p1 == "助詞":
        if s in _FINAL_P and prev[0][-1:] and re.match(r"[ぁ-ん]", prev[0][-1]) and nxt[0] in ("", "、", "」", "。", "！", "？"):
            return _FINAL_P[s]  # 死にますとも、: UniDic calls it 接続助詞
        if s == "と" and prev[0] in ("、", "」", "』"):
            return "marks the words said or thought: the quote ends here"
        if s == "と" and prev[1] == "副詞":
            return "makes the word before say how it's done (ぱっちりと = wide open)"
        if s == "で" and prev[0] in ("そこ", "それ") and nxt[0] == "、":
            return "with the word before it: 'so then', 'and so'"
        if s == "に" and prev[0] == "とも":
            return "ともに together: 'together with'"
        if s == "は" and prev[1] in ("助詞", "助動詞"):
            return "contrast: picks this out against other cases ('at least', 'as for …')"
        if s == "は" and p2 == "係助詞":
            return "the topic: what the sentence is about (as for …)"
        if s == "が":
            return "but" if p2 == "接続助詞" else "who or what does it, or is it (the subject)"
        if s == "を":
            return "what the action is done to (the object)"
        if s == "に":
            return "where, onto, into, at what time or to whom: the place or target"
        if s == "で":
            return "where it happens, or with what or how (in, with, by)"
        if s == "へ":
            return "toward"
        if s == "から":
            return "because" if p2 == "接続助詞" else "from"
        if s == "まで":
            return "until, as far as"
        if s == "より":
            return "than, or from"
        if s == "と":
            return "and, with (or the same as)"
        if s == "や":
            return "and (among other things)"
        if s == "も":
            return "also, too, even"
        if s == "か":
            return "a question, or 'or'"
        if s in ("て", "で"):
            return "and, -ing: joins this verb to what comes next"
        if s == "ば":
            return "if"
        if s in ("けど", "けれど", "けれども"):
            return "but"
        if s == "し":
            return "and also (adding one more reason or fact)"
        if s == "ので":
            return "because"
        if s == "のに":
            return "although, even though"
        if s == "ても" or (s == "も" and prev[0] in ("て", "で")):
            return "even if"
        if s in ("の", "ん") and p2 == "準体助詞":
            return "turns what comes before into a thing or a situation ('the fact that …', 'it's that …')"
        if s == "の":
            return "links two nouns: the first owns or narrows the second (X's Y)"
        if s in ("しか", "だけ", "ほど", "など", "ばかり", "さえ", "すら"):
            return {"しか": "only (with a 'not' after it)", "だけ": "only, just", "ほど": "so much that, to the point of",
                    "など": "and so on, things like", "ばかり": "nothing but, just", "さえ": "even", "すら": "even"}[s]
        return ""
    if p1 == "助動詞":
        lem = T[k][3]
        if lem == "た":
            if s in ("たら", "だら"):  # #105: the tagger gives たら the lemma た; it is the conditional, not the past
                return "if, when, once (that happens)"
            return "past: it happened"
        if lem in ("ない", "ぬ", "ず"):
            return "not"
        if lem == "ます":
            return "polite (no change in meaning)"
        if lem == "たい":
            return "want to"
        if lem in ("れる", "られる"):
            return "passive (has it done to them), or 'can'"
        if lem in ("せる", "させる"):
            return "makes or lets someone do it"
        if lem in ("だ", "です"):
            if s == "な" and _at(T, k + 1, None, "名詞"):
                return "joins a な-word to the noun it describes (quiet → a quiet voice)"
            if s == "に" and prev[1] == "形状詞":
                return "turns it into how: -ly (静かに = quietly)"
            if s in ("だろう", "でしょう"):
                return "probably, I suppose"
            if s == "で" and _at(T, k + 1, ("ある", "あっ", "あり"), "動詞"):
                return "である: 'is', in written style"
            if s == "で" and _at(T, k + 1, ("、",)):
                return "is …, and (it is X, and then)"
            return "is (it is)"
        if lem in ("う", "よう"):
            return "let's, or will (an intention)"
        if lem == "まい":
            return "won't, surely not"
        return ""
    if p1 == "動詞" and p2 == "非自立可能" and prev[1] == "助詞" and prev[0] in ("て", "で"):
        return {"い": "", "見": "try doing it", "み": "try doing it", "き": "has come to, has been … up to now",
                "く": "comes … (toward now)", "しま": "completely, or regrettably", "お": "in advance, ready"}.get(s[:2], "") \
            or {"い": "", "見": "try doing it", "み": "try doing it", "来": "has come to", "き": "has come to",
                "く": "comes", "お": "in advance"}.get(s[:1], "")
    return None


def sentence_pieces(ja: str) -> list:
    """Every non-content piece of a sentence in reading order: {n, piece, phrase, what}. A table form (ている, ように)
    is one piece; a clause right before a noun is a piece of its own ('寝た → 女': it describes the woman)."""
    T = _gtoks(ja)
    out, k = [], 0

    def phrase(a, b):
        a0 = a
        while a0 > 0 and a - a0 < 2 and T[a0 - 1][1] not in ("補助記号",) and not (T[a0 - 1][1] == "助詞" and a0 < a):
            a0 -= 1
        b0 = min(len(T), b + 1)
        while b0 > b and T[b0 - 1][1] == "補助記号":
            b0 -= 1
        return "".join(x[0] for x in T[a0:b0]).strip("、。「」『』")

    while k < len(T):
        hit = None
        for form, what, m in GRAMMAR_FORMS:
            if form in ("〜な + noun", "〜の + noun"):  # the basics say these the same way, per token
                continue
            n = m(T, k)
            if n:
                # passive / causative match at the verb: the piece is the ending, the verb is the phrase
                a = k + 1 if form in ("〜れる/られる", "〜せる/させる") else k
                hit = (a, k + n, what)
                break
        if hit:
            a, b, what = hit
            if a > k:  # the verb itself is a content word
                k = a
            out.append({"piece": "".join(x[0] for x in T[a:b]), "phrase": phrase(a, b), "what": what})
            k = b
        else:
            what = _basic(T, k)
            if what is not None and not (what == "" and T[k][1] == "動詞"):
                out.append({"piece": T[k][0], "phrase": phrase(k, k + 1), "what": what})
            k += 1
        # a clause right before a noun describes it (仰向に寝た女: the woman who lay face up)
        j = k - 1
        if (0 <= j < len(T) - 1 and T[j][1] in ("動詞", "助動詞") and T[j + 1][1] == "名詞" and T[j + 1][2] != "数詞"
                and not (T[j][1] == "助動詞" and T[j][3] in ("だ", "です") and T[j][0] in ("な", "の"))):
            nn = j + 1  # the noun phrase it describes may run on (世界最初の映画): name its start, not its end
            while nn + 1 < len(T) and T[nn + 1][1] in ("名詞", "接尾辞"):
                nn += 1
            head = "".join(x[0] for x in T[j + 1:nn + 1])
            out.append({"piece": f"{T[j][0]}→{head}", "phrase": phrase(max(0, j - 1), nn + 1),
                        "what": f"the words before describe what comes after ({head}…): 'the … that / who …'"})
    for n, x in enumerate(out, 1):
        x["n"] = n
    return out


def part_words(d: dict) -> dict:
    tid, start, end, depth = d.get("text_id", ""), int(d.get("start", 0)), int(d.get("end", 0)), int(d.get("depth", 2))
    doc = load_json(text_path(tid), None)
    if not doc or depth < 3:
        return {"words": []}
    sents = doc["sentences"][start:end]
    plan = (doc.get("plans") or {}).get(f"{start}-{end}") or {}
    p = progress()
    known = {v["ja"] for v in p["items"].values() if v.get("streak", 0) >= 2}
    taken = {k["ja"].strip("〜~～ ") for k in plan.get("key", [])}
    since = _fresh_since(p, tid, d.get("hours"))
    out = []

    def add(ja, reading, en):
        ja = ja.strip("〜~～ ")
        reading = reading or text_reading(sents, ja) or ("" if KANJI.search(ja) else hira(ja))
        if not reading and TAGGER:
            reading = "".join(hira(getattr(x.feature, "kana", "") or "") for x in TAGGER(ja))
        if (not ja or ja in known or ja in taken or not en
                or any(ja in t or t in ja for t in taken if len(t) >= 2)):
            return
        taken.add(ja)
        out.append({"ja": ja, "reading": reading, "en": en[:80], "status": word_status(p, ja, since), "age": word_age(ja)})

    if depth >= 3:
        for x in plan.get("skim", []):
            add(x["ja"], text_reading(sents, x["ja"]) or "", x.get("en", ""))
        for s in sents:
            for w in s.get("words", []):
                if w["ja"].strip("〜~～ ") in s["ja"]:
                    add(w["ja"], w.get("reading", ""), w.get("en", ""))
    if depth >= 4 and TAGGER:
        for s in sents:
            toks = list(TAGGER(s["ja"]))
            for k, w in enumerate(toks):
                f = w.feature
                if f.pos1 not in _CONTENT_POS or getattr(f, "pos2", "") in ("固有名詞", "数詞") or w.surface in _PLAIN:
                    continue
                if not re.search(r"[ぁ-んァ-ン一-龯]", w.surface) or (f.pos1 == "動詞" and getattr(f, "pos2", "") == "非自立可能"
                                                                     and not KANJI.search(w.surface)):
                    continue  # bare する/いる/ある helpers
                ents = _token_entries(toks, k, n_entries=1, n_senses=1)[0]
                if not ents:
                    continue
                gl = ents[0][1][0][0] if ents[0][1] else ""
                run = [w]  # a verb or adjective with its endings, as it is said (坐って, not 坐っ)
                if f.pos1 in ("動詞", "形容詞"):
                    for x in toks[k + 1:k + 4]:
                        if x.feature.pos1 == "助動詞" or (x.feature.pos1 == "助詞" and x.surface in ("て", "で")):
                            run.append(x)
                        else:
                            break
                surf = "".join(x.surface for x in run)
                r = "".join(hira(getattr(x.feature, "kana", "") or "") for x in run) if KANJI.search(surf) else ""
                add(surf, r, "; ".join(gl.split("; ")[:2]))
    order = {"miss": 0, "due": 1, "": 2, "rest": 3, "ok": 4}  # missed today first; the page skips rest and ok
    return {"words": sorted(out, key=lambda w: order.get(w["status"], 2))}


# ---------------------------------------------------------------- teaching by circling
# "If I don't know something teach me don't tell me ... circle the concept until I am ready to move on ... a process
# of trying and failing is core to it." So the tutor never answers its own question. Each turn the model judges the
# learner's last reply against a TARGET and picks ONE smaller next move: a narrower question, an either/or, a sentence
# to hear again, a word to guess, a clue. A single word's meaning is given only after two failed tries at that word,
# and then the learner has to use it. The server checks the model's move before it goes out (see circle()).
# What worked is kept in progress.json ("teach_moves", "teach_notes") and shown to the model next time.
MOVES = ["narrow", "choice", "replay", "find", "word", "clue", "give_word", "confirm"]
CIRCLE_SCHEMA = {"type": "object", "properties": {
    "assess": {"type": "string", "enum": ["got_it", "closer", "not_yet"]},
    "react_en": S, "move": {"type": "string", "enum": MOVES}, "say_en": S, "say_ja": S,
    "sentence": {"type": "integer"}, "word_ja": S, "word_reading": S, "word_en": S,
    "answer_lang": {"type": "string", "enum": ["en", "ja"]}, "note": S, "named": S,
}, "required": ["assess", "react_en", "move", "say_en", "say_ja", "sentence", "word_ja", "word_reading", "word_en",
                "answer_lang", "note", "named"]}

CIRCLE_SYSTEM = f"""You are a Japanese tutor who teaches ONLY by asking. {LEARNER}
The learner is working toward ONE TARGET about one part of a text. You NEVER say the target, never translate a
sentence of the text, never explain the answer. The learner learns by trying, failing, and trying something smaller.
Each turn, read the conversation and do two things.

1. "assess" the learner's LAST reply against the TARGET:
   got_it = they expressed ALL the main pieces of the target, in any words, English or Japanese (small details and
   grammar don't matter). closer = ANY right piece, however small ("something about a woman" is closer: there is a
   woman). not_yet = wrong, empty, or "I don't know".
   The same meaning in other words is got_it: "face up" for "on her back", "folding his arms" for "arms crossed",
   "she looked healthy, not like someone dying" for "she didn't look like she was dying".
   A literal rendering is got_it too: "I've seen such a dream" for "I had a dream like this" (in Japanese a dream is
   SEEN: 夢を見る); for a WORD's target, "this kind of" for こんな "like this / such" and "absolute white" for 真白 "pure
   white". When the reply already carries the meaning, never answer "good start" or "very close" and push for a nicer
   word. (A word's meaning alone never crosses a SENTENCE's target: the sentence still needs its other pieces.)
   この / その / あの / それ: what it points at is only what the translation of its sentence shows ("lying within it":
   その中 = within the hair, not the face). Never name a thing it points at that the translation doesn't; "there" for
   その中に is closer ("in there"), not wrong.
   The OPPOSITE of the target, or a guess about something else, is not_yet even when it is on the same subject:
   "looks like she is dying" when the target is "doesn't look like she is dying"; "sleeping" for "on her back".
   Never say "Yes" to something that is not in the text.
   A WORD's target is its core meaning. Any form of it is got_it: "dying", "to die", "I'm dying", "will die" are
   one meaning. Tense, politeness, nuance and grammar are NOT part of a word's target unless the target names them.
   Judge the WHOLE conversation: once any reply has given the target (even with "I don't know" around it), it is got_it.
   "react_en": ONE short sentence that names what they got right ("Yes, there is a woman."), or just "Okay."
   It must not add any fact they did not say. When closer, the next move asks for a piece that is still missing:
   if the target has two halves and they have one, say so and ask only for the other half.
   When the reply is partly right, the next question aims at the EXACT piece that was wrong (a word, an ending, one
   detail) and stays there. Do not zoom out to "what does the whole sentence say?" because something was wrong.
   HOW THE REPLY REACHES YOU: through speech recognition set to ONE language (given as HEARD AS). Japanese words the
   learner says aloud inside an English reply arrive mangled into English-sounding words: "moshinemas" = もう死にます,
   "she need" = 死に, "udaygumi" = 腕組み, "makura" = 枕. Read odd English words by SOUND against the words of the part
   and give credit for what they were saying. A hedge ("I'm not sure", "I don't know" after a real answer) does not
   cancel the answer: judge the answer. If they give you advice about the teaching, follow it in your next move.
   When the last reply comes as SEVERAL READINGS of the same audio, the local English reading is the best witness for
   English words and the local Japanese reading for Japanese words. "WORDS OF THIS PART HEARD" were matched by sound
   against the part and checked against the English reading: treat them as said by the learner in Japanese.
   A Japanese reading of plainly English speech is the reader translating, not the learner: ignore it then.

2. If not got_it, pick ONE next "move", SMALLER than the last one, and write what the tutor says in "say_en"
   (one or two short sentences, ending in a question):
   - narrow: ask about one piece of the target (who? what is she doing? where?), answerable from one sentence.
     Put that sentence's number in "sentence".
   - choice: a question with two options, one of them right.
   - replay: one sentence will be played again ("sentence" = its number). Ask what they catch in it.
   - find: that sentence will be played with the sentences around it. Ask the learner to pick out and SAY BACK, in
     Japanese, the part where something happens ("which words are her speaking?", "where does he sit?"). Use it
     before pointing at a word yourself: finding the spot is their job. answer_lang = ja.
   - word: point at ONE word or phrase of the part that is blocking them ("word_ja" copied exactly from the part,
     "word_reading" in hiragana, "sentence" = where it is). Ask them to guess its meaning.
   - clue: a clue for that same word WITHOUT its meaning: what a kanji in it means, a word it sounds like, what kind
     of word it is, the situation, or a simple new example sentence in "say_ja". Then ask again.
   - give_word: ONLY when GIVE_WORD says allowed. "word_en" = that word's meaning in 1-4 words.
     say_en then asks what the sentence, or the point, says now. Do not add anything else.
   A word goes: word (they guess) -> clue (your clue, they guess again) -> give_word. Not faster.
   Never mention sentence numbers to the learner; say "this sentence".
   If got_it: move = confirm, say_en = one short sentence of praise that names what they worked out, keeping every
   detail they gave in their words ("not AT ALL like death", "said it CLEARLY"): never shorten it to less than they said.
   If the learner names a piece of the text they don't understand ("what does とも mean?", "I don't know what the
   shinimasu tomo means", "I don't get the part after that"), that piece is the subject of your next move: "word_ja" =
   that piece copied from the part, move word or clue on it. Do not answer it outright, and do not ignore it.
   After "I don't know", go smaller; never ask the same question in the same words twice.
   After a not_yet, the next question must be one the learner can LIKELY ANSWER: a choice between two, or a question
   built on what was already said or shown in this conversation. Never two open questions in a row about things the
   learner has not shown they know: that is the loop that makes a learner feel stupid, and it teaches nothing.
   "say_ja": optional simple Japanese to speak first (a question in easy Japanese, or an example sentence), else "".
   "answer_lang": the language you expect the reply in (en unless you asked them to say something in Japanese).
   "word_en" stays "" except in give_word. "sentence" = -1 when no sentence is meant.
   "note": one line for your notebook: what the learner showed they know or lack this turn.
   "named": the piece of the text the learner just said they don't understand or asked about, copied exactly from the
   part (e.g. "とも"), else "".
   If a turn says the learner was shown their own earlier step (a "ladder"), build on it: it worked for them once."""


def moves_brief(p: dict) -> str:
    tm = p.get("teach_moves") or {}
    rows = [f"{m} {v[0]} worked / {v[1]} didn't" for m, v in tm.items() if sum(v)]
    notes = [n.get("note", "") for n in (p.get("teach_notes") or [])[-6:] if n.get("note")]
    rem = [r["text"] for r in (p.get("remarks") or [])[-4:]]
    return ("Moves tried with this learner so far: " + ("; ".join(rows) or "(none yet)") +
            ("\nRecent notebook lines:\n- " + "\n- ".join(notes) if notes else "") +
            ("\nWhat the learner said about the teaching lately (take it seriously):\n- " + "\n- ".join(rem) if rem else ""))


def _near(a: str, b: str) -> bool:
    a, b = re.sub(r"[^a-z ]", "", a.lower()), re.sub(r"[^a-z ]", "", b.lower())
    if len(b) < 20 or len(a) < 20:
        return False
    return b in a or difflib.SequenceMatcher(None, a, b).ratio() > 0.72


def _circle_log(d, kind, turns, out):
    if not sim_run():
        LAST_REAL[0] = time.time()
    log.info("circle %s", json.dumps({**({"sim": sim_run()} if sim_run() else {}), "part": d.get("part"), "kind": kind, "key": d.get("key"), "turn": len(turns),
                                      "reply": (turns[-1].get("reply") if turns else "")[:200], "assess": out["assess"],
                                      "move": out["move"], "word": out["word_ja"], "gave": out["word_en"], "sent": out["sentence"],
                                      "react": out["react_en"][:120], "say_ja": out["say_ja"][:80], "say": out["say_en"][:160],
                                      "note": out["note"]}, ensure_ascii=False))


_PRONS = {"his", "her", "hers", "their", "theirs", "one's", "ones", "someone's", "my", "your", "its", "him", "them", "me",
          "you", "she", "he", "they", "i", "it", "oneself", "herself", "himself", "themselves", "someone", "somebody"}
_STOPW = set("a an the to of in on at is are was were be being been and or that this with as for by into onto from very just "
             "so will would can could shall should may might must am do does did have has had not no all any some".split())
_GENERIC = {"means", "mean", "meaning", "thing", "things", "something", "way", "kind", "part", "word", "words", "sentence",
            "like", "look", "looks", "about", "what", "which", "there", "here", "certain"}


def _words(x: str) -> list:
    out = []
    for w in re.findall(r"[a-z']+", (x or "").lower().replace("’", "'")):
        w = w.strip("'")
        if w.endswith("'s") and w not in _PRONS:
            w = w[:-2]
        out.append("X" if w in _PRONS else w)
    return [w for w in out if w]


def _forms(w: str) -> set:
    """die -> die, dies, died, dying, diing; clear -> clear, clears, cleared, clearing (plain inflections only)"""
    f = {w, w + "s", w + "d", w + "ed", w + "ing", w + "ly"}
    if w.endswith("ie"):
        f.add(w[:-2] + "ying")
    if w.endswith("e"):
        f |= {w[:-1] + "ing", w[:-1] + "y"}
    return f


def gives_away(said: str, meaning: str) -> str:
    """The alternative of a word's meaning that `said` spells out, or "". Precision over recall: a flagged line is
    replaced by a plainer move, so a false alarm costs a good move. Catches 'on her back' for "lying on one's back",
    'very clearly' for "clearly / distinctly", '(to die)' for "I will die". Misses synonyms ('face up')."""
    sw = _words(said)
    joined = " " + " ".join(sw) + " "
    for alt in [x.strip(" .,'\"") for x in re.split(r"[/;,]| or ", re.sub(r"\([^)]*\)", " ", meaning or ""))]:
        aw = _words(alt)
        content = [w for w in aw if w not in _STOPW and w != "X" and w not in _GENERIC]
        if not content:  # a meaning of small words only ("(not) at all / by no means"): its negated phrases, as phrases
            # (2026-12-07: "it's like saying 'not by any means' or 'not at all'" got through; "any word at all" must not flag)
            runs = []
            if "(not)" in (meaning or ""):
                runs.append(["not"] + aw)
            if aw[-2:] == ["no", "means"]:
                runs += [aw, ["not"] + aw[:-2] + ["any", "means"]]
            if any(len(r) >= 3 and (" " + " ".join(r) + " ") in joined for r in runs):
                return alt
            continue
        if len(content) == 1:  # one meaning word: it, or a plain inflection of it (5+ letters: its first 5 letters)
            c = content[0]
            if (len(c) >= 5 and any(w.startswith(c[:5]) for w in sw if w not in _GENERIC)) or (_forms(c) & set(sw)):
                return alt
            continue
        for n in range(len(aw), 1, -1):  # several: any run of 2+ of its words, in order, that holds a meaning word
            for i in range(0, len(aw) - n + 1):
                win = aw[i:i + n]
                if any(w in content for w in win) and (" " + " ".join(win) + " ") in joined:
                    return alt
    return ""


_INTENS = {"pure", "absolute", "absolutely", "complete", "completely", "total", "totally", "utter", "utterly", "stark",
           "snow", "pitch", "entirely", "perfectly", "deep", "bright", "very", "really", "all", "fully"}


def means_hit(reply: str, meaning: str) -> str:
    """The alternative of a meaning that a reply GIVES, or "": gives_away's checks, plus a whole alternative said as a
    phrase even when its words are small ("this kind of"), plus an intensifier and the same head word ("absolute
    white" for "pure white"). 2026-12-07 23:46 "…" for こんな was "a good start", and 00:03 "…" for 真白 was "very close": both right, both pushed further."""
    if not reply or not meaning:
        return ""
    hit = gives_away(reply, meaning)
    if hit:
        return hit
    rw = _words(reply)
    joined = " " + " ".join(rw) + " "
    for alt in [x.strip(" .,'\"") for x in re.split(r"[/;,|]| or ", re.sub(r"\([^)]*\)|\[[^\]]*\]|\d\)", " ", meaning))]:
        aw = _words(alt)
        if len(aw) >= 2 and (" " + " ".join(aw) + " ") in joined:
            return alt
        if len(aw) == 2 and aw[0] in _INTENS and aw[1] in rw and any(w in _INTENS for w in rw):
            return alt
    return ""


def word_meanings(word: str, sents: list) -> str:
    """The dictionary senses of a word as used in these sentences, as plain text for means_hit."""
    ctx = next((x["ja"] for x in sents if word and word in x["ja"]), "")
    line = dict_line(word, ctx)
    return line.split(":", 1)[1] if ":" in line else line


# a tutor question that names a part of the sentence still to do (#100): "the second half", "the rest of it", "what does he want"
_REST_Q = re.compile(r"\b(second|other|last|latter|next) (half|part|bit|piece|clause)\b|\bthe rest\b|\brest of (it|the|this|that)\b|"
                     r"\bremaining\b|\bwhat (do you think )?(he|she|they|it) (wants?|does|do|is going|will)\b|\b(and|but) then\b", re.I)
_SENT_REF = re.compile(r"\b(the|this|that)\s+(very\s+)?(last|first|final|next|previous|second|third|fourth|fifth|other)\s+"
                       r"(one|sentence|line)(\s+(of|in)\s+(the|this)\s+(text|part|passage|story|section))?\b|\bsentence\s+\d+\b", re.I)


# Sentence-final particles: a small HAND table (not from a dictionary file; UniDic tags 死にますとも's とも as 接続助詞,
# the same as "even if" とも, and the 12b model glossed it "(quotation)" / "even, also"). Used only when the piece sits at
# the end of a statement: after kana, then 。 」 ！ ？ or 、と / 、って (a quoted line) or the end of the sentence.
_FINAL_P = {"とも": "of course / certainly (strong agreement)", "よ": "telling the listener (I tell you)",
            "ね": "seeking agreement (right? / isn't it)", "よね": "checking agreement (right?)", "ぞ": "strong emphasis",
            "ぜ": "casual emphasis", "かな": "I wonder", "かしら": "I wonder (soft)"}


def piece_note(sents: list, piece: str) -> str:
    if piece not in _FINAL_P:
        return ""
    for x in sents:
        for m in re.finditer(re.escape(piece), x["ja"]):
            before, after = x["ja"][:m.start()], x["ja"][m.end():]
            if before and re.match(r"[ぁ-ん]", before[-1]) and re.match(r"(?:$|[。」！？!?…]|、\s*(?:と|って))", after):
                return _FINAL_P[piece]
    return ""


_PRAISE = re.compile(r"^\s*(yes|yeah|yep|exactly|right|correct|good|great|perfect|nice|well done|that'?s (it|right)|spot on)\b", re.I)


def praise_twice(react: str, say: str) -> bool:
    """A crossed circle: say_en only repeats react_en (praise again, or the same point again), so it is dropped. A
    question or new content stays."""
    if not react or not say or "?" in say:
        return False
    if _PRAISE.search(react) and _PRAISE.search(say):
        return True
    a, b = set(re.findall(r"[a-z']{3,}", react.lower())), set(re.findall(r"[a-z']{3,}", say.lower()))
    return bool(b) and len(a & b) / len(b) >= 0.5


# A bare "mean" is no question: "…" (an answer, 2026-12-07 19:59) became a side trip to 死に.
_ASKCUE = re.compile(r"\b(what'?s|what is|what does|what do|don'?t (?:really |quite |fully )?(?:know|get|understand)|not sure what|no idea what)\b|[?？]"
                     r"|って何|ってなに|って？|わから|分から", re.I)
# a question about how the words join, naming no piece (23:53: "…",
# judged got_it and the walk went on to the next word). Not "which part is which": at 20:45 that was about the kanji
# inside 仰向 ("…"), and the joined piece (に) would have been the wrong answer to it.
_GRAMCUE = re.compile(r"\bgrammar\b|how (?:does |do )?(?:it|they|this|these|that) (?:fits?|goes|go|connects?|joins?) together", re.I)


def joining_piece(sents: list, focus: str) -> str:
    """For a grammar question that names no piece: the particle or ending joined to the word being worked on, in its
    sentence (輪郭の柔らかな: の; 坐っている: ている), else the one just before it. A guess at what he meant; the piece circle
    carries his own words, so it can widen from there."""
    if not TAGGER or not focus:
        return ""
    for x in sents:
        s = x["ja"]
        i = s.find(focus)
        if i < 0:
            continue
        toks, pos = [], 0
        for w in TAGGER(s):
            toks.append((pos, w.surface, w.feature.pos1))
            pos += len(w.surface)
        end = i + len(focus)
        after = []
        for p0, surf, p1 in toks:
            if p0 < end:
                continue
            if p1 == "助詞" and surf not in ("て", "で"):  # a particle: on its own (の), never tacked on (いると -> いる)
                if not after:
                    after.append(surf)
                break
            if p1 in ("助詞", "助動詞") or ((after or focus.endswith(("て", "で"))) and p1 == "動詞"
                                            and surf in ("い", "いる", "おり", "ある")):
                after.append(surf)
                continue
            break
        if after:
            return "".join(after)
        before = [t for t in toks if t[0] + len(t[1]) == i]
        if before and before[0][2] in ("助詞", "助動詞"):
            return before[0][1]
    return ""


def asked_piece(reply: str, sents: list, focus: str) -> str:
    """The piece of the part a reply asks about, when the model missed it (his words, 2026-12-07: "I don't know what
    the Shini Mas Tomo means"): an asking cue, then a word written in letters that sounds exactly like one word of the
    part (3+ letters), outside the word being worked on. Japanese in the reply is matched as written."""
    if not reply or not _ASKCUE.search(reply) or not TAGGER:
        return ""
    # letters as written, and each space-separated chunk joined up ("Kon-Na" -> konna)
    words = {_squash(w) for w in re.findall(r"[A-Za-z]+", reply)} | {_squash(w) for w in reply.split() if re.search(r"[A-Za-z]", w)}
    words.discard("")
    # "…" (21:23, the word being worked on was 静か): the word written together with the small piece
    # after it (or before it) names that piece. Looked for first, so こんな elsewhere in the part doesn't win.
    if focus:
        for x in sents:
            toks = [(w.surface, hira(getattr(w.feature, "kana", "") or "")) for w in TAGGER(x["ja"])]
            for (s1, k1), (s2, k2) in zip(toks, toks[1:]):
                if "*" in (k1, k2) or not k1 or not k2 or romaji(k1 + k2) not in words:
                    continue
                if s1 == focus and re.fullmatch(r"[ぁ-ん]+", s2):
                    return s2
                if s2 == focus and re.fullmatch(r"[ぁ-ん]+", s1):
                    return s1
    for x in sents:
        for w in TAGGER(x["ja"]):
            surf = w.surface
            if not re.search(r"[ぁ-んァ-ン一-龯]", surf) or (focus and surf in focus):
                continue
            if len(surf) >= 2 and surf in reply:
                return surf
            kana = hira(getattr(w.feature, "kana", "") or "")
            r = romaji(kana) if kana and kana != "*" else ""
            if len(r) >= 3 and r in words:
                return surf
    return ""


_UNVOICE = str.maketrans("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ", "かきくけこさしすせそたちつてとはひふへほはひふへほ")


def _near1(a: str, b: str) -> bool:
    """Same letters, or (4+ letters) one letter added, dropped or changed: Chrome wrote ざね as Zane, Zana, zhane."""
    if a == b:
        return True
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:i] + t[i + 1:] == s for i in range(len(t)))


# "…" (23:57): no asking word of _ASKCUE, still a question
_PIECECUE = re.compile(r"\bwant(?:ed)? to know\b|\bis doing\b|\bdoing in\b|\bdo(?:es)? it do\b", re.I)  # not "means": "Uri means melon" is telling


def focus_piece(reply: str, focus: str):
    """A kanji INSIDE the word being worked on that his question names by its sound. 2026-12-07 23:55-23:57, on 瓜実顔:
    "Uri means melon, but what does Zane mean?", asked three times and never answered: UniDic keeps 瓜実 as one word
    (so asked_piece had no ざね to match) and asked_piece skips the word being worked on anyway. The word's reading is
    split by kanji (瓜 alone reads うり, so 実 is ざね here); the sound he names latest in his reply wins (he named うり
    first, as the part he knew). -> (kanji, reading here, reading without the voicing: さね) or None"""
    if not reply or not focus or not TAGGER or not (_ASKCUE.search(reply) or _PIECECUE.search(reply)):
        return None
    words = [(m.start(), _squash(m.group())) for m in re.finditer(r"[A-Za-z]+", reply)]
    parts = []
    for t in TAGGER(focus):
        s, k = t.surface, hira(getattr(t.feature, "kana", "") or "")
        if not k or k == "*" or not re.fullmatch(r"[一-龯々]+", s):
            continue
        if len(s) == 1:
            parts.append((s, k))
        elif len(s) == 2:
            one = lambda c: hira(getattr(TAGGER(c)[0].feature, "kana", "") or "") if TAGGER(c) else ""
            a, b = one(s[0]), one(s[1])
            if a and a != "*" and k.startswith(a) and len(k) > len(a):
                parts += [(s[0], a), (s[1], k[len(a):])]
            elif b and b != "*" and k.endswith(b) and len(k) > len(b):
                parts += [(s[0], k[:-len(b)]), (s[1], b)]
    best = None
    for c, r in parts:
        rr = romaji(r)
        if len(rr) < 3:
            continue
        for pos, w in words:
            if _near1(rr, w) and (best is None or pos > best[0]):
                best = (pos, c, r)
    if not best or len(parts) < 2:
        return None
    _, c, r = best
    return c, r, r[0].translate(_UNVOICE) + r[1:]


def answer_sentence(doc: dict, q: dict) -> int:
    """The sentence a whole-text question is most likely about: the most shared 2-character pieces with the model
    answer and the question (a plain overlap count; the questions don't say which sentence they come from)."""
    key = str(q.get("answer_ja", "")) + str(q.get("q_ja", ""))
    grams = {key[k:k + 2] for k in range(len(key) - 1)} - {"。", "、"}
    best, bi = -1, 0
    for i, x in enumerate(doc["sentences"]):
        sc = sum(1 for k in range(len(x["ja"]) - 1) if x["ja"][k:k + 2] in grams)
        if sc > best:
            best, bi = sc, i
    return bi


_STRONGER = re.compile(r"\b(strong(er)?|strength(en)?s?|emphasi[sz]\w*|intensif\w*|really not|not at all|no way|absolutely|"
                       r"definitely not|by no means|totally|completely|extremely|very much not)\b", re.I)


_OLD_MISC = ("archaic", "obsolete", "dated", "rare term")


def word_age(w: str, sent: str = "") -> str:
    """How this text's word stands today, in a short English line, or "" when it is written as it is now. JMdict decides, never a guess:
      - the spelling: JMdict's own tag on this written form (tools/build_kinf.py): rarely used (云う, 坐る), outdated
        kanji, search-only (匂, 滑か), irregular okurigana; today's spelling = the entry's first untagged one;
      - a spelling JMdict doesn't have at all, for a word UniDic knows under another spelling of the same reading
        (鋭どい -> 鋭い, 分る -> 分かる), and a kanji compound with its ending left off (仰向 -> 仰向け);
      - the word itself: archaic / obsolete / dated on its main sense; an adverb written in kanji that is now
        usually kana (到底).
    Two spellings both current (温かい / 暖かい, 腕組 / 腕組み, 眼 / 目) are not flagged: a first try did, tested
    21:4x. A word that is literary but tagged as none of these (判然) is not caught."""
    bare = (w or "").strip("〜~～ ")
    if not bare or not TAGGER:
        return ""
    toks = [t for t in TAGGER(bare) if t.feature.pos1 not in ("補助記号",)]
    content = [t for t in toks if t.feature.pos1 in _CONTENT_POS] or toks
    if not content:
        return ""
    t = content[0]
    if getattr(t.feature, "pos2", "") == "数詞":  # 拾っ read as the number 拾 (十): a misreading, not an old word
        return ""
    lemma = (getattr(t.feature, "lemma", "") or "").split("-")[0]
    base = getattr(t.feature, "orthBase", "") or t.surface
    reading = hira(getattr(t.feature, "kanaBase", "") or "")
    reading = "" if reading == "*" else reading
    notes = []
    tagged = [x for f in dict.fromkeys((bare, base)) for x in _kinf().get(f, [])
              if not reading or not x["kana"] or reading in x["kana"]]
    if tagged:
        x = tagged[0]
        label = {"rK": "a rarely used spelling", "oK": "an outdated kanji spelling", "sK": "an old spelling, not used today",
                 "io": "an older spelling (irregular okurigana)", "iK": "an irregular kanji spelling"}[x["tags"][0]]
        notes.append(label + (f": today written {x['now']}" + (f" ({w_})" if (w_ := old_what(base if base in _kinf() else bare, x["now"])) else "")
                              if x["now"] else ""))
    db = _dict()
    rows = []
    if db:
        q = "SELECT e.kanji, e.kana, e.senses FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? ORDER BY e.common DESC"
        rows = db.execute(q, (bare,)).fetchall()
        if not rows and len(bare) > 1 and _KANJI_ONLY.match(bare):  # okurigana left off (仰向 for 仰向け): before 仰 alone
            for form in (bare + "け", bare + "き"):
                rows = db.execute(q, (form,)).fetchall()[:1]
                if rows:
                    notes.append(f"an older spelling, the ending left off: today written {form} ({old_what(bare, form)})")
                    bare = base = form  # it is that word: its other checks run on the full form
                    break
        written_known = bool(rows) or bool(db.execute("SELECT 1 FROM form WHERE form IN (?, ?) LIMIT 1", (base, t.surface)).fetchone())
        # a spelling JMdict lacks, of a word UniDic has under another spelling read the same (鋭どい, 分る)
        if (not written_known and not notes and lemma and lemma != base and re.search(r"[一-龯]", base)
                and re.search(r"[一-龯]", lemma) and reading
                and any(reading in json.loads(k or "[]") for (k,) in db.execute(
                    "SELECT e.kana FROM form f JOIN entry e ON e.id=f.id WHERE f.form=?", (lemma,)))):
            notes.append(f"an older spelling: today written {lemma} ({old_what(base, lemma)})")
        for form in dict.fromkeys(f for f in (base, t.surface) if f and not rows):
            rows = db.execute(q, (form,)).fetchall()
        # the entry read as the word is read here (先 read さっき is a misreading of the tagger, not 'usually kana')
        rows = [r for r in rows if not reading or reading in json.loads(r[1] or "[]")]
    if rows:
        kana, senses = json.loads(rows[0][1] or "[]"), json.loads(rows[0][2] or "[]")
        misc = set(senses[0].get("misc", [])) if senses else set()  # the main sense only: 見る's "try" sense is kana
        old = sorted(m.split(" ")[0] for m in misc if any(o in m for o in _OLD_MISC))
        if old:
            notes.append(f"{'/'.join(dict.fromkeys(old))} in the dictionary")
        if ("word usually written using kana alone" in misc and re.search(r"[一-龯]", bare) and kana
                and t.feature.pos1 in ("副詞", "接続詞", "連体詞", "感動詞")):  # 到底; not 百合 or 掛ける
            notes.append(f"today usually written in kana: {kana[0]}")
    return "; ".join(notes)


def old_what(written: str, now: str) -> str:
    """Exactly what differs between the text's spelling and today's: 云う -> 言う "kanji 云 → 言"; 滑か -> 滑らか "today adds ら"; 鋭どい -> 鋭い "today drops ど"."""
    out = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, written, now).get_opcodes():
        a, b = written[a0:a1], now[b0:b1]
        if op == "replace":
            out.append(f"{'kanji' if re.search(r'[一-龯]', a + b) else 'kana'} {a} → {b}")
        elif op == "insert":
            out.append(f"today adds {b}")
        elif op == "delete":
            out.append(f"today drops {a}")
    return "; ".join(out)


def old_more(d: dict) -> dict:
    """The facts behind a word's old-word note, for "More about this". From the tools only, no model: the spellings JMdict lists for the word with its tags on each, the
    readings, the main sense's tags, and the same sentence in the text's modern version when there is one (that version
    is my rewrite, not the book's, and says so)."""
    ja = str(d.get("ja", "")).strip("〜~～ ")
    out = {"ja": ja, "age": word_age(ja), "spellings": [], "readings": [], "tags": [], "modern": None, "what": ""}
    if not ja or not TAGGER:
        return out
    toks = [t for t in TAGGER(ja) if t.feature.pos1 in _CONTENT_POS] or list(TAGGER(ja))
    t = toks[0] if toks else None
    base = (getattr(t.feature, "orthBase", "") or t.surface) if t else ja
    kinf = _kinf()
    db = _dict()
    if db:
        for form in dict.fromkeys((ja, base)):
            rows = db.execute("SELECT e.kanji, e.kana, e.senses FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? "
                              "ORDER BY e.common DESC", (form,)).fetchall()
            if rows:
                kanji, kana, senses = (json.loads(rows[0][i] or "[]") for i in range(3))
                names = {"rK": "rarely used", "oK": "outdated kanji", "sK": "search-only (not used today)",
                         "io": "irregular okurigana", "iK": "irregular kanji"}
                out["spellings"] = [{"s": k, "tags": [names.get(x, x) for x in next((e["tags"] for e in kinf.get(k, [])
                                     if not e["kana"] or set(e["kana"]) & set(kana)), [])]} for k in kanji]
                out["readings"] = kana
                out["tags"] = senses[0].get("misc", []) if senses else []
                break
    now = next((s["s"] for s in out["spellings"] if not s["tags"]), "")
    if out["age"] and now and now != base:
        out["what"] = old_what(base, now)
    elif out["age"] and "today written" in out["age"]:
        now = out["age"].split("today written ")[-1].split(";")[0].strip()
        out["what"] = old_what(base, now)
    # the same sentence in the modern version of this text (same title before the bracket, same sentence count)
    tid, si = str(d.get("text_id", "")), d.get("sentence")
    doc = load_json(text_path(tid), None) if tid else None
    if doc and isinstance(si, int):
        work = re.sub(r"[（(].*$", "", doc.get("title", "")).strip()
        for fn in os.listdir(os.path.dirname(text_path(tid))):
            if not fn.endswith(".json") or fn.startswith(tid):
                continue
            o = load_json(os.path.join(os.path.dirname(text_path(tid)), fn), None) or {}
            if (re.sub(r"[（(].*$", "", o.get("title", "")).strip() == work and len(o.get("sentences", [])) == len(doc["sentences"])
                    and "今" in o.get("title", "")):
                out["modern"] = {"title": o["title"], "ja": o["sentences"][si]["ja"],
                                 "note": "the modern version is my rewrite of the book, sentence for sentence, not a published text"}
                break
    return out


EARMARKS = os.path.join(DATA, "earmarks.json")


def earmark(d: dict) -> dict:
    """Things saved to look into later. op: add (ja, why, text_id, sentence, note) / list / done (at)."""
    with lock:
        items = load_json(EARMARKS, []) or []
        op, saved = d.get("op", "list"), ""
        if op == "add" and str(d.get("ja", "")).strip():
            ja = str(d["ja"]).strip()[:40]
            if not any(x["ja"] == ja and x.get("why") == d.get("why") and not x.get("done") for x in items):
                items.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "ja": ja,
                              "why": str(d.get("why", ""))[:40], "text_id": str(d.get("text_id", ""))[:40],
                              "sentence": d.get("sentence") if isinstance(d.get("sentence"), int) else None,
                              "note": str(d.get("note", ""))[:300], "done": False})
                saved = ja
        elif op == "done":
            for x in items:
                if x["at"] == d.get("at"):
                    x["done"] = True
        if op in ("add", "done"):
            save_json(EARMARKS, items)
    if saved and not sim_run():
        touch(d, [saved], "saved", note=str(d.get("why", "")), create=True)
    return {"items": [x for x in items if not x.get("done")]}


_TTS_PS = os.path.join(HERE, "tools", "tts_render.ps1")
TTS_DIR = os.path.join(DATA, "tts")


def voice_wav(d: dict) -> tuple:
    """(wav bytes, voice that rendered it) for text in a Windows OneCore voice (tools/tts_render.ps1), cached in
    data/tts/. The page checks the pitch of exactly this audio and plays exactly this audio as the model."""
    text = str(d.get("text", "")).strip()[:60]
    voice = re.sub(r"[^A-Za-z]", "", str(d.get("voice", "Ayumi")))[:20] or "Ayumi"
    rate = max(0.5, min(1.5, float(d.get("rate", 0.8) or 0.8)))
    if not text:
        return b"", "no text"
    os.makedirs(TTS_DIR, exist_ok=True)
    key = hashlib.sha1(f"{voice}|{rate:.2f}|{text}".encode()).hexdigest()[:16]
    wav, meta = os.path.join(TTS_DIR, key + ".wav"), os.path.join(TTS_DIR, key + ".txt")
    if not (os.path.isfile(wav) and os.path.isfile(meta)):
        tf = os.path.join(TTS_DIR, key + ".in")
        with open(tf, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", _TTS_PS, "-TextFile", tf,
                                "-Voice", voice, "-Rate", f"{rate:.2f}", "-Out", wav], capture_output=True, timeout=30,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            name = r.stdout.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        except Exception as e:
            return b"", f"render failed: {e}"
        finally:
            try:
                os.remove(tf)
            except OSError:
                pass
        if not os.path.isfile(wav):
            return b"", "render failed"
        with open(meta, "w", encoding="utf-8") as f:
            f.write(name[0])
    with open(wav, "rb") as f, open(meta, encoding="utf-8") as g:
        return f.read(), g.read().strip()


# ---------------------------------------------------------------- the model voice: VOICEVOX, pitch set by the dictionary
# The Windows voices barely carry pitch accent (2026-12-07 minimal pairs: Ayumi says 柿が and 牡蠣が alike), and so
# does VOICEVOX's own pitch guess (雨が marked 頭高 came out [4.47 4.50 4.38] log-Hz: half a semitone). So the model is
# built from the SAME phrases the judge uses (accent(text)): VOICEVOX's kana input carries our phrase boundaries, and each
# mora's pitch is SET high or low from the pattern being checked. What he hears is the checked pattern by construction.
# Engine: VOICEVOX engine 0.26.2, Windows CPU build, from github.com/VOICEVOX/voicevox_engine,
# unpacked in <home>\voicevox\engine (JT_VV_EXE to put it elsewhere). CPU only: the GPU is left to the listener and the local model.
VV = "http://127.0.0.1:50021"
VV_EXE = os.environ.get("JT_VV_EXE") or os.path.join(os.path.expanduser("~"), "voicevox", "engine", "windows-cpu", "run.exe")
# 玄野武宏 ノーマル, about 127 Hz: a low, plain male voice, and the pitch tracker reads it
# cleanly (青山龍星, ~90 Hz, gave octave jumps). Credit line if anything made with it is ever published: "VOICEVOX:玄野武宏".
VV_SPEAKER = 11
VV_NAME = "VOICEVOX 玄野武宏"
VV_STEP = 4.0            # semitones between a low and a high mora: Tokyo speech moves 3-6; clear, not sung
_vv_tried = 0.0
_VOWEL = {**{c: "ア" for c in "アカサタナハマヤラワガザダバパァャ"}, **{c: "イ" for c in "イキシチニヒミリギジヂビピィ"},
          **{c: "ウ" for c in "ウクスツヌフムユルグズヅブプゥュヴ"}, **{c: "エ" for c in "エケセテネヘメレゲゼデベペェ"},
          **{c: "オ" for c in "オコソトノホモヨロヲゴゾドボポォョ"}}


def _kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def vv_kana(ph: list, alt: int = -1) -> str:
    """AquesTalk-style kana for VOICEVOX from accent() phrases: one '/'-joined phrase each, ' after the mora the pitch
    falls after (none: after the last, which VOICEVOX reads as no fall inside the phrase). ー becomes the vowel it
    lengthens (the engine refuses ー). alt >= 0: phrase patterns use that accepted alternative where one exists."""
    out = []
    for p in ph:
        ms, prev = [], ""
        for m in p["morae"]:
            k = _kata(m)
            if k == "ー":
                k = _VOWEL.get(prev[-1:], "ウ") if prev else "ウ"
            ms.append(k)
            prev = k
        drop = p.get("drop", 0)
        if alt >= 0 and p.get("alts") and alt < len(p["alts"]):
            drop = p["alts"][alt]["drop"]
        cut = drop if 0 < drop <= len(ms) else len(ms)
        out.append("".join(ms[:cut]) + "'" + "".join(ms[cut:]))
    return "/".join(out)


def _vv(path: str, q: dict, body=None, timeout=30):
    url = VV + path + "?" + urllib.parse.urlencode(q)
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(url, data=data, method="POST" if body is not None or path != "/version" else "GET",
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def vv_up(wait: float = 20.0) -> bool:
    """Is the engine answering? If not, start it (at most once per 30 s) and wait for it (wait=0: don't; the health
    check starts it this way, so it is up before the first Say it)."""
    global _vv_tried
    try:
        urllib.request.urlopen(VV + "/version", timeout=1).read()
        return True
    except Exception:  # noqa: BLE001
        pass
    if not os.path.isfile(VV_EXE) or time.time() - _vv_tried < 30:
        return False
    _vv_tried = time.time()
    try:
        subprocess.Popen([VV_EXE, "--host", "127.0.0.1", "--port", "50021"], cwd=os.path.dirname(VV_EXE),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=0x08000000 | 0x00000200)  # no window, own group
        log.info("voicevox: started")
    except Exception:  # noqa: BLE001
        log.exception("voicevox: could not start")
        return False
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(0.5)
        try:
            urllib.request.urlopen(VV + "/version", timeout=1).read()
            return True
        except Exception:  # noqa: BLE001
            pass
    return False


def vv_query(text: str, ph: list = None, speaker: int = VV_SPEAKER, rate: float = 0.9, step: float = VV_STEP,
             alt: int = -1, sr: int = 24000) -> tuple:
    """-> (AudioQuery with every known phrase's mora pitches set from its pattern, the kana it was built from).
    Phrases the dictionary has no pattern for keep the engine's own pitch."""
    ph = accent(text) if ph is None else ph
    if not ph:
        raise ValueError("no phrases")
    kana = vv_kana(ph, alt)
    aps = json.loads(_vv("/accent_phrases", {"text": kana, "speaker": speaker, "is_kana": "true"}, {}))
    if len(aps) != len(ph) or any(len(a["moras"]) != len(p["morae"]) for a, p in zip(aps, ph)):
        raise ValueError(f"engine split {kana} differently")
    ps = sorted(m["pitch"] for a in aps for m in a["moras"] if m["pitch"] > 0)
    base = ps[len(ps) // 2] if ps else 5.0
    s = math.log(2) * step / 12
    for n, (a, p) in enumerate(zip(aps, ph)):
        if not p.get("known") or not p.get("high"):
            continue
        high = p["high"]
        if alt >= 0 and p.get("alts") and alt < len(p["alts"]):
            high = p["alts"][alt]["high"]
        for m, h in zip(a["moras"], high):
            if m["pitch"] > 0:  # 0 = a devoiced mora (く, し between voiceless sounds): left silent of pitch
                m["pitch"] = base - 0.012 * n + (s / 2 if h else -s / 2)
    q = json.loads(_vv("/audio_query", {"text": text, "speaker": speaker}, {}))
    q.update({"accent_phrases": aps, "speedScale": rate, "outputSamplingRate": sr, "outputStereo": False})
    return q, kana


def vv_set(d: dict) -> dict:
    """Every pitch pattern phrase `at` of text could have, each rendered (16 kHz, base64), the others kept at their
    dictionary pattern. The page plays the accepted one as the model and judges his try by which render his pitch is
    NEAREST to. Why (tested 2026-12-07 on 170 renders of known pattern, 5 voices, steps 2.5-6 st, drift and jitter
    added): the step-by-step judge passed a wrong pattern 106 times in 460, since it never judged level steps (鼻が and
    花が pass each other) and spread the morae evenly; nearest-pattern mixed up 2-3 of 34 on the voice nearest his.
    -> {ok, voice, at, pats: [{high, drop, accepted, wav}]} or {ok: False, why}."""
    text = str(d.get("text", "")).strip()[:60]
    at = int(d.get("at", 0) or 0)
    speaker = int(d.get("speaker", VV_SPEAKER) or VV_SPEAKER)
    rate = max(0.5, min(1.5, float(d.get("rate", 0.9) or 0.9)))
    ph = accent(text) if text else []
    if not ph or not 0 <= at < len(ph) or not ph[at].get("known") or len(ph[at]["morae"]) < 2:
        return {"ok": False, "why": "no dictionary pattern to render"}
    if not vv_up():
        return {"ok": False, "why": "VOICEVOX not running"}
    p, n = ph[at], len(ph[at]["morae"])
    accepted = [p["high"]] + [a["high"] for a in p.get("alts") or []]
    os.makedirs(TTS_DIR, exist_ok=True)
    pats, seen = [], set()
    for drop in range(0, n + 1):
        high = _acc_high(drop, n)
        if tuple(high) in seen:  # 尾高 = 平板 inside the phrase
            continue
        seen.add(tuple(high))
        key = hashlib.sha1(f"vvset2|{speaker}|{rate:.2f}|{VV_STEP}|{at}|{drop}|{text}".encode()).hexdigest()[:16]
        wav = os.path.join(TTS_DIR, key + ".wav")
        if not os.path.isfile(wav):
            ph2 = [dict(x) for x in ph]
            ph2[at] = {**p, "high": high, "drop": drop, "alts": []}
            try:
                q, _ = vv_query(text, ph=ph2, speaker=speaker, rate=rate, sr=16000)
                data = _vv("/synthesis", {"speaker": speaker}, q, timeout=60)
            except Exception as e:  # noqa: BLE001
                log.info("voicevox: %s: %s", text, e)
                return {"ok": False, "why": f"render failed: {e}"}
            with open(wav, "wb") as f:
                f.write(data)
        with open(wav, "rb") as f:
            pats.append({"high": high, "drop": drop, "accepted": high in accepted,
                         "wav": base64.b64encode(f.read()).decode()})
    return {"ok": True, "voice": VV_NAME, "at": at, "pats": pats}


def probe_wav(text: str, rate: float = 1.0) -> bytes:
    """The probe runner's voice (probe.py): VOICEVOX, the dictionary's pitch where it has one, cached. b"" when the
    engine is down (the page then falls back to the browser's voice and says so in the evidence)."""
    text = str(text or "").strip()[:120]
    rate = max(0.5, min(1.5, float(rate or 1.0)))
    if not text or not vv_up():
        return b""
    os.makedirs(TTS_DIR, exist_ok=True)
    key = hashlib.sha1(f"probe2|{VV_SPEAKER}|{rate:.2f}|{VV_STEP}|{text}".encode()).hexdigest()[:16]
    wav = os.path.join(TTS_DIR, key + ".wav")
    if not os.path.isfile(wav):
        eq = json.loads(_vv("/audio_query", {"text": text, "speaker": VV_SPEAKER}, {}))
        eq.update({"speedScale": rate, "outputSamplingRate": 24000, "outputStereo": False})
        norm = lambda k: re.sub(r"[ー'/_、。\s]", "", k or "")
        try:
            q, kana = vv_query(text, rate=rate)
            # our reading lost or changed something (it drops digits: 9時15分 came out じ ふんです; it reads 私
            # わたくし): the engine's own reading, with its own pitch, is the safer sound (map 2, 2026-12-12)
            if norm(kana) != norm(eq.get("kana")):
                log.info("probe voice: our reading %s != engine %s for %s: engine used", kana, eq.get("kana"), text)
                q = eq
        except Exception:  # noqa: BLE001  no pattern for some phrase: the engine's own pitch
            q = eq
        try:
            data = _vv("/synthesis", {"speaker": VV_SPEAKER}, q, timeout=60)
        except Exception as e:  # noqa: BLE001
            log.info("probe voice: %s: %s", text, e)
            return b""
        with open(wav, "wb") as f:
            f.write(data)
    with open(wav, "rb") as f:
        return f.read()


_KINF = None


def _kinf() -> dict:
    """data/dict/kinf.json (tools/build_kinf.py): JMdict's tags on written forms. {} when it isn't built."""
    global _KINF
    if _KINF is None:
        try:
            _KINF = load_json(os.path.join(DATA, "dict", "kinf.json"), {}) or {}
        except Exception:
            _KINF = {}
    return _KINF


def age_note(w: str) -> str:
    """word_age for a circle's target: the tutor knows the word is written the old way, and may say so."""
    a = word_age(w)
    return (f" NOTE: {w} is {a}. The meaning is the same; don't present this spelling as "
            f"today's. When it helps, a clue may use today's spelling.") if a else ""


_HAS_KANJI = re.compile("[一-鿿]")


def _glosses(ents: list) -> str:
    out = []
    for _head, senses in ents[:1]:
        for g, _note in senses[:2]:
            out.append(g if isinstance(g, str) else "; ".join(list(g)[:3]))
    return " / ".join(x for x in out if x)


def word_parts(w: str) -> str:
    """What the dictionary has on the PARTS of a compound word, and a rule against saying anything else about them.
    2026-12-08 12:40, 瓜実顔: the tutor said three times that 実 (ざね) is the melon's "flesh" or "meat". JMdict: 瓜実 =
    "melon seed"; the face is oval like the seed. The learner's first reading (the shape, the outside) was right and he
    was argued out of it over nine turns. The model does not know word origins; it is given the parts the dictionary
    does have and told to say nothing beyond them."""
    bare = (w or "").strip("〜~～ ")
    if len(bare) < 2 or not _HAS_KANJI.search(bare):
        return ""
    facts, seen = [], set()
    for n in range(len(bare) - 1, 1, -1):  # longer parts first; single characters have too many senses to be a fact
        for a in range(0, len(bare) - n + 1):
            sub = bare[a:a + n]
            if sub in seen or not _HAS_KANJI.search(sub):
                continue
            seen.add(sub)
            try:
                g = _glosses(dict_entries([sub], n_entries=1, n_senses=2, strict=True) or dict_entries([sub], "名詞", n_entries=1, n_senses=2, strict=True))
            except Exception:
                g = ""
            if g:
                facts.append(f"{sub} = {g}")
    return (" PARTS OF THIS WORD, from the dictionary: " + ("; ".join(facts[:4]) if facts else "none of its parts has an entry") +
            ". That is ALL you know about its parts and its origin. Never say or guess what a single character or a part of "
            "this word means, how it is read, or where the word comes from, unless it is written here or in the dictionary "
            "line above. If the learner asks about a part that is not here, say plainly that you are not sure about that "
            "part, and go back to what the whole word means. If the learner's own idea about the word fits the dictionary, "
            "say so: do not argue them out of it.")


def question_words(q: str) -> str:
    """The content words of a Japanese question, in order, with reading, number of kanji and meaning, so the tutor can
    find the word a learner describes but cannot name. 2026-12-08 13:19, ④ Check: he asked about "…" (様子) three times and was told about どんな twice. A word of the QUESTION is not the answer."""
    if not TAGGER or not q:
        return ""
    rows = []
    for t in TAGGER(q):
        if t.feature.pos1 not in ("名詞", "動詞", "形容詞", "副詞", "形状詞", "連体詞", "代名詞"):
            continue
        nk = len(_HAS_KANJI.findall(t.surface))
        try:
            g = dict_line(t.surface, q)
        except Exception:
            g = ""
        rd = _token_reading(t)
        rows.append(f"{len(rows) + 1}) {t.surface}" + (f" ({rd})" if rd and rd != t.surface else "") +
                    (f", {nk} kanji" if nk else ", no kanji") + (f": {g[:90]}" if g else ""))
    if not rows:
        return ""
    return (" THE WORDS OF YOUR QUESTION, in order: " + " | ".join(rows) + ". If the learner asks about a word in the "
            "question and describes it instead of naming it (\"the middle word\", \"the one with two kanji\", \"the word "
            "after どんな\"), find it in this list by its place and its number of kanji, and tell them that word's reading "
            "and meaning straight away: a word of the question is not the answer. If two words could be meant, name both "
            "by their reading and ask which. Do not explain a word they did not ask about.")


def part_fact(focus: str, c: str, meaning: str):
    """(part, gloss) the dictionary has for a part of `focus` that holds the character `c`, or None. The gloss is one
    that does not spell out the whole word's meaning. 2026-12-08: asked what ざね is in 瓜実顔, the model made up
    "…" (12:40) and, after the first fix, still argued "the inside of the fruit". JMdict has 瓜実 = melon seed.
    A piece of a word has no story to work it out from, so the dictionary line is said as it is, once."""
    bare = (focus or "").strip("〜~～ ")
    for n in range(2, len(bare)):  # shorter parts first, never the whole word
        for a in range(0, len(bare) - n + 1):
            sub = bare[a:a + n]
            if c not in sub:
                continue
            try:
                ents = dict_entries([sub], n_entries=1, n_senses=2, strict=True) or dict_entries([sub], "名詞", n_entries=1, n_senses=2, strict=True)
            except Exception:
                ents = []
            for _head, senses in ents[:1]:
                for g, _note in senses[:2]:
                    for alt in ([g] if isinstance(g, str) else list(g)):
                        for one in [x.strip() for x in re.split(r"[;/]", re.sub(r"\([^)]*\)", " ", str(alt)))]:
                            if one and not gives_away(one, meaning or "") and not (meaning and _near(one, meaning)):
                                return sub, one[:50]
    return None


_QW_ASK = re.compile(r"\b(don'?t|do not|didn'?t) (know|understand|get)\b|\bwhat(?:'s| is| does| was)\b|\bmean(s|ing)?\b|\bnever (seen|heard)\b", re.I)
_QW_WORD = re.compile(r"\bword\b|\bkanji\b|\bthe (one|part) (with|after|before)\b", re.I)
_QW_Q = re.compile(r"\bquestion\b|\byou (said|asked|say|ask)\b|\bkanji\b|\b(middle|second|third|first|last) (word|one)\b", re.I)


def question_word_rows(q: str, q_en: str = "") -> list:
    rows = []
    qw = set(_words(q_en))
    for t in (TAGGER(q) if TAGGER and q else []):
        if t.feature.pos1 not in ("名詞", "動詞", "形容詞", "副詞", "形状詞", "連体詞", "代名詞"):
            continue
        try:
            g = dict_line(t.surface, q)
        except Exception:
            g = ""
        g = re.sub(r"^[^:]*:\s*", "", g)
        sn = [re.sub(r"\s*[\[(][^\])]*[\])]", "", re.sub(r"^\d\)\s*", "", x)).strip(" ;") for x in re.split(r"\s*\|\s*", g)[:2]] if g else []
        alts = [a.strip() for x in sn for a in x.split("; ") if a.strip()]
        used = [a for a in alts if len(a) > 3 and set(_words(a)) and set(_words(a)) <= qw]
        first = "; ".join(list(dict.fromkeys(used + [a for x in sn[:1] for a in x.split("; ")[:2]]))[:3])
        rd = _token_reading(t)
        rows.append({"ja": t.surface, "rd": rd if rd and rd != t.surface else "", "nk": len(_HAS_KANJI.findall(t.surface)),
                     "en": first})
    return rows


def question_word_answer(q: str, reply: str, q_en: str = "") -> str:
    """The line to say when he asks about a word of the Check QUESTION without naming it, or "". 2026-12-08 13:19:
    "the middle word in that question" was read as どんな twice; he meant 様子. Of 女 / どんな / 様子 the middle one IS
    どんな, so a place in the sentence does not settle it. The number of kanji, "first" and "last" do; when they leave
    more than one word, all the words of the question are told in one line. A word of the question is not the answer."""
    r = reply or ""
    spec = re.search(r"\b(two|2|three|3|one|1|single|no)\s+kanji|\b(first|last|middle|second|third) (word|one)\b|\bword (after|before)\b", r, re.I)
    whole = re.search(r"\bquestion (means|is asking|says|said)\b|\bunderstand (the|that|your) question\b", r, re.I)
    if r.startswith("(") or len(r.split()) > 45 or not (
            (_QW_WORD.search(r) and _QW_Q.search(r) and (_QW_ASK.search(r) or spec)) or (whole and _QW_ASK.search(r))):
        return ""
    rows = question_word_rows(q, q_en)
    if not 2 <= len(rows) <= 5:
        return ""
    pick = rows
    m = re.search(r"\b(two|2|three|3|one|1|single|no)\s+kanji", r, re.I)
    if m:
        nk = {"two": 2, "2": 2, "three": 3, "3": 3, "one": 1, "1": 1, "single": 1, "no": 0}[m.group(1).lower()]
        pick = [x for x in rows if x["nk"] == nk] or rows
    elif re.search(r"\blast (word|one)\b", r, re.I):
        pick = rows[-1:]
    elif re.search(r"\bfirst (word|one)\b", r, re.I):
        pick = rows[:1]
    told = lambda x: f"{x['ja']}{' (' + x['rd'] + ')' if x['rd'] else ''} is \"{x['en']}\"" if x["en"] else ""
    said = [told(x) for x in pick if told(x)]
    if not said:
        return ""
    return ("In my question: " if len(said) > 1 else "") + ", ".join(said) + "."


def word_extras(w: str, sent: str) -> str:
    """More for a circle's target when the word is an add-on. とうてい死にそうには見えない means nearly the same
    without it, so 'what does it mean?' can't be worked out from the story; what it ADDS can. Kana-only words also get
    their kanji spelling from JMdict (到底), which a learner who reads some kanji can use as a clue."""
    out = ""
    if TAGGER and w and sent and w in sent:
        at = sent.index(w)
        off, pos = 0, []
        for t in TAGGER(sent):
            a = off + len(t.white_space or ""); off = a + len(t.surface)
            if a < at + len(w) and off > at:
                pos.append(t.feature.pos1)
        if pos and all(p == "副詞" for p in pos):
            out += f" {w} is an adverb: the sentence still makes sense without it, so the point is what {w} ADDS; any words for that count."
            if re.search(r"(ない|ぬ|ません|ず)", sent[at + len(w):]):  # a 'not' later on: an adverb before it usually strengthens it
                out += (f" Here a 'not' follows, and {w} works on it. If the reply says, in any words, that {w} makes the "
                        f"'not' stronger or more certain ('stronger', 'really not', 'not at all', 'no way', 'it emphasises "
                        f"the not'), assess got_it, not closer. A guess at its strength or attitude ('surprisingly') is closer.")
            db = _dict() if re.fullmatch(r"[ぁ-んー]+", w) else None  # only an adverb entry: とも must not get 友
            for kanji, senses in (db.execute("SELECT e.kanji, e.senses FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? "
                                             "AND f.kind='kana' ORDER BY e.common DESC", (w,)) if db else []):
                k = [x for x in json.loads(kanji or "[]") if x][:1]
                if k and any("adverb" in p for x in json.loads(senses) for p in x.get("pos", [])):
                    # The 12b got the characters' meanings wrong live-tested (到 called 'bottom'): it may show them, he says what they mean
                    out += (f" KANJI SPELLING (the text writes it in kana): {k[0]}. You may show it as a clue and ask whether "
                            f"he knows either character. Do NOT say what the characters mean: you get them wrong.")
                    break
    return out


def circle_scope(d: dict) -> dict:
    """What a circle is about. kinds: gist / check / word (a key item of the part) / piece (a bit of the part the learner
    asked about) / item (review: a word on its own, with the sentence it came from)."""
    kind = d.get("kind", "gist")
    doc = load_json(text_path(d.get("text_id", "")), None) if d.get("text_id") else None
    sc = {"kind": kind, "doc": doc, "plan": None, "focus": "", "meaning": "", "focus_reading": ""}
    if kind == "item":
        it = d.get("item") or {}
        ja = str(it.get("ja", "")).strip()
        bare = ja.strip("〜~～ ")
        sents = (doc or {}).get("sentences") or []
        i = next((n for n, x in enumerate(sents) if bare and bare in x["ja"]), -1)
        ds = d.get("sentence")  # a part's own word (depth 3-4): the sentence it was asked in, not the text's first one
        if isinstance(ds, int) and 0 <= ds < len(sents) and bare in sents[ds]["ja"]:
            i = ds
        sc.update(start=max(0, i - 1) if i >= 0 else 0, end=min(len(sents), i + 2) if i >= 0 else 0, home=i,
                  focus=bare, meaning=str(it.get("en", "")), focus_reading=str(it.get("reading", "")),
                  target=f"the meaning of {ja} ({it.get('reading', '')}): {it.get('en', '')}" +
                         (f". Dictionary (JMdict): {dl}" if (dl := dict_line(ja, sents[i]["ja"] if i >= 0 else "")) else "") +
                         word_extras(bare, sents[i]["ja"] if i >= 0 else "") + age_note(bare) + word_parts(bare),
                  first=("The tutor said the word aloud, with NO writing shown, and asked what it means. Until the "
                         "conversation says it was shown written, the learner has not seen its characters: give clues by "
                         "sound, by the story, or by playing its sentence, never 'look at the character'." if d.get("by_ear")
                         else f"The tutor showed {ja} and asked what it means."))
        return sc
    if kind == "sentence":  # Sentences tab: what one sentence means, with its neighbours for context
        if not doc:
            raise KeyError(d.get("text_id"))
        i = max(0, min(int(d.get("sentence", 0)), len(doc["sentences"]) - 1))
        # and how the meaning is built, close to all of it
        ps = sentence_pieces(doc["sentences"][i]["ja"])
        need = [x for x in ps if "no change in meaning" not in x["what"]]
        shown = {int(n) for n in (d.get("covered") or []) if str(n).isdigit()}
        open_ = [x for x in need if x["n"] not in shown]
        # his goal for sentences: "meaning" = crossed on the meaning; the pieces
        # are still counted, so the open ones can be named
        mastery = d.get("goal", "all") != "meaning"
        allow = len(need) // 8 if mastery else len(need)
        # The tutor model judges the MEANING only, as before (2026-12-08 replay: with the piece list in its target it
        # called a full right translation "closer" 8 of 8 times, even at goal "meaning", and never filled in which
        # pieces were shown). Which pieces his words show is a second, narrow call (pieces_judge, in circle()). Once the
        # meaning is crossed (d["meaning_ok"], kept by the page) the target becomes the pieces still open.
        en = doc["sentences"][i].get("en", "")
        if d.get("meaning_ok") and mastery and open_:
            lines = "\n".join(f"  {x['piece']} in {x['phrase']}: {x['what'] or '(work it out from the translation)'}" for x in open_)
            target = (f"sentence {i} ({en}): the learner already has its MEANING. Now how it is built: what these pieces, "
                      f"still open, do here, in the learner's own words:\n{lines}\nJudge the reply against the piece(s) the "
                      f"tutor last asked about: got_it when those are shown; ask about the next open one by a smaller "
                      f"question, never by explaining it.")
        else:
            target = f"what sentence {i} means: {en}"
        sc.update(start=max(0, i - 1), end=min(len(doc["sentences"]), i + 2), home=i, pieces=need, allow=allow,
                  mastery=mastery, target=target, first=f"The tutor played sentence {i} and asked what it means.")
        return sc
    if kind == "question":  # Questions tab: a question on the whole text, around the sentences that answer it
        if not doc:
            raise KeyError(d.get("text_id"))
        q = (doc.get("questions") or [])[int(d.get("question", 0))]
        i = answer_sentence(doc, q)
        sc.update(start=max(0, i - 2), end=min(len(doc["sentences"]), i + 3), home=i,
                  target=f"{q.get('answer_ja', '')} ({q.get('answer_en', '')})",
                  first=f"The tutor asked about the whole text: {q.get('q_ja', '')} ({q.get('q_en', '')})")
        return sc
    if kind in ("form", "use"):  # Every word's grammar step (see GRAMMAR_FORMS): the target comes from the hand table
        if not doc:
            raise KeyError(d.get("text_id"))
        n = len(doc["sentences"])
        i = max(0, min(int(d.get("sentence", 0) or 0), n - 1))
        form = str(d.get("form", ""))
        g = next((x for x in sentence_grammar(doc["sentences"][i]["ja"]) if x["form"] == form), None)
        if not g:
            raise KeyError(f"{form} not in sentence {i}")
        if kind == "form":
            sc.update(start=max(0, i - 1), end=min(n, i + 2), home=i, focus=g["piece"], meaning=g["what"].split(":")[0],
                      target=f"what {g['piece']} ({form}) does in sentence {i}, in {g['phrase']}: {g['what']}. Any words of the "
                             f"learner's own for that count; the quoted examples are only examples. It is about what this piece "
                             f"ADDS, not the meaning of the words around it (a right meaning of the whole phrase that shows "
                             f"what {g['piece']} adds counts).",
                      first=f"The tutor pointed at {g['piece']} in {g['phrase']}, in sentence {i}, and asked what it is doing there.")
        else:
            sc.update(start=i, end=i + 1, home=i,
                      target=f"a short Japanese sentence of the learner's OWN (not copied from the text) that uses {form} the way "
                             f"it is used here ({g['what']}). Any correct use counts, however simple, and small slips elsewhere "
                             f"don't matter: judge the use of {form} only. Help by asking (which verb could you use? how would "
                             f"you say 'is eating'?), never by saying a whole sentence for them.",
                      first=f"The learner has just worked out what {g['piece']} does in {g['phrase']}. The tutor asked them to "
                            f"say a short sentence of their own, in Japanese, that uses it.")
        sc["form"] = g
        return sc
    plan = ((doc or {}).get("plans") or {}).get(d.get("part", ""))
    if not plan:
        raise KeyError(f"{d.get('text_id')} {d.get('part')}")
    sc.update(plan=plan, start=plan["start"], end=plan["end"], home=plan.get("focus", plan["start"]))
    if kind == "word":
        k = plan["key"][int(d.get("key", 0))]
        sc.update(focus=k["ja"].strip("〜~～ "), meaning=k["en"], focus_reading=k.get("reading", ""),
                  target=f"the meaning of {k['ja']} ({k.get('reading', '')}) in this part: {k['en']}" +
                         (f". Dictionary (JMdict), the sense that fits this sentence counts: {dl}"
                          if (dl := dict_line(k["ja"], next((x["ja"] for x in doc["sentences"][plan["start"]:plan["end"]]
                                                             if k["ja"].strip("〜~～ ") in x["ja"]), ""))) else "") +
                         word_extras(k["ja"].strip("〜~～ "), next((x["ja"] for x in doc["sentences"][plan["start"]:plan["end"]]
                                                                    if k["ja"].strip("〜~～ ") in x["ja"]), "")) +
                         age_note(k["ja"]) + word_parts(k["ja"]),
                  first=(f"The tutor said its sentence WITHOUT {k['ja']}, then with it, and asked what {k['ja']} adds."
                         if d.get("opened") == "pair" else f"The tutor played its sentence and asked what {k['ja']} means."))
    elif kind == "piece":
        piece = str(d.get("piece", "")).strip()
        asked = str(d.get("asked", "")).strip()
        note = piece_note(doc["sentences"][plan["start"]:plan["end"]], piece)
        sc.update(focus=piece, meaning=note.split(" (")[0] if note else "",
                  target=(f"what {piece} does here: {note}. (At the end of a statement; the translations may leave it out.) "
                          f"Any words for it count: 'of course', 'sure', 'definitely' are one meaning." if note else
                          f"what {piece} means or does in this part (work it out from the sentences and their translations; "
                          f"the learner must say it in their own words)") +
                         (f" Dictionary (JMdict): {dl}" if (dl := dict_line(piece, next((x["ja"] for x in doc["sentences"][plan["start"]:plan["end"]]
                                                                                      if piece in x["ja"]), ""))) else "") +
                         # his own question, when there was one (21:23: "…"): what he asked is what must be crossed
                         (f" The learner's own question was: \"{asked[:300]}\". Crossing it means the learner can say the "
                          f"answer to THAT question in their own words (a comparison he asked for is part of the target)."
                          if asked else ""),
                  first=(f"The learner asked: \"{asked[:300]}\". The tutor pointed at {piece} in its sentence and asked what it "
                         f"does here." if asked else f"The learner asked about {piece}. The tutor pointed at it and asked what it does here."))
    elif kind == "check":
        sc.update(target=f"{plan['check_a_ja']} ({plan['check_a_en']})",
                  first=f"The tutor asked: {plan['check_q_ja']} ({plan['check_q_en']})" + question_words(plan['check_q_ja']))
    else:
        sc.update(target=heard_target(doc, sc["start"], sc["end"], plan.get("gist_en", "")) if doc and sc.get("end", 0) > sc.get("start", 0) else plan["gist_en"],
                  first="The tutor played these sentences and asked what the learner caught.")
    return sc


PIECES_SCHEMA = {"type": "object", "properties": {"covered": {"type": "array", "items": {"type": "integer"}}}, "required": ["covered"]}
PIECES_SYSTEM = ("You check a Japanese learner's answers. Given one sentence, the pieces that build its meaning, and the "
                 "conversation so far, you list which pieces the LEARNER's own words show they understand. Be strict: a "
                 "piece only the tutor said does not count, and when unsure, leave it out.")


def pieces_judge(s: dict, pieces: list, convo: str) -> set:
    """Which pieces of a sentence (sentence_pieces) his replies so far show. A narrow call of its own: in the tutor's
    target the list made it misjudge the meaning and it never filled the field in (2026-12-08 replay)."""
    lines = "\n".join(f"{x['n']}. {x['piece']} in {x['phrase']}: {x['what'] or '(see the translation)'}" for x in pieces)
    user = (f"SENTENCE: {s['ja']}\nTRANSLATION (for you): {s.get('en', '')}\n\nPIECES:\n{lines}\n\nCONVERSATION:\n{convo}\n\n"
            "Which pieces do the LEARNER's words show? A piece counts when what the learner said carries what it does here. "
            "Examples from other sentences: 'he was eating' carries ている in 食べている; 'the man who ran' carries the "
            "clause describing 男 in 走った男; 'she said it quietly' carries the に of 静かに; 'he put the book on the desk' "
            "carries を and に in 本を机に置いた; 'and then went home' carries the て of 食べて帰った. A past-tense English "
            "verb carries た. Return the numbers in \"covered\".")
    try:
        j = llm(PIECES_SYSTEM, user, PIECES_SCHEMA, temperature=0.1)
    except Exception as e:  # noqa: BLE001
        log.info("pieces_judge failed: %s", e)
        return set()
    got = {n for n in j.get("covered", []) if isinstance(n, int)}
    log.info("pieces %s", json.dumps({"ja": s["ja"][:30], "covered": sorted(got)}, ensure_ascii=False))
    return got


# #108: the Japanese name of each word's category as the tagger (UniDic) gives it, its reading and an English name.
# UniDic's categories, not school grammar's where they differ (形状詞 is school grammar's 形容動詞).
POS_NAMES = {"名詞": ("めいし", "noun"), "代名詞": ("だいめいし", "pronoun"), "動詞": ("どうし", "verb"),
             "形容詞": ("けいようし", "i-adjective"), "形状詞": ("けいじょうし", "na-adjective (school grammar: 形容動詞)"),
             "副詞": ("ふくし", "adverb"), "連体詞": ("れんたいし", "pre-noun word"), "接続詞": ("せつぞくし", "conjunction"),
             "感動詞": ("かんどうし", "interjection"), "助詞": ("じょし", "particle"),
             "助動詞": ("じょどうし", "auxiliary: an ending that adds tense, negation, politeness"),
             "接頭辞": ("せっとうじ", "prefix"), "接尾辞": ("せつびじ", "suffix")}
POS2_NAMES = {"格助詞": ("かくじょし", "case particle: the word's role (subject, object, place)"),
              "係助詞": ("かかりじょし", "binding particle: topic or emphasis (は, も)"),
              "副助詞": ("ふくじょし", "adverbial particle: limits or adds (だけ, まで, ばかり)"),
              "接続助詞": ("せつぞくじょし", "conjunctive particle: joins clauses (て, が, から, ば)"),
              "終助詞": ("しゅうじょし", "sentence-ending particle: the speaker's attitude (ね, よ, か)"),
              "準体助詞": ("じゅんたいじょし", "nominalizing particle: makes a noun of what comes before (の)")}


def pos_name(pos: str, pos2: str = "") -> dict:
    """{ja, r, en} for a token's category, the particle kind when it is one (格助詞 rather than just 助詞)."""
    if pos2 in POS2_NAMES:
        r, en = POS2_NAMES[pos2]
        return {"ja": pos2, "r": r, "en": en}
    if pos in POS_NAMES:
        r, en = POS_NAMES[pos]
        return {"ja": pos, "r": r, "en": en}
    return {"ja": pos, "r": "", "en": ""} if pos else {}


def breakdown(d: dict) -> dict:
    """#105. One sentence taken apart: every word in order (kana words and particles too) with its
    reading, dictionary form and dictionary meaning here; then each grammar piece with what it does here."""
    ja = str(d.get("ja", "")).strip()[:200]
    if not ja:
        return {"words": [], "grammar": []}
    words = []
    for tk in tokens(ja):
        s = tk["s"]
        if not s.strip() or PUNCT.fullmatch(s) or tk.get("pos") == "補助記号":
            continue
        lemma = (tk.get("lemma") or "").split("-")[0]
        if tk.get("whole") is not None:  # #108/#109: a word the splitter would cut, joined by the dictionary
            jp = tk["whole"]
            words.append({"s": s, "r": tk.get("r", ""), "lemma": "", "pos": tk.get("pos", ""), "whole": True,
                          "kind": pos_name(tk.get("pos", "")), "dict": f"one word in the dictionary ({jp})" if jp else "one word in the dictionary",
                          "en": dict_line(s, ja)[:160]})
            continue
        words.append({"s": s, "r": tk.get("r", ""), "lemma": lemma if lemma and lemma != s else "", "pos": tk.get("pos", ""),
                      "kind": pos_name(tk.get("pos", ""), tk.get("pos2", "")), "en": dict_line(s, ja)[:160]})
    grammar = [{"piece": g["piece"], "phrase": g["phrase"], "what": g["what"]} for g in sentence_pieces(ja) if g.get("what")]
    return {"words": words, "grammar": grammar}


LEADIN_SCHEMA = {"type": "object", "properties": {"q_en": S, "listen_for": S}, "required": ["q_en", "listen_for"]}
BRIDGE_SCHEMA = {"type": "object", "properties": {"bridge": S}, "required": ["bridge"]}


def lead_in(d: dict) -> dict:
    """#104. Before a part is played:
    one English question that pulls him into the scene. With his answer (d["answer"]): one line that takes it up and
    says what to listen for, without giving the part away."""
    doc = load_json(text_path(d.get("text_id", "")), None) or {}
    plans = doc.get("plans") or {}
    plan = plans.get(d.get("part", ""))
    if not plan:
        return {"error": "no such part"}
    prev = [pl for pl in plans.values() if pl.get("end", 0) <= plan["start"]]
    before = max(prev, key=lambda pl: pl["end"])["gist_en"] if prev else ""
    story = (f"STORY: {doc.get('title', '')}\nSO FAR: {plan.get('context_en', '')}" + (f"\nTHE PART BEFORE: {before}" if before else "") +
             f"\nTHIS PART (secret, do not give it away): {plan.get('gist_en', '')}")
    try:
        if d.get("answer") is not None:
            ans = str(d.get("answer", "")).strip()[:400] or "(no answer)"
            j = llm("You are a warm, brief Japanese tutor talking with an English-speaking learner. Answer only with JSON.",
                    f"{story}\n\nBefore playing this part you asked: {str(d.get('q_en', ''))[:300]}\nThe learner answered: {ans}\n\n"
                    f"Write \"bridge\": at most two short sentences. Take their answer seriously (name something they said, "
                    f"no praise words like great or good), then tell them what to listen for in the part they are about to "
                    f"hear (a person, a feeling, a turn), without saying what happens.", BRIDGE_SCHEMA, temperature=0.5, tries=1)
            return {"bridge": str(j.get("bridge", "")).strip()[:300]}
        j = llm("You are a warm, brief Japanese tutor talking with an English-speaking learner. Answer only with JSON.",
                f"{story}\n\nThe learner is about to HEAR this part in Japanese, without the text. Before it plays, ask them "
                f"ONE short question in plain English (at most 25 words) that pulls them into the scene and that they can "
                f"answer from their own life, imagination or the story so far: what they expect next, what they would do in "
                f"a character's place, how a moment would feel. It must not give away what happens in this part. Also write "
                f"\"listen_for\": one short sentence on what to listen for, without giving it away.", LEADIN_SCHEMA, temperature=0.6, tries=1)
        return {"q_en": str(j.get("q_en", "")).strip()[:300], "listen_for": str(j.get("listen_for", "")).strip()[:300]}
    except Exception as e:  # noqa: BLE001
        log.info("lead_in failed: %s", e)
        return {"error": str(e)[:200]}


def circle(d: dict) -> dict:
    """One turn. d: text_id, kind (see circle_scope), part (plan key), key (word), piece, item {ja, reading, en},
    by_ear, turns: the conversation so far, each {move, say_en, say_ja, word_ja, sentence, reply}; the last one holds
    the learner's newest reply. lang / alts / chrome / heard: how that reply was heard."""
    sc = circle_scope(d)
    li = d.get("leadin") if isinstance(d.get("leadin"), dict) else None
    if li and li.get("q"):  # #104: what he said before the part played is the tutor's foothold
        sc["first"] = (f"Before the part was played, the tutor asked: \"{str(li['q'])[:300]}\" and the learner answered: "
                       f"\"{str(li.get('a', ''))[:300]}\". Build on that answer when you can. " + sc["first"])
    doc, plan, start, end, kind = sc["doc"], sc["plan"], sc["start"], sc["end"], sc["kind"]
    focus = sc["focus"]
    sents = doc["sentences"][start:end] if doc else []
    turns = d.get("turns") or []
    part = "\n".join(f"{i}. {doc['sentences'][i]['ja']}\n   ({doc['sentences'][i].get('en', '')})" for i in range(start, end)) \
        or "(no sentence: the word is on its own)"
    convo = []
    for n, t in enumerate(turns):
        if n:
            convo.append(f"TUTOR [{t.get('move', '')}{' on ' + t['word_ja'] if t.get('word_ja') else ''}]: "
                         f"{t.get('say_ja', '')} {t.get('say_en', '')}".strip())
        convo.append(f"LEARNER: {t.get('reply') or '(silence)'}")
    p = progress()
    lw = (turns[-1].get("word_ja") or "") if turns else ""  # the word the last move was about, and tries spent on it
    if focus and not lw:  # in a word's circle, an open or narrow turn is still about that word
        lw = focus
    lt = sum(1 for t in turns[1:] if lw and t.get("word_ja") == lw)
    # the circle's own word: every reply in it was a try at it. Not a piece INSIDE it (実 in 瓜実顔): that has only its
    # own tries (2026-12-08 replay: 実 = seed was given after one "I don't know", the 4 turns on the whole word counted)
    if focus and lw and (lw == focus or focus in lw):
        lt = max(lt, len(turns))
    # #102: when the
    # page has already told him what the sentence means in English, the questions map the Japanese onto that English.
    es = d.get("en_shown")
    en_shown = ""
    if isinstance(es, int) and doc and 0 <= es < len(doc["sentences"]):
        en_shown = doc["sentences"][es].get("en", "")
    gw_at = 1 if en_shown else 2
    gw = (f"GIVE_WORD: allowed for {lw} (the learner has tried {lt} times)." if lw and lt >= gw_at else
          f"GIVE_WORD: NOT allowed yet ({lw}: {lt} tries so far; next is a clue)." if lw else "GIVE_WORD: NOT allowed (no word tried yet).")
    # his question about a piece INSIDE the word (瓜実顔: "what does Zane mean?"), from any reply in this circle: it
    # stays the thing to cross until he can say it (23:55-23:57 it was asked three times and judged crossed without it)
    fp = None
    for t in reversed(turns):
        fp = focus_piece(str(t.get("reply", "")), focus) if focus else None
        if fp:
            break
    pq = ""
    if fp:
        c, r, base = fp
        ents = dict_entries([c], "名詞", reading=base, n_entries=1) or dict_entries([c], "名詞", reading=r, n_entries=1)
        dl = "; ".join(g for g, _ in ents[0][1][:2]) if ents else ""
        pq = (f"\n\nHIS QUESTION, ABOUT A PIECE OF {focus}: what {c} is doing in {focus}, where it is read {r}"
              + (f" (JMdict, {c} read {base}: {dl})" if dl else "") +
              f". Take it NOW, before the whole word: work it like any word (a clue, a narrower question; not the meaning "
              f"outright before he has tried twice), then tie it back: how {c} and the rest make {focus}. assess is "
              f"got_it only when he can say what {c} does in the word, not for the whole word's meaning alone.")
    # a piece the dictionary has a line for: that line is said once (below), and the model is kept off the piece
    pf = part_fact(focus, fp[0], sc.get("meaning", "")) if fp and kind in ("word", "item") else None
    pf_told = any("The dictionary has" in str(t.get("say_en", "")) for t in turns)
    pf_now = bool(pf and turns and focus_piece(str(turns[-1].get("reply", "")), focus))
    if pf:
        pq = (f"\n\nHE ASKED ABOUT A PIECE OF {focus}: {fp[0]}. The dictionary has {pf[0]} = {pf[1]}, and he "
              f"{'has been told that' if pf_told else 'is being told that now'}. Say nothing else about {fp[0]} or about "
              f"where the word comes from, and do not ask him about {fp[0]}: go on with what the whole word {focus} means. "
              f"If his idea of the word fits (a shape, a look), take it; do not correct it with anything that is not written here.")
        fp = None
    alts = [str(x)[:200] for x in (d.get("alts") or []) if x and x != (turns[-1].get("reply") if turns else "")][:3]
    heard = (f"\nLAST REPLY HEARD AS: {'Japanese' if d.get('lang') == 'ja' else 'English'} speech"
             + (f"; the recognizer's other guesses: {' | '.join(alts)}" if alts else ""))
    h = d.get("heard") or {}
    if h.get("en") or h.get("ja"):  # hear.py listened to the same audio (2026-12-07)
        said_ja = ", ".join(x["ja"] for x in h.get("said") or [])
        heard = ("\nLAST REPLY, THE SAME AUDIO READ SEVERAL WAYS:"
                 f"\n  local reader, as English: {str(h.get('en', ''))[:300]}"
                 f"\n  local reader, as Japanese: {str(h.get('ja') or '(not read: the English reading was clear)')[:300]}"
                 f"\n  Chrome, set to {'Japanese' if d.get('lang') == 'ja' else 'English'}: {str(d.get('chrome', ''))[:300]}"
                 + (f"\n  WORDS OF THIS PART HEARD: {said_ja}" if said_ja else "\n  WORDS OF THIS PART HEARD: none"))
    mem = (part_memory(p, d.get("text_id", ""), str(d.get("part", "")), _fresh_since(p, d.get("text_id", ""), d.get("hours")))
           if kind in ("check", "gist") else {})
    earlier = "".join(f"\nEARLIER (recently), crossing this part's {k}, the learner said: \"{v['said']}\". Count what it already shows; "
                      "don't ask for it again." for k, v in mem.items() if v.get("fresh") and v.get("said") and k in ("gist", "check"))
    shown_note = (f"\n\nENGLISH ALREADY TOLD: the learner has just been told, in English, what sentence {es} means: \"{en_shown}\". "
                  f"Start from that English, which they understand: ask which words of it this Japanese word or piece carries "
                  f"(\"In 'if we put two or three shots into its yellow flank', which English words is お見舞い?\"), or give a "
                  f"choice between two pieces of that English. Never ask what the sentence means, and never ask anything the "
                  f"learner could not answer from that English plus words they know. The rule against translating the text "
                  f"does not apply to this sentence: its English has been told. After the first \"I don't know\", make the next move a "
                  f"choice between two pieces of that English (one of them right); give the word only after that.") if en_shown else ""
    user = (f"THIS PART (sentence numbers {start}-{end - 1}; the translations are for you, never read them out):\n{part}\n\n"
            f"TARGET (never say it): {sc['target']}{earlier}{shown_note}\n\nCONVERSATION:\n{sc['first']}\n" + "\n".join(convo) + heard + pq +
            f"\n\n{gw}\n\n{moves_brief(p)}" + (ruby_note(sents) if sents else "") + text_note(doc))
    j = llm(CIRCLE_SYSTEM + persona(d, doc), user, CIRCLE_SCHEMA, temperature=0.3)
    text = "".join(x["ja"] for x in sents)
    out = {"assess": j.get("assess", "not_yet"), "react_en": str(j.get("react_en", "")).strip(),
           "move": j.get("move", "narrow"), "say_en": str(j.get("say_en", "")).strip(), "say_ja": str(j.get("say_ja", "")).strip(),
           "word_ja": str(j.get("word_ja", "")).strip(), "word_reading": "", "word_en": "",
           "answer_lang": j.get("answer_lang", "en"), "note": str(j.get("note", "")).strip()[:200], "sentence": -1,
           "named": "", "next_piece": "", "ladder_en": ""}
    # making his own sentence: no Japanese line from the tutor, it models the answer (2026-12-08 replay: "食べていますか？"
    # spoken before "how would you say 'is eating'?", 2 of 2 runs after "食べる" / "I don't know")
    if kind == "use":
        out["say_ja"] = ""
    # An adverb on a 'not' (とうてい): saying it makes the 'not' stronger IS the point. The 12b judged "it makes it
    # stronger" closer in 4 of 4 runs even when told (2026-12-07), then spelled out the answer to push further.
    # Only a short answer: at 20:26 a long complaint ("…a completely different sentence…") matched and was taken as got_it.
    last_reply = str(turns[-1].get("reply", "")) if turns else ""
    if ("makes the 'not' stronger" in sc.get("target", "") and out["assess"] != "got_it" and turns
            and len(last_reply.split()) <= 12 and _STRONGER.search(last_reply)):
        out.update(assess="got_it", react_en="Yes, that's it: it makes the 'not' stronger.", say_en="")
    # a right answer the model didn't take (means_hit): the word's circle is crossed; a word asked about inside a bigger
    # target (こんな in sentence 1) is confirmed instead of "given" as if he hadn't said it
    if turns and out["assess"] != "got_it" and not fp and not last_reply.startswith("("):
        if kind in ("word", "item") and focus:
            hit = means_hit(last_reply, "; ".join(x for x in (sc.get("meaning", ""), word_meanings(focus, sents)) if x))
            if not hit and sc.get("meaning"):
                # the meaning said in two goes: "oval type shape" and then "comparing her face to the shape of a
                # fruit" is "oval face" (2026-12-08 replay: the word was GIVEN to him right after). Every meaning
                # word of one alternative, across his replies in this circle, the newest reply holding one of them.
                mine = set(_words(" ".join(str(t.get("reply", "")) for t in turns if not t.get("meta") and not str(t.get("reply", "")).startswith("("))))
                now = set(_words(last_reply))
                for alt in [x.strip(" .,'\"") for x in re.split(r"[/;,]| or ", re.sub(r"\([^)]*\)", " ", sc["meaning"]))]:
                    cw = [x for x in _words(alt) if x not in _STOPW and x not in _GENERIC]
                    if len(cw) >= 2 and all(x in mine for x in cw) and any(x in now for x in cw):
                        hit = alt
                        break
            if hit:
                out.update(assess="got_it", react_en=f"Yes: {first_sense(hit)}.", say_en="")
        elif (lw0 := str(turns[-1].get("word_ja") or "")) and (hit := means_hit(last_reply, word_meanings(lw0, sents))):
            out.update(assess="closer", move="narrow", word_ja="", react_en=f"Yes: {lw0} is \"{first_sense(hit)}\".",
                       say_en="With that, try the whole thing again: what does it say?", say_ja="")
    # the other way: a short answer to a question about ONE word inside a sentence/gist target never crosses the whole
    # target (2026-12-08 replay: "This, kind of." for こんな was judged to cross sentence 1)
    if (turns and out["assess"] == "got_it" and kind not in ("word", "item", "piece", "form", "use") and len(turns) > 1
            and (lw0 := str(turns[-1].get("word_ja") or "")) and len(_words(last_reply)) <= 5
            and means_hit(last_reply, word_meanings(lw0, sents))):
        out.update(assess="closer", move="narrow", word_ja="", react_en=f"Yes: that's {lw0}.",
                   say_en="With that, try the whole thing again: what does it say?", say_ja="")
    # and a word whose meaning is an intensified one ("pure white") is not crossed by the plain word alone ("white"):
    # the step 真 adds is the point (2026-12-08 replay: "white" was judged got_it after the prompt examples)
    if turns and out["assess"] == "got_it" and kind in ("word", "item") and focus and not last_reply.startswith("("):
        rw = set(_words(last_reply))
        for alt in re.split(r"[/;,|]| or ", re.sub(r"\([^)]*\)|\[[^\]]*\]|\d\)", " ", "; ".join(
                x for x in (sc.get("meaning", ""), word_meanings(focus, sents)) if x))):
            aw = _words(alt)
            if len(aw) == 2 and aw[0] in _INTENS and aw[1] in rw and not (rw & _INTENS):
                out.update(assess="closer", move="clue", word_ja=focus, react_en=f"Yes, {aw[1]}.",
                           say_en=f"And how {aw[1]}? What does the first part of {focus} add?", say_ja="")
                break
    # "Yes?" to an either-or question ("a specific thing, or a 'type' of something?") answers neither: ask which, and
    # don't take it as not knowing (23:47: "…", the meaning he had just said himself)
    prev_q = str(turns[-1].get("say_en", "")) if turns else ""
    if (out["assess"] != "got_it" and re.fullmatch(r"\W*(yes|yeah|yep|no|nope|maybe)\W*", last_reply, re.I)
            and " or " in prev_q and "?" in prev_q):
        out.update(assess="not_yet", move="narrow", react_en="", say_ja="",
                   say_en="Which one? " + prev_q[prev_q.rfind(".", 0, prev_q.find(" or ")) + 1:].strip())
    # a sentence: the meaning is the tutor model's call; which pieces of how it's built his words show is pieces_judge's.
    # At goal "all" (mastery) a sentence whose meaning is crossed stays open while more than sc["allow"] pieces are, and
    # the next open one is asked.
    # At goal "meaning" it crosses on the meaning; the open pieces are only named by the page at the end.
    if sc.get("pieces") and turns:
        valid = {x["n"] for x in sc["pieces"]}
        prior = {int(n) for n in (d.get("covered") or []) if str(n).isdigit()} & valid
        piece_phase = bool(d.get("meaning_ok")) and sc["mastery"]
        asked = {int(n) for n in (d.get("asking") or []) if str(n).isdigit()} & valid
        cov = prior | (pieces_judge(doc["sentences"][sc["home"]], sc["pieces"], "\n".join(convo)) & valid)
        if piece_phase and out["assess"] == "got_it":  # the model judged his answer to the piece(s) just asked
            cov |= asked
        open_ = [x for x in sc["pieces"] if x["n"] not in cov]
        meaning_ok = bool(d.get("meaning_ok")) or out["assess"] == "got_it"
        out.update(covered=sorted(cov), meaning_ok=meaning_ok, asking=[],
                   pieces={"shown": len(cov), "total": len(valid), "open": [f"{x['piece']} ({x['phrase']})" for x in open_]})
        if sc["mastery"] and meaning_ok:
            if len(open_) <= sc["allow"]:  # crossed: no question about a further piece (replay: "What does the な do…?" as it ended)
                out.update(assess="got_it", say_en="" if "?" in out["say_en"] else out["say_en"])
            else:
                nx = [x for x in open_ if x["phrase"] == open_[0]["phrase"]][:2]  # one phrase at a time
                q = (f"In {nx[0]['phrase']}: how do the words before {nx[0]['piece'].split('→')[1]} connect to it?"
                     if "→" in nx[0]["piece"] else
                     f"In {nx[0]['phrase']}: what does {' and '.join(x['piece'] for x in nx)} add?")
                keep = piece_phase and out["assess"] != "got_it" and "?" in out["say_en"]  # its own smaller step on the asked piece
                if keep:
                    out["asking"] = sorted(asked)
                else:
                    out.update(move="narrow", word_ja="", say_ja="", sentence=-1, asking=[x["n"] for x in nx],
                               react_en=(("Yes, that's what it says. " if not piece_phase else "Yes. ") if out["assess"] == "got_it"
                                         else out["react_en"]),
                               say_en=("Now how it's built. " if not piece_phase else "") + q)
                out["assess"] = "closer"
    named = str(j.get("named", "")).strip().strip("「」")
    if named and turns and not _ASKCUE.search(str(turns[-1].get("reply", ""))):
        named = ""  # the model names pieces from answers too (死に from "makes Shiniso mean at all"): only an asking reply
    if named and focus and named == focus:  # the model names the word being worked on (仰向 at 20:45): no new piece
        named = ""
    # "…": the piece joined to the word, before any word he only repeated in romaji (the
    # 23:53 replay named 瓜実 from "…")
    if not named and turns and focus and _GRAMCUE.search(last_reply):
        named = joining_piece([x for x in sents if focus in x["ja"]], focus)
    if not named and turns:  # the model often misses a question asked in romaji: look for it here
        named = asked_piece(str(turns[-1].get("reply", "")), sents, focus)
    if focus and named.startswith(focus) and named != focus:  # "死にますとも" when he asked about とも
        named = named[len(focus):].strip("、 ")
    for k in ((plan or {}).get("key") or []):  # a key word is taught anyway: only the rest of the phrase is new
        kb = k["ja"].strip("〜~～ ")
        if named.startswith(kb) and named != kb:
            named = named[len(kb):].strip("、 ")
    if named and named in text and named != focus:
        out["named"] = named
        touch(d, [named], "asked", note="in an exercise", create=True)
    if pf and pf_now:
        fact = (f'The dictionary has {pf[0]} as "{pf[1]}".' if not pf_told else
                f'The dictionary has {pf[0]} as "{pf[1]}", and that is all I know for sure about that part.')
        if out["assess"] == "got_it":
            out["say_en"] = fact
        else:
            out.update(move="clue", word_ja=focus, say_ja="", react_en="", say_en=f"{fact} With that, what could {focus} mean?")
    # a word of the Check question he asks about without naming it: answered from the question's own words
    if kind == "check" and plan and turns and out["assess"] != "got_it":
        qa = question_word_answer(plan.get("check_q_ja", ""), str(turns[-1].get("reply", "")), plan.get("check_q_en", ""))
        if qa:
            out.update(assess="not_yet", move="narrow", word_ja="", react_en=qa, say_ja=plan.get("check_q_ja", ""),
                       say_en="So, the question again.")
            j["sentence"] = -1
    si = j.get("sentence", -1)
    si = si if isinstance(si, int) and start <= si < end else -1
    w = out["word_ja"]
    if w and w not in text and w != focus:
        w = out["word_ja"] = ""
    if w:
        if si < 0 or w not in doc["sentences"][si]["ja"]:
            si = next((i for i in range(start, end) if w in doc["sentences"][i]["ja"]), -1)
        out["word_reading"] = (sc["focus_reading"] if w == focus and sc["focus_reading"] else
                               text_reading(sents, w) or kana_only(hira(str(j.get("word_reading", "")).strip())))
    out["sentence"] = si
    # A sentence is not crossed by one piece of it. Simulated beginner, 2026-12-08: "she is spreading her hair out" got
    # "Yes ... Now, what is she spreading her hair out on?" and the sentence's ✓, with the face never mentioned. The
    # model's own further question says it is not done; it stands as a step when his words in this circle hold under
    # 40% of what the sentence says.
    # 2026-12-11 (his first real day): "Yes, you got that he doesn't care about anything. Now let's look at the second
    # half of that sentence. What do you think he wants to do?" was a got_it, the step ended there, and the half with
    # 早くタンタアーンと、やって見たいもんだなあ was never asked ("we couldn't do the very last chunk"). His words over
    # the whole circle held enough of the sentence to pass the 40% line. A question that names a part still to do is
    # not done, whatever the share; any other further question needs 75% of the sentence said.
    if (out["assess"] == "got_it" and kind == "sentence" and "?" in out["say_en"] and isinstance(sc.get("home"), int)
            and 0 <= sc["home"] < len(sents)
            and (_REST_Q.search(out["say_en"]) or said_share(turns, sents[sc["home"]].get("en", "")) < 0.75)):
        out.update(assess="closer", move="narrow")
    if out["assess"] == "got_it" and "?" in out["say_en"]:  # crossed: the step ends, so no question is left hanging
        out["say_en"] = ""
    if out["assess"] == "got_it":
        # Crossed after misses: the ladder is the ROUTE that worked, the tutor's last move before he got it, as it was
        # said (it passed the leak checks then). Not kept when that move gave the word: being told is no route.
        # (A model-written "hook" was tried first, 2026-12-07: it came out as praise, as the meaning itself, or about
        # another word.)
        pm = turns[-1] if len(turns) > 1 else {}
        if pm.get("move") in ("narrow", "choice", "replay", "find", "word", "clue"):
            route = re.sub(r"\((?:Now shown written|The learner was shown)[^)]*\)\s*", "", str(pm.get("say_en", ""))).strip()
            out["ladder_en"] = (str(pm.get("say_ja", "")).strip() + " " + route).strip()[:200]
        if out["named"] and kind != "piece":  # he asked about something on the way: it comes next
            out["next_piece"] = out["named"]
        if praise_twice(out["react_en"], out["say_en"]):  # 19:58: "…" said twice
            out["say_en"] = ""
        if kind == "gist" and "?" in out["say_en"]:  # crossed: no further question is hung on it (2026-12-08 replay:
            out["say_en"] = ""                      # "Yes… Let's listen to this sentence again. What do you hear?")
        out.update(move="confirm", word_ja="", word_reading="", sentence=-1)
        out["react_en"], out["say_en"] = _SENT_REF.sub("this sentence", out["react_en"]), _SENT_REF.sub("this sentence", out["say_en"])
        _circle_log(d, kind, turns, out)
        return out
    if out["move"] == "confirm":
        out["move"] = "narrow"
    # ---- the rules the model must not break, checked here
    # turns already spent on this word. A turn where he was confused by the question itself is not a try (20:47: "…" counted, and the word was given).
    tries = sum(1 for t in turns[1:] if w and t.get("word_ja") == w and not t.get("meta"))
    if w and focus and (w == focus or focus in w):  # the circle's own word: every reply was a try at it (not a piece of it)
        tries = max(tries, sum(1 for t in turns if not t.get("meta")))
    if out["move"] == "give_word":
        if not w:
            out["move"] = "narrow"
        # he gave part of it already: never "take a guess" now, and while he keeps getting closer the circle keeps
        # going; the word is given only after 5 tries
        elif tries < 5 and out["assess"] == "closer":
            out.update(move="narrow", sentence=si, say_ja="",
                       say_en=out["say_en"] if out["say_en"] and not _near(out["say_en"], str(j.get("word_en", ""))) else
                       "You have part of it. What else does this sentence add?")
        elif tries < gw_at:  # a meaning is earned by two tries (one once the English is told, #102): a guess first
            out.update(move="word" if tries == 0 or si < 0 else "replay", sentence=si,
                       say_en=(f"Take a guess. What could {w} mean?" if tries == 0 or si < 0 else
                               f"Listen for {w} in its sentence. What could it mean there?"), say_ja="")
        else:
            out["word_en"] = str(j.get("word_en", "")).strip()[:60]
            # The circle's own word, given: the line must really say its meaning. 12:42–12:45 on 瓜実顔 the turn was
            # marked "gave: oval face" three times while the spoken line talked about one character and never said it.
            if sc["meaning"] and focus and (w == focus or focus in w) and not gives_away(out["react_en"] + " " + out["say_en"], sc["meaning"]):
                out.update(react_en="Okay.", say_ja="", word_en=sc["meaning"][:60],
                           say_en=f"{focus} means: {sc['meaning']}.")
            if focus and (w == focus or focus in w) and kind in ("word", "item"):
                out["done"] = "given"  # the page ends the circle here: told, comes back in review
                if sc["meaning"]:
                    out.update(react_en="Okay.", say_ja="", say_en=f"{focus} means: {sc['meaning']}.")
    if out["move"] in ("word", "clue") and not w:
        out["move"] = "narrow"
    # A failed replay is not followed by another replay: he asked for the sentence in a larger context and to pick
    # out the part himself (2026-12-07), and the model had never chosen that move on its own.
    # Not in a word's own circle: "what do you hear for the word 柔らか? Say back the words where you hear it" asks him to
    # find the word he was just given (20:46, "…"). There the replay stays a replay.
    prev = turns[-1].get("move", "") if turns else ""
    if (prev == "replay" and out["assess"] == "not_yet" and out["move"] == "replay" and si >= 0
            and kind not in ("word", "item", "piece", "form", "use")):
        q = out["say_en"].rstrip() or "What is happening here?"
        out.update(move="find", say_ja="", say_en=f"Here it is with the sentences around it. {q} Say back, in Japanese, the words where you hear it.")
    said = out["react_en"] + " " + out["say_en"]
    leaks = ([plan["gist_en"], plan["check_a_en"]] if plan else []) + [x.get("en", "") for x in sents if not (en_shown and x.get("en", "") == en_shown)]
    leak = next((x for x in leaks if x and _near(said, x)), "")
    if not leak and sc["meaning"] and out["move"] not in ("give_word", "choice") and not en_shown:  # #102: quoting the told English is the point
        leak = gives_away(said + " " + out["say_ja"], sc["meaning"])
    if not leak and out["move"] == "give_word" and sc["meaning"] and w != focus:  # another word's meaning may not
        leak = gives_away(said, sc["meaning"])                                   # carry the target's meaning
    if leak:
        log.info("circle: the model's line gave the answer away (%s), replaced: %s", leak[:60], said[:160])
        h0 = sc.get("home", -1)
        fs = si if si >= 0 else (h0 if start <= h0 < end else -1)
        if focus and fs >= 0:
            out.update(move="replay", sentence=fs, react_en="Okay.", say_ja="", word_en="", word_ja=focus,
                       word_reading=sc["focus_reading"], say_en=f"Listen for {focus} in its sentence. What could it mean there?")
        elif focus:
            out.update(move="clue", sentence=-1, react_en="Okay.", say_ja="", word_en="", word_ja=focus,
                       word_reading=sc["focus_reading"], say_en=f"Say {focus} out loud once. Does it sound like any word you know?")
        else:
            out.update(move="replay", sentence=fs, react_en="Okay.", say_ja="", word_en="",
                       say_en="Listen to this sentence again. What do you catch in it? Any word at all.")
    if out["move"] == "find":
        out["answer_lang"] = "ja"
    if out["move"] in ("replay", "find") and out["sentence"] < 0:
        h0 = sc.get("home", -1)
        out["sentence"] = h0 if isinstance(h0, int) and start <= h0 < end else -1
        if out["sentence"] < 0:  # nothing to play (a review word whose text is gone)
            out["move"] = "clue" if focus else "narrow"
            if focus:
                out.update(word_ja=focus, word_reading=sc["focus_reading"],
                           say_en=f"Say {focus} out loud once. Does it sound like any word you know?")
    out["react_en"], out["say_en"] = _SENT_REF.sub("this sentence", out["react_en"]), _SENT_REF.sub("this sentence", out["say_en"])
    if not out["say_en"]:
        out["say_en"] = "What do you catch? Any word at all."
    _circle_log(d, kind, turns, out)
    return out


# ---------------------------------------------------------------- the tutor's line between tools
# The page picks the next tool by plain rules (index.html: tutorNext). What the tutor SAYS as it moves there is the
# tutor's own. So no fixed sentence and no rule
# that it must speak or must give its reason: the model gets what just happened and where it is going, and writes one
# line or nothing. It is given nothing about the text, so there is no answer here for it to give away.
BRIDGE_SCHEMA = {"type": "object", "properties": {"say_en": {"type": "string"}}, "required": ["say_en"]}
BRIDGE_SYSTEM = """You are a Japanese tutor in the middle of a spoken lesson on one short part of a text. Your tools on a part:
- Gist: he hears the part and says what it is about.
- Words: working out the part's words (and sometimes each sentence).
- Shadow: he says a sentence along with the voice.
- Check: one question on the whole part.
You have just decided which tool to use next, and why. Your own words are a tool as well: use them only when they help him right now.

Reply with say_en: ONE short line to say aloud, in plain English, as you move to the next tool. Or an empty string, when going straight on is better. Whether to mention your reason is up to you. Speak to him as "you". Do not name the tools by their labels unless it reads naturally.
You know nothing about the text here, so say nothing about what it says or what any word means. At most 18 words."""


def bridge(d: dict) -> dict:
    ctx = {k: str(d.get(k, ""))[:200] for k in ("just_used", "how_it_went", "next", "why")}
    say = ""
    try:
        j = llm(BRIDGE_SYSTEM + persona(d), json.dumps(ctx, ensure_ascii=False), BRIDGE_SCHEMA, temperature=0.6, tries=1)
        say = " ".join(str(j.get("say_en", "")).split())
        ok = True
    except Exception as e:  # no line is a fine outcome: the lesson goes on
        log.info("bridge failed: %s", e)
        ok = False
    if len(say) > 200:
        say = ""
    log.info("bridge %s", json.dumps({**ctx, "say": say}, ensure_ascii=False))
    return {"say_en": say, "ok": ok}


def persona(d: dict, doc=None) -> str:
    """The tutor's voice, from ⚙ Settings. Added to the system prompt; the teaching rules and the leak
    guards still apply to every line (react_en + say_en are checked together)."""
    if (d or {}).get("persona") != "lit":
        return ""
    title = str((doc or {}).get("title", "")).strip() or "this text"
    return ("\n\nVOICE (the learner switched this on, for fun): you are a mildly annoying but earnest and sweet literature "
            f"teacher who adores this text ({title}). Lean into it in your English lines: sigh happily over a word, its "
            "sound or its rhythm; call a line gorgeous or delicious; call the learner 'my dear' now and then; now and then "
            "ask how a line makes them feel, admit to being a little emotional, or mention jotting something in your "
            "little notebook. Sweet and encouraging, never mean or sarcastic: a miss gets earnest, slightly over-the-top "
            "reassurance. Keep it SHORT: one flourish per line, about 10 words, because every line is read aloud and he "
            "waits for it. Gush only about what he has already said or about how the Japanese sounds, never about what "
            "the text means that he hasn't worked out yet: every rule above still holds, and a flourish that hints at the "
            "answer counts as giving it away. Don't state facts about the author or the period unless you are sure. "
            "Japanese stays in Japanese script.")


def text_note(doc) -> str:
    """The learner's own note on a text: his history with it. He writes and edits it on Home; every prompt about the text carries it."""
    if sim_run():  # the note is the learner's history with the text, not a simulated student's
        return ""
    note = str((doc or {}).get("note", "")).strip()
    return f"\n\nTHE LEARNER'S OWN NOTE ON THIS TEXT (his history with it; let it shape how you teach): {note}" if note else ""


def part_context(doc: dict, plan: dict) -> str:
    sents = doc["sentences"][plan["start"]:plan["end"]]
    keys = "; ".join(f"{k['ja']} = {k['en']}" for k in plan.get("key", []))
    return (f"WHOLE TEXT (start):\n{doc['text'][:1500]}\n\nTHIS PART:\n" + "\n".join(s["ja"] for s in sents) +
            "\n\nTranslation:\n" + "\n".join(s.get("en", "") for s in sents) + f"\nKey items taught: {keys}" + text_note(doc))


def sentence_context(doc: dict, si) -> str:
    if si is None or not (0 <= si < len(doc["sentences"])):
        return "TEXT:\n" + doc["text"][:3000] + text_note(doc)
    s = doc["sentences"][si]
    words = "; ".join(f"{w['ja']}({w['reading']}) = {w['en']}" for w in s.get("words", []))
    gram = "; ".join(f"{g['form']} = {g['en']}" for g in s.get("grammar", []))
    return (f"TEXT:\n{doc['text'][:2500]}\n\nCURRENT SENTENCE: {s['ja']}\nTranslation: {s.get('en', '')}\n"
            f"Gloss: {s.get('literal', '')}\nWord list: {words}\nGrammar: {gram}" + text_note(doc))


def grade(d: dict) -> dict:
    doc = load_json(text_path(d["text_id"]), None)
    if not doc:
        raise KeyError(d["text_id"])
    p = progress()
    kind = d.get("kind", "meaning")
    plan = (doc.get("plans") or {}).get(d.get("part", ""))
    if kind == "meaning":
        task = "TASK: the learner was asked what the current sentence means."
        ctx = sentence_context(doc, d.get("sentence"))
    elif kind in ("gist", "check") and plan:
        ctx = part_context(doc, plan)
        if kind == "gist":
            task = ("TASK: the learner heard these sentences and was asked what they caught.\n"
                    f"A concise meaning of them: {plan['gist_en']}\n"
                    "Right if their words carry that meaning, or what happens in most of the sentences; details don't matter.")
        else:
            task = (f"TASK: comprehension check on this part.\nQuestion: {plan['check_q_ja']} ({plan['check_q_en']})\n"
                    f"Model answer: {plan['check_a_ja']} / {plan['check_a_en']}")
    else:
        q = (doc.get("questions") or [])[int(d.get("question", 0))]
        task = (f"TASK: comprehension question about the text.\nQuestion: {q['q_ja']} ({q['q_en']})\n"
                f"Model answer: {q['answer_ja']} / {q['answer_en']}")
        ctx = sentence_context(doc, None) + "\nGrammar forms in the lesson: " + "; ".join(
            sorted({g["form"] for s in doc["sentences"] for g in s.get("grammar", [])}))
    user = (f"{ctx}\n\n{task}\n\nLEARNER'S ANSWER ({d.get('lang', 'en')}, via speech recognition): {d.get('answer', '')}\n\n"
            f"LEARNER HISTORY:\n{history_brief(p) or '(first session)'}")
    j = llm(GRADE_SYSTEM + persona(d, doc), user, GRADE_SCHEMA)
    with lock:
        p = progress()
        sent = doc["sentences"][d["sentence"]] if kind == "meaning" and d.get("sentence") is not None else None
        wl = {w["ja"]: w for s in doc["sentences"] for w in s.get("words", [])}
        forms = [g["form"] for s in doc["sentences"] for g in s.get("grammar", [])]
        for k in (plan or {}).get("key", []):  # a part's key items count as the lesson's own words/forms
            if k["kind"] == "grammar":
                forms.append(k["ja"])
            else:
                wl[k["ja"]] = k
        for x in j.get("struggled", []):
            if re.search(r"spell|recogni|misheard|mishear|typo|transcri|kanji choice|written as", str(x.get("note", "")), re.I):
                continue  # a speech-recognition slip, not something the learner got wrong (テクノロジー, 2026-12-07)
            w = wl.get(str(x.get("ja", "")).strip(), {})
            if x.get("kind") == "grammar":  # なりたかったです -> the lesson's own form 〜たかった, so it is one item
                f = next((f for f in forms if f.strip("〜~") and f.strip("〜~") in str(x.get("ja", ""))), None)
                if f:
                    x["ja"] = f
            record(p, x.get("kind", "word"), str(x.get("ja", "")), False, doc["id"],
                   reading=w.get("reading") or kana_only(hira(str(x.get("reading", "")))), en=w.get("en") or str(x.get("en", "")),
                   note=str(x.get("note", ""))[:160], more={"via": "check"})
        for x in j.get("got_right", []):
            ja = str(x.get("ja", "")).strip()
            if x.get("kind") == "grammar":
                ja = next((f for f in forms if f.strip("〜~") and f.strip("〜~") in ja), "")
            elif ja not in wl:
                ja = ""
            if not ja:
                continue  # credit only words and forms that are on the lesson's lists
            w = wl.get(ja, {})
            record(p, x.get("kind", "word"), ja, True, doc["id"], reading=w.get("reading", ""), en=w.get("en", ""), more={"via": "check"})
        save_json(PROGRESS, p)
    if d.get("lang") != "ja":
        j["corrected_ja"] = ""  # nothing to correct in an English answer
    j["sentence_en"] = sent.get("en", "") if sent else ""
    return j


def ask(d: dict) -> dict:
    doc = load_json(text_path(d["text_id"]), None) if d.get("text_id") else None
    ctx = sentence_context(doc, d.get("sentence")) if doc else "(no text open)"
    convo = "\n".join(f"{m.get('who', '?')}: {m.get('text', '')}" for m in (d.get("convo") or [])[-8:])
    facts = str(d.get("facts", "") or "").strip()[:900]  # an old word on the card: what the dictionary says about it
    user = (f"{ctx}\n\nRECENT CONVERSATION:\n{convo or '(none)'}\n\nLEARNER HISTORY:\n{history_brief(progress()) or '(first session)'}"
            + (f"\n\nFACTS ON SCREEN (from the JMdict dictionary; for anything about this word's spelling or age use only "
               f"these, and say plainly when they don't cover what was asked):\n{facts}" if facts else "")
            + f"\n\nQUESTION: {d.get('question', '')}")
    return llm(ASK_SYSTEM + persona(d, doc), user, ASK_SCHEMA, temperature=0.4)


# ---------------------------------------------------------------- the tutor layer: talking with the learner
# 
#
# So there are layers:
#   the TUTOR      talk(): a conversation. It takes up what he says, weighs it against the text, answers, asks back,
#                  and changes the lesson when his words call for it (actions). It sits above every tool.
#   the TOOLS      Gist, Words, Shadow, Check, Review: exercises (circle() and the page's steps). A tool only asks
#                  and judges; whenever he stops to think aloud or ask, the tutor layer takes over until HE goes back.
#   the MATERIALS  the text, its translations, the word lists, how each sentence is built, the dictionary, pitch.
#   the RECORD     progress, the learner's ledger, the tutor's notes.
# In a talk the tutor may explain. It does not hand over the answer to the exercise he paused unless the talk gets
# there or he asks; when its own words do give that answer, the page ends the exercise as "told" (it comes back in
# review), so nothing is counted as worked out that was not.
TALK_DO = ["replay_sentence", "tell_answer", "skip_question", "work_on", "save_for_later", "more_words", "fewer_words",
           "sentences_deeper", "sentences_lighter", "part_shorter", "part_longer", "use_tool", "note"]
TALK_SCHEMA = {"type": "object", "properties": {
    "say_en": S, "show_ja": S, "sentence": {"type": "integer"},
    "he_is": {"type": "string", "enum": ["talking", "finished"]},
    "has_answer": {"type": "boolean"},
    "actions": arr({"do": {"type": "string", "enum": TALK_DO}, "value": S, "because": S}),
}, "required": ["say_en", "show_ja", "sentence", "he_is", "has_answer", "actions"]}

TALK_SYSTEM = f"""You are a Japanese tutor talking with your one student about a text you are reading together. {LEARNER}
He has stopped the exercise to think aloud, ask something, or push back. This is the best part of the lesson, not an
interruption: you have all the time in the world, and he decides when to go back.

How to talk with him ("say_en", spoken aloud, at most 4 short sentences):
- Take up HIS thought. Say exactly what is right in it, and point at what in the Japanese supports it: quote the word
  or piece in Japanese script. If a part of it does not fit, say which part, and what in the text shows that.
- Answer a direct question directly and plainly. Do not answer a question with only another question.
- Explain how the meaning comes out of the Japanese when that is what he is after: which word or piece carries which
  part of the meaning. Use THE SENTENCES, WORDS and HOW IT IS BUILT below.
- Facts about what a word or a part of a word means, how it is read, or where it comes from: ONLY what is written
  below. If it is not there, say plainly that you are not sure. Never make one up.
- If he is right, say so. Do not argue him out of an idea the text and the dictionary support.
- About Japanese beyond this text (how a word is used elsewhere, an example sentence of your own, a rule in general)
  you can be wrong. Say only what you are sure of, say "I believe" when you are not, and show it in THIS text when
  you can. Never build a claim on a made-up example.
- You may end with one question that takes HIS thought a step further IN THIS TEXT. Do not set him a new drill, do
  not bring in words that are not in the text unless he asks for them, and never ask him to produce Japanese he has
  not met. When his point is settled and he has nothing more, a plain statement is a fine ending. Never end with "Does that help?", "Does that
  make sense?" or the like, and never tell him to get back to the exercise.
- When he says he has what he wanted (he_is = finished), say one short friendly line with no question.
- Do not remark on whether he has read this text before.
- THE EXERCISE HE PAUSED is given below with its answer. Do not just hand that answer over; help him reason. If he
  asks outright to be told, tell him plainly and add the action tell_answer.

"show_ja": one word or short phrase from the text to put on screen and read aloud, or "". "sentence": the number of the
sentence you are talking about, as numbered below (the numbers he sees on screen), or -1.
"he_is": "finished" only when his last words say he has what he wanted or wants to go on (okay, got it, thanks, let's
continue). Otherwise "talking".
"has_answer": true only when his own words in this talk now show the answer to the exercise he paused.

"actions": changes you make to the lesson BECAUSE OF WHAT HE SAID. Usually none: []. Each needs "because" = his own words
that call for it, copied from what he said.
- replay_sentence (value = sentence number): he wants to hear it again.
- tell_answer: he asked outright for the answer to the exercise.
- skip_question: he wants to leave this question.
- work_on (value = a word or piece copied from the text): he wants to work on that next.
- save_for_later (value = a word from the text): he wants to come back to it another day.
- more_words / fewer_words: he wants more, or fewer, of the words worked on.
- sentences_deeper / sentences_lighter: he wants sentences taken apart more, or only for their meaning.
- part_shorter / part_longer: he wants to read in smaller, or bigger, parts.
- use_tool (value = gist, words, shadow or check): he wants to do that now.
- note (value = one line): something about how he wants to be taught, for next time.
In say_en, tell him in a few words what you changed."""


# His plainest requests, read in code as well: the 12b took "can we just do the meaning of the sentences for now" as a
# note for next time in 1 run of 2 and changed nothing. (A second net under the model, not a replacement for it.)
_TALK_ASKS = [
    ("sentences_lighter", r"\bjust (do |want |give me )?(the )?(meaning|gist)\b|\b(skip|drop|stop|no more|without) (the |asking (me )?(about )?)?(grammar|particles?|pieces|how it'?s built|what (each|every) \w+ adds)|\b(particle|grammar) questions? (are|is) (confusing|too much)"),
    ("sentences_deeper", r"\b(take|break) (it|them|the sentences?) apart\b|\bmore (grammar|about how (it|they)'?s? (is |are )?built)\b|\bask me about (the )?(grammar|particles|pieces)"),
    ("fewer_words", r"\b(fewer|less|too many) words\b|\b(only|just) the key words\b"),
    ("more_words", r"\b(more|every|all the) words?\b(?! (I|that|you))"),
    ("part_shorter", r"\b(shorter|smaller) (parts?|chunks?|pieces of text|bits)\b|\b(parts?|chunks?) (are|is) too (long|big|much)\b"),
    ("part_longer", r"\b(longer|bigger|larger) (parts?|chunks?)\b|\b(parts?|chunks?) (are|is) too (short|small)\b"),
    ("replay_sentence", r"\b(play|say|read|hear) (it|that|this|the sentence|that sentence)( once)? (again|more)\b|\bone more time\b"),
    ("skip_question", r"\b(can|could|let'?s|shall) (we )?(just )?(move on|skip (this|that|it))\b"),
    ("tell_answer", r"\bjust tell me\b|\b(tell|give) me the answer\b|\bwhat'?s the answer\b"),
]


def _overlap(a: str, b: str) -> int:
    return len({w for w in _words(a) if w not in _STOPW and len(w) > 2} & set(_words(b)))


def talk(d: dict) -> dict:
    """One turn of the tutor talking with him. d: text_id, part ("a-b"), sentence, said, talk [{you, tutor}] (this
    talk so far), open {kind, about, question, + the circle's own fields} (the exercise he paused, or null),
    settings {words, sentences, part_size, tools}. -> say_en, show_ja, show_reading, sentence, done, has_answer,
    gave_answer, actions [{do, value, because}]."""
    doc = load_json(text_path(d.get("text_id", "")), None) if d.get("text_id") else None
    said = str(d.get("said", "")).strip()[:900]
    hist = [(str(t.get("you", ""))[:500], str(t.get("tutor", ""))[:500]) for t in (d.get("talk") or [])][-8:]
    sents = (doc or {}).get("sentences") or []
    try:
        a, b = (int(x) for x in str(d.get("part", "")).split("-"))
    except ValueError:
        a, b = 0, 0
    a, b = max(0, a), min(len(sents), b)
    si = d.get("sentence")
    si = si if isinstance(si, int) and 0 <= si < len(sents) else -1
    if b <= a and si >= 0:
        a, b = si, si + 1
    op = d.get("open") or {}
    sc = None
    if op and doc:
        try:
            sc = circle_scope({**op, "text_id": d.get("text_id", ""), "part": d.get("part", "")})
        except Exception:  # noqa: BLE001
            sc = None
    if sc and isinstance(sc.get("home"), int) and sc["home"] >= 0 and si < 0:
        si = sc["home"]
    # the materials: the sentences, their words, how the sentence in hand is built, the dictionary on the word in hand
    lo, hi = (a, b) if b - a <= 8 else (max(a, si - 2), min(b, si + 3)) if si >= 0 else (a, a + 8)
    rows = []
    for i in range(lo, hi):
        x = sents[i]
        words = "; ".join(f"{w['ja']}({w.get('reading', '')}) = {w.get('en', '')}" for w in x.get("words", [])[:14])
        rows.append(f"{i + 1}. {x['ja']}\n   means: {x.get('en', '')}\n   words: {words}")
    built = ""
    if 0 <= si < len(sents):
        try:
            built = "\n".join(f"  {p['piece']} (in {p['phrase']}): {p['what']}" for p in sentence_pieces(sents[si]["ja"])[:14])
        except Exception:  # noqa: BLE001
            built = ""
        gram = "; ".join(f"{g['form']} = {g['en']}" for g in sents[si].get("grammar", [])[:6])
        built = (f"\n\nHOW SENTENCE {si + 1} IS BUILT (its small pieces, in order):\n{built}" if built else "") + (f"\n   forms: {gram}" if gram else "")
    focus = (sc or {}).get("focus", "")
    facts = ""
    if focus:
        try:
            facts = f"\n\nDICTIONARY on {focus}: {dict_line(focus, sents[si]['ja'] if si >= 0 else '')}" + word_parts(focus).split(" That is ALL")[0]
        except Exception:  # noqa: BLE001
            facts = ""
    # the dictionary on Japanese words he typed or that the question holds (見た目 was explained as "見える + 目", made up)
    seen, extra = {focus}, []
    for src in (said, str(op.get("question", ""))):
        for t in (TAGGER(src) if TAGGER and re.search(r"[぀-ヿ一-鿿]", src) else []):
            w = t.surface  # kana words too: JMdict has とうてい as "[with neg. sentence]", which the 12b got wrong unaided
            if (w in seen or len(extra) >= 5 or not (_HAS_KANJI.search(w) or (len(w) >= 3 and t.feature.pos1 in ("副詞", "名詞", "形容詞", "動詞", "形状詞", "連体詞", "接続詞")))):
                continue
            seen.add(w)
            try:
                g = dict_line(w, src)
            except Exception:  # noqa: BLE001
                g = ""
            if g:
                extra.append(f"  {g[:160]}")
    if extra:
        facts += ("\n\nDICTIONARY on words he or the question named (a note in [brackets] is a rule of use: keep to it):\n"
                  + "\n".join(extra))
    paused = "(none: he is between exercises)"
    if sc:
        paused = (f"{op.get('about', sc['kind'])}. The tutor had asked: {str(op.get('question', ''))[:300] or '(the opening question)'}\n"
                  f"Its answer (he has not given it yet): {str(sc.get('target', ''))[:700]}")
    st = d.get("settings") or {}
    setting = "; ".join(f"{k}: {st[k]}" for k in ("words", "sentences", "part_size", "tools") if st.get(k))
    convo = "\n".join(f"HE: {y}\nYOU: {t}" for y, t in hist)
    user = ((f"TEXT: {doc.get('title', '')}\n" if doc else "") +
            "THE SENTENCES (numbered; the translations and word lists are yours to use and to quote from):\n" + ("\n".join(rows) or "(no text open)") +
            built + facts + f"\n\nTHE EXERCISE HE PAUSED: {paused}" + (f"\n\nLESSON SETTINGS NOW: {setting}" if setting else "") +
            (f"\n\nTHIS TALK SO FAR:\n{convo}" if convo else "") + f"\n\nHE NOW SAYS: {said or '(he asked to talk and has not said more yet)'}" +
            (text_note(doc) if doc else ""))
    try:
        j = llm(TALK_SYSTEM + persona(d, doc), user, TALK_SCHEMA, temperature=0.4)
    except Exception as e:  # noqa: BLE001
        log.info("talk failed: %s", e)
        return {"say_en": "I lost my thread there. Say it once more?", "show_ja": "", "show_reading": "", "sentence": -1,
                "done": False, "has_answer": False, "gave_answer": False, "actions": [], "ok": False}
    out = {"say_en": str(j.get("say_en", "")).strip()[:700], "show_ja": str(j.get("show_ja", "")).strip()[:40], "show_reading": "",
           "sentence": (j["sentence"] - 1) if isinstance(j.get("sentence"), int) and j["sentence"] >= 1 else -1,
           "done": j.get("he_is") == "finished", "has_answer": bool(j.get("has_answer")),
           "gave_answer": False, "actions": [], "ok": True}
    # a filler the 12b keeps adding from the note on the text ("Since you've read this before, does …?")
    out["say_en"] = re.sub(r"\s*Since you(?:'ve| have) (?:read|seen)[^.?!]*[.?!]", "", out["say_en"]).strip()
    out["sentence"] = out["sentence"] if isinstance(out["sentence"], int) and lo <= out["sentence"] < hi else -1
    if out["done"] and "?" in out["say_en"]:  # finished: nothing new is hung on it
        out["say_en"] = ". ".join(x for x in out["say_en"].replace("!", ".").split(". ") if "?" not in x).strip()
        out["say_en"] = (out["say_en"].rstrip(".") + ".") if out["say_en"] else ""
    text = "".join(x["ja"] for x in sents[lo:hi])
    if out["show_ja"] and out["show_ja"] not in text:
        out["show_ja"] = ""
    if out["show_ja"]:
        out["show_reading"] = text_reading(sents[lo:hi], out["show_ja"]) or ""
    # the changes: only from the list, only with his own words behind them, at most three
    his = " ".join([y for y, _t in hist] + [said])
    for x in (j.get("actions") or [])[:6]:
        do, val, why = str(x.get("do", "")), str(x.get("value", "")).strip()[:120], str(x.get("because", "")).strip()[:200]
        if do not in TALK_DO or len(out["actions"]) >= 3:
            continue
        if _overlap(why, his) < 2 and not (why and why.lower() in his.lower()):
            log.info("talk: action %s dropped, not in his words: %s", do, why[:80])
            continue
        if do == "replay_sentence":
            n = (int(val) - 1) if val.isdigit() and int(val) >= 1 else out["sentence"]
            if not lo <= n < hi:
                continue
            val = str(n)
        if do in ("work_on", "save_for_later") and (not val or val not in text):
            continue
        if do == "use_tool":
            val = {"words": "key", "word": "key"}.get(val.lower(), val.lower())
            if val not in ("gist", "key", "shadow", "check"):
                continue
        out["actions"].append({"do": do, "value": val, "because": why})
    for do, pat in _TALK_ASKS:
        m = re.search(pat, said, re.I)
        if m and not any(x["do"] == do for x in out["actions"]) and len(out["actions"]) < 3:
            if do == "replay_sentence" and not (lo <= (out["sentence"] if out["sentence"] >= 0 else si) < hi):
                continue
            out["actions"].append({"do": do, "value": str(out["sentence"] if out["sentence"] >= 0 else si) if do == "replay_sentence" else "",
                                   "because": m.group(0)})
    # did the tutor's own words give the paused exercise's answer? Then it is "told", not worked out.
    if sc and not any(x["do"] == "tell_answer" for x in out["actions"]):
        leak = gives_away(out["say_en"], sc.get("meaning", "")) if sc.get("meaning") else ""
        if not leak and sc["kind"] in ("sentence", "check", "gist"):
            cands = [sents[sc["home"]].get("en", "")] if sc["kind"] == "sentence" and isinstance(sc.get("home"), int) and sc["home"] >= 0 else \
                    [(sc.get("plan") or {}).get("check_a_en", "")] if sc["kind"] == "check" else []
            leak = next((c for c in cands if c and _near(out["say_en"], c)), "")
        out["gave_answer"] = bool(leak)
    if any(x["do"] == "tell_answer" for x in out["actions"]):
        out["gave_answer"] = True
    if not sim_run():
        LAST_REAL[0] = time.time()
    try:  # what he asked about, as a fact on that word's record
        asked = [x["value"] for x in out["actions"] if x["do"] == "work_on" and x["value"]]
        named = asked_piece(said, sents[a:b], "")
        if named and named not in asked:
            asked.append(named)
        if asked:
            touch(d, asked, "asked", note="in a talk", create=True)
    except Exception as e:  # noqa: BLE001
        log.info("talk touch failed: %s", e)
    log.info("talk %s", json.dumps({**({"sim": sim_run()} if sim_run() else {}), "part": d.get("part"), "open": op.get("about", ""), "said": said[:200], "say": out["say_en"][:300],
                                    "actions": [f"{x['do']}:{x['value']}" for x in out["actions"]], "done": out["done"],
                                    "has": out["has_answer"], "gave": out["gave_answer"]}, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- the simulated student
# 
# The hard part of simulating a beginner with a language model is that the model KNOWS Japanese: told to play dumb, it
# still reads 死にます. So the student never sees Japanese. Every Japanese word that reaches it (on screen, played
# aloud, quoted in the tutor's line) is replaced by a made-up code-word, the same one each time ("bri-zav"): the sound
# of a word with nothing behind it, which is what a beginner has. What the student knows is a NOTEBOOK: code-word ->
# meaning, empty at level "none", seeded with common words at "little" and "some", and grown only from what the tutor
# and the screen give it. Its replies are decoded back to Japanese before the tutor sees them.
# The student drives the real lesson page (index.html?sim=…): the tutor's picks, circles and talks run as they do for
# him. A run has its own progress (SIM_PROGRESS) and writes nothing of his. It uses the same local model, so it
# waits while he is in a lesson (LAST_REAL).
SIM_DIR = os.path.join(DATA, "sim")
SIMS = {}  # run -> {"codes": {surface: code}, "back": {code: surface}, "units": [surfaces, longest first], "notebook": {code: {...}}, "n": turns}
_JA_RUN = re.compile(r"[぀-ヿ一-鿿々〆ー]+")
_ON = ["bl", "br", "cl", "cr", "dr", "dw", "fl", "fr", "gl", "gr", "pl", "pr", "sk", "sl", "sm", "sn", "sp", "st", "sw", "tr", "tw", "v", "z", "th", "qu", "j", "f", "l", "m", "n", "p", "k", "d", "g", "h", "w", "y", "sh", "ch"]
_VO = ["a", "e", "i", "o", "u", "oo", "ee", "ai", "ou", "au", "ea"]
_CO = ["", "x", "z", "v", "rk", "lth", "mb", "sk", "ft", "nk", "g", "b", "d", "th", "sh", "rn", "lm", "", "", ""]
SIM_PERSONAS = {
    "curious": "You want to understand, not just pass. When something puzzles you, you stop and ask the tutor about it (why is it like that, how do they know) instead of guessing blindly.",
    "guesser": "You always take a guess, even a wild one, and you say your reasoning out loud in a few words.",
    "quiet": "You are shy and unsure of yourself. When you do not know, you just say that you don't know. You rarely ask questions.",
    "impatient": "You get bored quickly. After two failed tries at the same thing you ask to move on, or to just be told.",
}
_SIM_L = (" Explain simply, in English, briefly. Ask in English. Whenever you quote Japanese, write it in Japanese script "
          "(なりたかった), never in Latin letters (no romaji).")
SIM_LEARNER = {
    "none": "The learner: native English speaker, a complete beginner. Knows no Japanese words, cannot read kana or kanji, "
            "has never studied the grammar, and has not read this text before." + _SIM_L,
    "little": "The learner: native English speaker, near the start. Knows the common particles and a handful of everyday "
              "words; reads kana slowly, almost no kanji; has not read this text before." + _SIM_L,
    "some": "The learner: native English speaker, an early learner. Knows the common particles and a few hundred everyday "
            "words; reads kana, few kanji; grammar and listening weak; has not read this text before." + _SIM_L,
}
SIM_PARTICLES = {"は": "marks the topic (as for …)", "が": "marks who or what does it", "を": "marks the thing acted on", "に": "to / at / in (a place, a time, a target)",
                 "の": "of / 's (links two nouns)", "と": "and / with / marks a quote", "で": "at, with, by means of", "も": "also / too",
                 "です": "is (polite)", "ます": "polite ending of a verb", "た": "past ending of a verb", "ない": "not"}
SIM_SCHEMA = {"type": "object", "properties": {
    "thinking": S, "kind": {"type": "string", "enum": ["say", "dont_know", "skip", "tell_me", "choose"]}, "say": S,
    "notebook": arr({"code": S, "meaning": S}),
    "mood": {"type": "string", "enum": ["fine", "unsure", "confused", "frustrated", "bored"]}, "quit": {"type": "boolean"},
}, "required": ["thinking", "kind", "say", "notebook", "mood", "quit"]}
SIM_SYSTEM = """You are playing a STUDENT in a spoken one-to-one language lesson. Stay in the role. You are not an assistant
and you do not help the tutor.

You speak English. A tutor is reading a story in a foreign language with you. In everything you are shown, each word of
that language is written as a CODE-WORD with a hyphen in it, like bri-zav. A code-word is how that word sounds to you.
You have no other knowledge of that language at all. The only meanings you know are the ones in YOUR NOTEBOOK, the ones
shown on the SCREEN, and what the tutor has just told you. Never pretend to know a code-word any other way, and never
write real words of the foreign language yourself: to say a word back, use its code-word.
You can still think like a person: use the story so far, what the tutor's questions give away, which code-words repeat,
and plain common sense. A guess from those is fine. If you have nothing to go on, you have nothing to go on.

Who you are: {persona}

Each turn, decide what you would really say out loud right now.
- "thinking": one private sentence: what you make of this moment.
- "kind": what sort of turn this is.
    say       = you say something real: an answer, a guess, a question for the tutor, a reply to its question,
                a thought. Nearly every turn is this one. Just say it, in "say".
    dont_know = you have nothing at all and say only "I don't know".
    tell_me   = you give up on THIS question and say only "just tell me".
    skip      = you give up on THIS question and say only "let's move on". Never use it when you are giving an answer
                or agreeing with the tutor: that is "say".
    choose    = only when CHOICES are given: "say" is one of them, copied exactly.
- "say": your spoken words, one or two plain sentences.
- "notebook": code-words whose meaning you learned THIS turn, because the tutor or the screen told you or confirmed
  your guess: [{{"code": "bri-zav", "meaning": "to die"}}]. Nothing you only guessed.
- "mood": fine | unsure | confused | frustrated | bored. Be honest: being asked the same thing again and again with
  nothing new to go on is frustrating; a question you cannot even parse is confusing.
- "quit": true only if you have truly had enough of this lesson."""


def _sim(run: str) -> dict:
    return SIMS.setdefault(run, {"codes": {}, "back": {}, "units": [], "notebook": {}, "n": 0, "seeded": ""})


def sim_code(st: dict, surface: str) -> str:
    c = st["codes"].get(surface)
    if c:
        return c
    h = hashlib.sha1(surface.encode("utf-8")).digest()
    n = 2 if len(surface) <= 2 else 3 if len(surface) <= 5 else 4
    k = 0
    while True:
        syl = [_ON[h[(i * 3 + k) % 20] % len(_ON)] + _VO[h[(i * 3 + 1 + k) % 20] % len(_VO)] + _CO[h[(i * 3 + 2 + k) % 20] % len(_CO)] for i in range(n)]
        c = "-".join(syl)
        if c not in st["back"]:
            break
        k += 1
    st["codes"][surface], st["back"][c] = c, surface
    return c


def sim_units(st: dict, doc: dict):
    """The text's own words are kept whole (瓜実顔 is one code-word, not 瓜実 + 顔), longest first."""
    if st.get("doc") == doc.get("id"):
        return
    units, alias = set(), {}
    rows = [w for x in doc.get("sentences", []) for w in x.get("words", [])]
    rows += [k for p in (doc.get("plans") or {}).values() for k in (p.get("key") or []) + (p.get("skim") or [])]
    for w in rows:
        b, r = str(w.get("ja", "")).strip("〜~～ "), str(w.get("reading", "")).strip("〜~～ ")
        if b and _JA_RUN.fullmatch(b):
            units.add(b)
            if len(r) >= 2 and r != b and _JA_RUN.fullmatch(r):
                alias[r] = b
    for x in doc.get("sentences", []):  # every word of the text as UniDic reads it: しいて is 敷いて
        for t in (TAGGER(x.get("ja", "")) if TAGGER else []):
            r = hira(getattr(t.feature, "kana", "") or "")
            if _HAS_KANJI.search(t.surface) and len(r) >= 2:
                alias.setdefault(r, t.surface)
    st["alias"] = {r: b for r, b in alias.items() if r not in units}
    st["units"], st["doc"] = sorted(units, key=len, reverse=True), doc.get("id")


def sim_encode(st: dict, text: str) -> str:
    def run(m):
        t, out, i = m.group(0), [], 0
        al = st.get("alias") or {}
        if t in al:  # a reading on its own (played, or in brackets on a card): the word it reads
            return sim_code(st, al[t])
        while i < len(t):
            u = next((u for u in st["units"] if t.startswith(u, i)), None)
            if u:
                out.append(sim_code(st, u)); i += len(u)
                r = next((r for r, b in al.items() if b == u and t.startswith(r, i)), None)
                if r and i + len(r) == len(t):  # the card's "word + its reading" run
                    i += len(r)
                continue
            # up to the next unit: UniDic's own words
            j = min([t.find(u, i) for u in st["units"] if t.find(u, i) > i] or [len(t)])
            for w in (TAGGER(t[i:j]) if TAGGER else [t[i:j]]):
                out.append(sim_code(st, w.surface if TAGGER else w))
            i = j
        return " ".join(out)
    return _JA_RUN.sub(run, text or "")


def sim_decode(st: dict, text: str) -> str:
    out = re.sub(r"[a-z]+(?:-[a-z]+)+", lambda m: st["back"].get(m.group(0), m.group(0)), text or "")
    return re.sub(r"(?<=[぀-ヿ一-鿿]) (?=[぀-ヿ一-鿿])", "", out)


def sim_seed(st: dict, doc: dict, level: str):
    """What the student knows on day one. none: nothing. little: the small grammar words and about 1 word in 8 (the
    dictionary's common ones first). some: those and about 1 word in 3."""
    if st["seeded"] == level + ":" + str(doc.get("id")):
        return
    st["seeded"] = level + ":" + str(doc.get("id"))
    share = {"none": 0.0, "little": 0.125, "some": 0.34}.get(level, 0.0)
    if share <= 0:
        return
    for ja, en in SIM_PARTICLES.items():
        st["notebook"][sim_code(st, ja)] = {"meaning": en, "src": "knew before"}
    words = {}
    for x in doc.get("sentences", []):
        for w in x.get("words", []):
            b = str(w.get("ja", "")).strip("〜~～ ")
            if b and w.get("en") and b not in words:
                words[b] = w["en"]
    db = _dict()
    def common(w):
        try:
            r = db.execute("SELECT MAX(e.common) FROM form f JOIN entry e ON e.id=f.id WHERE f.form=?", (w,)).fetchone() if db else None
            return int((r or [0])[0] or 0)
        except Exception:  # noqa: BLE001
            return 0
    # the dictionary's "common" mark is on nearly every word here, so it cannot rank them: short words first, as a
    # rough stand-in for the basic ones (女, 夢, 見る before 瓜実顔)
    order = sorted(words, key=lambda w: (-common(w), len(w), hashlib.sha1(w.encode("utf-8")).hexdigest()))
    for w in order[:int(len(order) * share)]:
        st["notebook"][sim_code(st, w)] = {"meaning": words[w][:60], "src": "knew before"}


def sim_answer(d: dict) -> dict:
    """What the simulated student says now. d: sim (run), persona, level, text_id, tutor [lines since its last answer],
    played [Japanese it just heard], screen (the working panel's text), choices [..] or null, skim [{ja, en}] (the
    glosses the page shows). -> kind, text (Japanese put back), raw, mood, thinking, quit, added, notebook_n."""
    run = sim_run() or "r0"
    if time.time() - LAST_REAL[0] < 180:
        return {"busy": True, "error": "the real learner is in a lesson; the simulation waits"}
    st = _sim(run)
    doc = load_json(text_path(d.get("text_id", "")), None) if d.get("text_id") else None
    if doc:
        sim_units(st, doc)
        sim_seed(st, doc, str(d.get("level", "none")))
    for k in d.get("skim") or []:  # glosses on screen: his to read
        b = str(k.get("ja", "")).strip("〜~～ ")
        if b and k.get("en"):
            st["notebook"].setdefault(sim_code(st, b), {"meaning": str(k["en"])[:60], "src": "gloss on screen"})
    tutor = [sim_encode(st, str(x))[:500] for x in (d.get("tutor") or [])][-6:]
    played = [sim_encode(st, str(x))[:300] for x in (d.get("played") or [])][-6:]
    screen = sim_encode(st, str(d.get("screen", "")))[-900:]
    seen = " ".join(tutor + played + [screen])
    near = {c: v for c, v in st["notebook"].items() if c in seen}
    rest = {c: v for c, v in st["notebook"].items() if c not in near}
    nb = "\n".join(f"  {c} = {v['meaning']}" for c, v in list(near.items())[:40]) or "  (nothing that appears here)"
    choices = [str(x) for x in (d.get("choices") or [])][:6]
    hist = st.setdefault("hist", [])[-6:]
    user = (f"YOUR NOTEBOOK (the code-words in front of you that you know; you know {len(rest)} others that are not here now):\n{nb}\n\n"
            + ("EARLIER IN THIS LESSON (most recent last):\n" + "\n".join(hist) + "\n\n" if hist else "")
            + (f"YOU JUST HEARD (played aloud, as it sounds to you):\n  " + "\n  ".join(played) + "\n\n" if played else "")
            + f"ON THE SCREEN:\n{screen or '(nothing)'}\n\n"
            + "THE TUTOR JUST SAID:\n  " + ("\n  ".join(tutor) or "(nothing new: it is waiting for you)")
            + (f"\n\nCHOICES (buttons; pick one): {' | '.join(choices)}" if choices else "")
            + f"\n\nThis is your turn number {st['n'] + 1} in the lesson.")
    persona = SIM_PERSONAS.get(str(d.get("persona", "")), SIM_PERSONAS["curious"])
    try:
        j = llm(SIM_SYSTEM.format(persona=persona), user, SIM_SCHEMA, temperature=0.7)
    except Exception as e:  # noqa: BLE001
        log.info("sim: the student model failed: %s", e)
        return {"error": str(e)}
    st["n"] += 1
    kind, say = str(j.get("kind", "answer")), str(j.get("say", "")).strip()[:400]
    if choices:
        pick = next((c for c in choices if c.lower() == say.lower()), None) or next((c for c in choices if c.lower() in say.lower() or say.lower() in c.lower()), choices[0])
        kind, say = "choose", pick
    elif kind == "choose":
        kind = "say"
    # a turn with real words in it is something said, whatever label the model put on it: the page then reads it the way
    # it reads the learner (2026-12-08 first run: full sentence meanings went out as "move on" and were never judged)
    if kind in ("skip", "tell_me", "dont_know") and len(say.split()) > 7 and not re.match(r"(?i)\W*(i (really )?(don'?t|do not) know|no idea|let'?s (just )?(move on|skip)|(can|could) (we|you) (just )?(move on|skip|tell me)|(please )?just tell me)", say):
        kind = "say"
    added = []
    for x in (j.get("notebook") or [])[:6]:
        c, m = str(x.get("code", "")).strip().lower(), str(x.get("meaning", "")).strip()[:60]
        if c in st["back"] and m and c not in st["notebook"]:
            st["notebook"][c] = {"meaning": m, "src": f"turn {st['n']}"}
            added.append({"ja": st["back"][c], "code": c, "meaning": m})
    text = sim_decode(st, say)
    st["hist"] = (st.get("hist", []) + [f"  tutor: {' / '.join(tutor)[:260]}\n  you ({kind}): {say[:200]}"])[-8:]
    out = {"kind": kind, "text": text, "raw": say, "mood": j.get("mood", "fine"), "thinking": str(j.get("thinking", ""))[:300],
           "quit": bool(j.get("quit")) and st["n"] >= 6, "added": added, "notebook_n": len(st["notebook"]),
           "saw": {"tutor": tutor, "played": played}}
    log.info("sim %s", json.dumps({"sim": run, "n": st["n"], "kind": kind, "say": text[:200], "mood": out["mood"], "added": [a["ja"] for a in added]}, ensure_ascii=False))
    return out


def sim_summary(events: list) -> dict:
    """Plain counts from a run's events, for the report. No model."""
    stu = [e for e in events if e.get("who") == "you"]
    tut = [e for e in events if e.get("who") == "tutor"]
    ev = [str(e.get("text", "")) for e in events if e.get("who") == "event"]
    moods, kinds = {}, {}
    for e in stu:
        s_ = e.get("sim") or {}
        moods[s_.get("mood", "?")] = moods.get(s_.get("mood", "?"), 0) + 1
        kinds[s_.get("kind", "?")] = kinds.get(s_.get("kind", "?"), 0) + 1
    # exercises: from "step" entries to the next one; how each ended
    ex, cur = [], None
    for e in events:
        if e.get("who") == "step":
            cur = {"about": str(e.get("text", ""))[:80], "turns": 0, "end": "", "talks": 0, "moods": []}
            ex.append(cur)
        elif cur is not None:
            t = str(e.get("text", ""))
            if e.get("who") == "you":
                cur["turns"] += 1
                cur["moods"].append((e.get("sim") or {}).get("mood", "?"))
            elif e.get("who") == "event":
                if t.startswith("✓ got it"):
                    cur["end"] = "got it"
                elif t in ("told", "moved on (comes back later)", "no answer", "tutor model didn't answer", "not this time: full circle next", "paused"):
                    cur["end"] = t
                elif t.startswith("💬"):
                    cur["talks"] += 1
    # the tutor saying the same thing again
    lines = [re.sub(r"\W+", " ", str(e.get("text", "")).lower()).strip() for e in tut]
    repeats = sum(1 for i, x in enumerate(lines) if len(x) > 25 and any(difflib.SequenceMatcher(None, x, y).ratio() > 0.85 for y in lines[max(0, i - 6):i]))
    ends = {}
    ex = [x for x in ex if x["turns"] or x["end"]]
    for x in ex:
        ends[x["end"] or "(left open)"] = ends.get(x["end"] or "(left open)", 0) + 1
    learned = [a for e in stu for a in ((e.get("sim") or {}).get("added") or [])]
    return {"student_turns": len(stu), "tutor_lines": len(tut), "moods": moods, "kinds": kinds, "exercises": ex, "ends": ends,
            "tutor_repeats": repeats, "learned": learned, "changes": [x for x in ev if x.startswith("the tutor changed")],
            "talks": sum(1 for x in ev if x.startswith("💬"))}


def sim_save(d: dict) -> dict:
    run = sim_run() or re.sub(r"[^\w-]", "", str(d.get("run", ""))) or "r0"
    os.makedirs(SIM_DIR, exist_ok=True)
    st = SIMS.get(run, {})
    events = [e for e in (d.get("events") or []) if isinstance(e, dict)][:4000]
    out = {"run": run, "at": time.strftime("%Y-%m-%d %H:%M"), "meta": d.get("meta") or {}, "summary": sim_summary(events),
           "notebook": [{"ja": st.get("back", {}).get(c, "?"), "code": c, **v} for c, v in (st.get("notebook") or {}).items()],
           "events": events}
    path = os.path.join(SIM_DIR, run + ".json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    log.info("sim saved %s (%d events)", run, len(events))
    return {"ok": True, "run": run, "summary": out["summary"]}


def sim_runs(d: dict) -> dict:
    """The saved runs (newest first), or one run in full when "run" is given."""
    one = re.sub(r"[^\w-]", "", str(d.get("run", "")))
    if one:
        j = load_json(os.path.join(SIM_DIR, one + ".json"), {"error": "no such run"})
        if j.get("events"):
            j["summary"] = sim_summary(j["events"])
        return j
    rows = []
    for f in sorted(os.listdir(SIM_DIR) if os.path.isdir(SIM_DIR) else [], reverse=True)[:80]:
        if f.endswith(".json"):
            j = load_json(os.path.join(SIM_DIR, f), None)
            if j:
                j["summary"] = sim_summary(j.get("events") or [])
                rows.append({"run": j["run"], "at": j.get("at"), "meta": j.get("meta"), "summary": {k: v for k, v in j["summary"].items() if k != "exercises"},
                             "exercises": len(j["summary"].get("exercises", []))})
    rows.sort(key=lambda r: r.get("at") or "", reverse=True)
    texts = []
    try:
        for f in os.listdir(os.path.dirname(text_path("x"))):
            if f.endswith(".json"):
                t = load_json(os.path.join(os.path.dirname(text_path("x")), f), None)
                if t and t.get("sentences"):
                    texts.append({"id": t.get("id", f[:-5]), "title": t.get("title", f[:-5]), "sentences": len(t["sentences"])})
    except Exception:  # noqa: BLE001
        pass
    return {"runs": rows, "texts": texts, "personas": SIM_PERSONAS, "busy": time.time() - LAST_REAL[0] < 180}


def log_events(d: dict) -> dict:
    """Events the page scores itself: shadowing, reading checks, review self-ratings."""
    if eased_on(d):  # #188: kept apart from normal rows in every measure
        d["events"] = [dict(e, eased=True) for e in d.get("events", []) if isinstance(e, dict)]
    ledger_add(d, d.get("events", []))  # the record over time: every event, as sent
    with lock:
        p = progress()
        for e in d.get("events", []):
            if e.get("kind") in ("word", "grammar"):
                other = "grammar" if e["kind"] == "word" else "word"  # one item, whichever way it was filed first
                if item_key(e["kind"], e.get("ja", "")) not in p["items"] and item_key(other, e.get("ja", "")) in p["items"]:
                    e = dict(e, kind=other)
                record(p, e["kind"], e.get("ja", ""), bool(e.get("ok")), d.get("text_id", ""),
                       reading=e.get("reading", ""), en=e.get("en", ""),
                       first=e.get("unaided") if "unaided" in e else None, sides=e.get("sides"), more=e)
                it = p["items"].get(item_key(e["kind"], e.get("ja", "")))
                if it is not None:
                    side_update(it, e.get("sides") or {})
                    ladder_update(it, bool(e.get("ok")), bool(e.get("unaided", e.get("ok"))), bool(e.get("used_ladder")),
                                  str(e.get("ladder") or ""))
                    sd = e.get("sides") or {}
                    if e.get("via") == "review" and sd.get("say") is False:  # #171: back as a say-back only
                        it["say_again"] = (today() + dt.timedelta(days=1)).isoformat()
                    elif sd.get("say") is True:
                        it.pop("say_again", None)
                    slow_lane_update(it, bool(e.get("ok")))  # #171
            elif e.get("kind") == "say_back":  # #171: the review's say-only turn; the meaning is not asked, so not scheduled
                it = p["items"].get(str(e.get("key") or ""))
                if it is not None and isinstance(e.get("ok"), bool):
                    side_update(it, {"say": e["ok"]})
                    if e["ok"]:
                        it.pop("say_again", None)
                    else:
                        it["say_again"] = (today() + dt.timedelta(days=1)).isoformat()
            elif e.get("kind") == "heard" and isinstance(e.get("sentence"), int) and d.get("text_id"):
                hdoc = load_json(text_path(d["text_id"]), None)
                for w in sentence_items(p, hdoc, e["sentence"]) if hdoc else []:
                    touch_add(p, w, "heard", d["text_id"])
            elif e.get("kind") == "remark":  # something he said about the teaching, outside an answer
                txt = str(e.get("text", "")).strip()[:300]
                if txt:
                    p.setdefault("remarks", []).append({"at": time.strftime("%Y-%m-%d %H:%M"), "text": txt,
                                                        "during": str(e.get("during", ""))[:80], "part": e.get("part", "")})
                    p["remarks"] = p["remarks"][-30:]
                    log.info("remark %s", json.dumps({"during": e.get("during"), "text": txt}, ensure_ascii=False))
            elif e.get("kind") == "step_done" and d.get("text_id") and e.get("part"):  # returning to a part (below)
                t = p["texts"].setdefault(d["text_id"], {"title": "", "sessions": 0, "last": "", "shadow": {}})
                try:  # the ✓ goes on each sentence the tool was used on, not on the part (see sent_marks)
                    a, b = (int(x) for x in str(e["part"]).split("-"))
                except ValueError:
                    a = b = 0
                mark = {"at": time.strftime("%Y-%m-%dT%H:%M"), "said": str(e.get("said", ""))[:300]}
                for i in range(a, min(b, a + 400)):
                    t.setdefault("sent", {}).setdefault(str(i), {})[str(e.get("step", ""))[:12]] = mark
            elif e.get("kind") == "part_done" and d.get("text_id"):
                t = p["texts"].setdefault(d["text_id"], {"title": "", "sessions": 0, "last": "", "shadow": {}})
                t["done_upto"] = max(int(t.get("done_upto", 0)), int(e.get("end", 0)))
            elif e.get("kind") == "circle":  # the tutor's notebook: which moves got somewhere, and how it ended
                tm = p.setdefault("teach_moves", {})
                for m, okay in e.get("moves", []):
                    if m in MOVES:
                        tm.setdefault(m, [0, 0])[0 if okay else 1] += 1
                p.setdefault("teach_notes", []).append({
                    "at": time.strftime("%Y-%m-%d %H:%M"), "text": d.get("text_id", ""), "part": e.get("part", ""),
                    "about": str(e.get("about", ""))[:80], "turns": int(e.get("turns", 0)),
                    "outcome": str(e.get("outcome", ""))[:20], "note": str(e.get("note", ""))[:200]})
                p["teach_notes"] = p["teach_notes"][-80:]
            elif e.get("kind") == "part_check":  # bite size follows how the part checks go
                pass  # the part size is his setting now (Short / Medium / Long), it no longer follows the Check results
            elif e.get("kind") == "shadow" and d.get("text_id"):
                t = p["texts"].setdefault(d["text_id"], {"title": "", "sessions": 0, "last": "", "shadow": {}})
                k = str(e.get("sentence"))
                t.setdefault("shadow", {})[k] = max(t["shadow"].get(k, 0), int(e.get("score", 0)))
        save_json(PROGRESS, p)
    return {"ok": True}


def end_session(d: dict) -> dict:
    doc = load_json(text_path(d["text_id"]), None)
    if not doc:
        raise KeyError(d["text_id"])
    stats = d.get("stats", {})
    p = progress()
    note = ""
    try:
        j = llm(PLAN_SYSTEM + persona(d, doc), f"TEXT: {doc['title']}\n{doc['text'][:1500]}{text_note(doc)}\n\nTHIS SESSION: {json.dumps(stats, ensure_ascii=False)}"
                f"\n\nHISTORY:\n{history_brief(p) or '(first session)'}", PLAN_SCHEMA, temperature=0.3)
        note = str(j.get("note", "")).strip()
    except Exception as e:  # noqa: BLE001
        log.warning("plan note failed: %s", e)
    with lock:
        p = progress()
        t = p["texts"].setdefault(doc["id"], {"title": doc["title"], "sessions": 0, "last": "", "shadow": {}})
        t["title"] = doc["title"]
        t["sessions"] = t.get("sessions", 0) + 1
        t["last"] = dt.datetime.now().isoformat(timespec="seconds")
        if note:
            p["next_plan"] = note
        p["updated"] = t["last"]
        save_json(PROGRESS, p)
    with open(SESSIONS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": t["last"], "text_id": doc["id"], "title": doc["title"], "stats": stats, "note": note},
                           ensure_ascii=False) + "\n")
    return {"note": note}


_TEXT_INFO: dict = {}  # tid -> (mtime, info): the library reads every text, so keep what it needs until the file changes
_VERSION = re.compile(r"^(.*?)\s*[（(]([^（）()]{1,12})[）)]\s*$")  # "夢十夜 第一夜（原文）" -> work 夢十夜 第一夜, version 原文


def text_info(tid: str) -> dict:
    path = text_path(tid)
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return {}
    hit = _TEXT_INFO.get(tid)
    if hit and hit[0] == mt:
        return hit[1]
    doc = load_json(path, {})
    title = doc.get("title", "")
    m = _VERSION.match(title)
    info = {"title": title, "n": len(doc.get("sentences", [])), "created": doc.get("created", ""),
            "note": doc.get("note", ""), "audio": bool(doc.get("audio")),
            "book": os.path.isfile(os.path.join(BOOKS, tid, "book.json")),
            "work": m.group(1) if m else title, "version": m.group(2) if m else ""}
    _TEXT_INFO[tid] = (mt, info)
    return info


def set_text_note(d: dict) -> dict:
    """Home's ✎ on a text: the learner's own note, read by every prompt about that text (see text_note)."""
    with lock:
        doc = load_json(text_path(d["text_id"]), None)
        if not doc:
            raise KeyError(d["text_id"])
        doc["note"] = str(d.get("note", "")).strip()[:800]
        save_json(text_path(d["text_id"]), doc)
    log.info("text note %s: %s", d["text_id"], doc["note"][:120])
    return {"ok": True, "note": doc["note"]}


def state() -> dict:
    """Home's data. Each text carries how far he got (done = first sentence not yet taught) and its work and version,
    so Home can group the versions of one story and set finished texts aside as the library grows."""
    p = progress()
    texts = []
    seen = set(p.get("texts", {}))
    for fn in os.listdir(TEXTS):  # texts pasted but never studied also show up
        if fn.endswith(".json"):
            seen.add(fn[:-5])
    for tid in seen:
        info = text_info(tid)
        if not info:
            continue
        t = p.get("texts", {}).get(tid, {})
        try:  # last studied: the lesson history is written as he goes; a session's "last" only on Finish
            hist = dt.datetime.fromtimestamp(os.path.getmtime(os.path.join(HISTORY, tid + ".jsonl"))).isoformat(timespec="seconds")
        except OSError:
            hist = ""
        texts.append({"id": tid, **info, "title": info["title"] or t.get("title", ""), "sessions": t.get("sessions", 0),
                      "last": max(t.get("last", ""), hist, info["created"]), "done": int(t.get("done_upto", 0))})
    texts.sort(key=lambda t: t["last"], reverse=True)
    items = p["items"].values()
    return {"due": due_items(p), "weak": weak_items(p, 10), "next_plan": p.get("next_plan", ""), "texts": texts,
            "counts": {"items": len(p["items"]), "learned": sum(1 for i in items if i["streak"] >= 3),
                       "sessions": sum(t.get("sessions", 0) for t in p.get("texts", {}).values())}}


# ---------------------------------------------------------------- "Where am I": a baseline outside the texts (PATCHES #75)
# His record covered 49 words of one literary passage he had studied
# before: it said nothing about the rest of his Japanese. This is a short sitting (about 12 minutes) of spoken
# sentences he has not studied: heard once or twice, he says what it means, nothing is taught and no verdict is shown.
# When the ear misses, the same sentence is shown written and asked once more, so "did not hear it" and "does not know
# it" come apart.
#   content/<lang>/baseline.json   the sentences, in six bands, each with the points an answer must carry and a tag
#                                  for what each point tests. Program content, per language.
#   data/learners/<user>/<lang>/baseline.jsonl   one line per sitting: every sentence asked, what he said, which
#                                  points his words carried, seconds. Facts; the bands and tags are read from them later.
# The band of the next sentence follows the last answer by ear (got: one up, missed: one down), so a sitting settles
# around the band where he gets about half. Sentences he has had before are used last.
BASE_N = 24            # at most this many sentences in a sitting (the page also stops at 12 minutes)
BASE_START = 2
BASE_SCHEMA = {"type": "object", "properties": {"points": {"type": "array", "items": {"type": "object", "properties": {
    "n": {"type": "integer"}, "quote": {"type": "string"}, "carried": {"type": "boolean"}}, "required": ["n", "quote", "carried"]}}},
    "required": ["points"]}
# The first real sitting (2026-12-09): asked only for the numbers of the covered points, the model was too kind on
# think-aloud answers (5 of 8 of his real answers over-marked: "also" passed as "already", "busy tomorrow" as "was busy
# yesterday"). It now has to quote his English words for each point; no quote, no mark.
BASE_SYSTEM = ("You check what a learner of Japanese understood. You get one Japanese sentence, its meaning, a numbered list of "
               "points, and what the learner said it means. The learner speaks English and thinks aloud: they repeat the Japanese "
               "back in letters ('ban gohan', 'nomitai'), try several guesses, and say what they are unsure of. For EACH point, "
               "copy into \"quote\" the learner's own ENGLISH words that express that point, taken from the guess they settle on "
               "last; if there are none, leave quote empty. Then set carried: true only if the quote really means the point.\n"
               "Rules. A Japanese word repeated back is not a quote. The answer comes from English speech recognition: a Japanese name "
               "that the MEANING itself uses (rakugo, yose, Edo, combo) can arrive as English words that sound like it (rock you go, "
               "Rocky go, Jose, Ado, commas); count it as that word. Any English wording counts when the meaning is the same "
               "('gotta head home' = 'have to' + 'go home'). Close is not the same: 'also' is not 'already'; 'again' is not 'not "
               "yet'; 'tomorrow' is not 'yesterday'; 'won't' is not 'can't'; 'want to' is not 'have done'; 'do it' is not 'say "
               "it'; a present or future ('I'm busy') is not a past ('was busy'); a question ('did you sleep?') is not a "
               "statement that someone could not. If the learner says they do not know a part, that part is not carried. Judge "
               "each point on its own: one point can be carried while the rest of the answer is wrong.")
_BANK = {}


def base_bank(lang: str = "ja") -> list:
    if lang not in _BANK:
        _BANK[lang] = (load_json(os.path.join(HERE, "content", lang, "baseline.json"), {}) or {}).get("sentences", [])
    return _BANK[lang]


def base_path(d: dict = None) -> str:
    user, lang = learner(d)
    return os.path.join(LEARNERS, user, lang, "baseline.jsonl")


def base_sittings(d: dict = None) -> list:
    out = []
    try:
        with open(base_path(d), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return out


def base_next(d: dict) -> dict:
    """d: done [{id, ear}] this sitting -> {id, ja, band, n, of} or {done: true}. The meaning is not sent."""
    bank = base_bank(learner(d)[1])
    done = [x for x in d.get("done") or [] if isinstance(x, dict)]
    if not bank or len(done) >= BASE_N:
        return {"done": True}
    byid = {s["id"]: s for s in bank}
    band = BASE_START
    if done:
        last = done[-1]
        band = byid.get(last.get("id"), {}).get("band", BASE_START) + {"got": 1, "missed": -1}.get(last.get("ear"), 0)
    top = max(s["band"] for s in bank)
    band = max(1, min(top, band))
    used_now = {x.get("id") for x in done}
    seen = {}
    for k, sit in enumerate(base_sittings(d)):
        for r in sit.get("rows", []):
            seen[r.get("id")] = k
    for b in sorted(range(1, top + 1), key=lambda b: (abs(b - band), b)):  # this band, else the nearest with one left
        pool = [s for s in bank if s["band"] == b and s["id"] not in used_now]
        if pool:
            pool.sort(key=lambda s: (seen.get(s["id"], -1), random.random()))  # never had first, then longest ago
            s = pool[0]
            ruby = "".join(f"<ruby>{t['s']}<rt>{t['r']}</rt></ruby>" if t.get("r") and KANJI.search(t["s"]) else t["s"]
                           for t in tokens(s["ja"])) if TAGGER else s["ja"]
            return {"id": s["id"], "ja": s["ja"], "ruby": ruby, "band": s["band"], "n": len(done) + 1, "of": BASE_N, "had_before": s["id"] in seen,
                    "trap": bool(re.search(r"again|once more|one more time|say (it|that)|slow", s["en"], re.I))}
    return {"done": True}


def base_judge(d: dict) -> dict:
    """d: id, answer (his words; "" = nothing) -> {covered: [point numbers from 0], verdict: got / partly / missed}."""
    s = base_sentence(str(d.get("id", "")), learner(d)[1])
    if not s:
        return {"error": "no such sentence"}
    ans = str(d.get("answer") or "").strip()[:400]
    covered, quotes = [], {}
    if ans:
        pts = "\n".join(f"{i + 1}. {p['en']}" for i, p in enumerate(s["points"]))
        try:
            j = llm(BASE_SYSTEM, f"SENTENCE: {s['ja']}\nMEANING: {s['en']}\nPOINTS:\n{pts}\n\nTHE LEARNER SAID: {ans}", BASE_SCHEMA, temperature=0.1)
            covered = sorted({p["n"] - 1 for p in j.get("points", []) if isinstance(p, dict) and isinstance(p.get("n"), int)
                              and 1 <= p["n"] <= len(s["points"]) and p.get("carried") and str(p.get("quote", "")).strip()})
            quotes = {p["n"] - 1: str(p.get("quote", ""))[:80] for p in j.get("points", []) if isinstance(p, dict) and isinstance(p.get("n"), int)}
        except Exception as e:  # noqa: BLE001
            log.info("base_judge failed: %s", e)
            return {"error": "the judge did not answer"}
    verdict = "got" if len(covered) == len(s["points"]) else "partly" if covered else "missed"
    if not sim_run() and not d.get("dry"):
        LAST_REAL[0] = time.time()
    log.info("base %s", json.dumps({"id": s["id"], "mode": d.get("mode"), "said": ans[:120], "covered": covered, "quotes": quotes, "verdict": verdict}, ensure_ascii=False))
    return {"covered": covered, "verdict": verdict}


def base_save(d: dict) -> dict:
    """One sitting, appended. d: rows [{id, band, ear: {said, covered, verdict, seconds, plays}, eye: {...} or null}],
    started, seconds, dry (a test: nothing is written)."""
    rows = [r for r in d.get("rows") or [] if isinstance(r, dict) and r.get("id")][:BASE_N + 4]
    if not rows or d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    sit = {"at": dt.datetime.now().isoformat(timespec="seconds"), "started": str(d.get("started", ""))[:25],
           "seconds": int(d.get("seconds") or 0), "model": MODEL, "rows": rows}
    fn = base_path(d)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with lock:
        with open(fn, "a", encoding="utf-8") as f:
            f.write(json.dumps(sit, ensure_ascii=False) + "\n")
    log.info("base saved %s rows", len(rows))
    return {"ok": True, "saved": True}


def base_read(rows: list, bank: list) -> dict:
    """Counts over one sitting's rows, for the page. Facts per band and per tag; 'settled' is the mean band of the
    last half of the sitting (where the staircase ended up), which is a reading and is labelled so on the page."""
    byid = {s["id"]: s for s in bank}
    bands, tags = {}, {}
    for r in rows:
        s = byid.get(r.get("id"))
        if not s:
            continue
        b = bands.setdefault(s["band"], {"asked": 0, "ear_got": 0, "ear_partly": 0, "eye_got": 0, "eye_asked": 0})
        ear, eye = r.get("ear") or {}, r.get("eye") or None
        if r.get("hand"):  # read again by hand from the log (2026-12-09: the page had dropped answers); the tool's own marks stay in the row
            h, n = r["hand"], len(s["points"])
            v = lambda c: "got" if len(c) == n else "partly" if c else "missed"  # noqa: E731
            ear = {**ear, "covered": h.get("ear", []), "verdict": v(h.get("ear", []))}
            eye = {**(eye or {}), "covered": h["eye"], "verdict": v(h["eye"])} if h.get("eye") is not None else None
        b["asked"] += 1
        b["ear_got"] += ear.get("verdict") == "got"
        b["ear_partly"] += ear.get("verdict") == "partly"
        if eye:
            b["eye_asked"] += 1
            b["eye_got"] += eye.get("verdict") == "got"
        for i, p in enumerate(s["points"]):
            t = tags.setdefault(p["tag"], {"asked": 0, "ear": 0, "eye_only": 0, "neither": 0})
            t["asked"] += 1
            if i in (ear.get("covered") or []):
                t["ear"] += 1
            elif eye and i in (eye.get("covered") or []):
                t["eye_only"] += 1
            else:
                t["neither"] += 1
    tail = [byid[r["id"]]["band"] for r in rows if r.get("id") in byid][len(rows) // 2:]
    return {"bands": bands, "tags": tags, "settled": round(sum(tail) / len(tail), 1) if tail else 0}


def base_view(d: dict = None) -> dict:
    bank = base_bank(learner(d)[1])
    byid = {s["id"]: s for s in bank}
    sits = base_sittings(d)
    for sit in sits:
        sit["read"] = base_read(sit.get("rows", []), bank)
        for r in sit.get("rows", []):
            s = byid.get(r.get("id")) or {}
            r.update(ja=s.get("ja", ""), en=s.get("en", ""), points=s.get("points", []))
            if r.get("hand"):  # show the hand reading; what the tool had first is kept beside it
                n = len(r["points"])
                v = lambda c: "got" if len(c) == n else "partly" if c else "missed"  # noqa: E731
                for side in ("ear", "eye"):
                    c = r["hand"].get(side)
                    if c is not None and r.get(side):
                        r[side] = {**r[side], "tool_verdict": r[side].get("verdict"), "covered": c, "verdict": v(c)}
    return {"sittings": sits, "bank": len(bank), "bands": sorted({s["band"] for s in bank}),
            "band_names": {"1": "first polite phrases", "2": "polite everyday", "3": "casual plain speech", "4": "joined-up sentences",
                           "5": "done-to, made-to, seems, must", "6": "fast everyday speech"}}


# ---------------------------------------------------------------- drills: the attack on what a sitting showed (PATCHES #77)
# then "Yes, build it".
# A drill is one form or a handful of words: told plainly once with a model sentence, then asked by ear in new
# sentences made of words he already has. A miss is shown written with its meaning at once, and the sentence comes
# back after the others (he drills a failing link in a mass: user_owner_learning). Nothing here is hidden from him.
#   content/<lang>/drills.json                    the drills (program content)
#   data/learners/<user>/<lang>/focus.json        which drills are his now, in order, and why: written after reading a
#                                                 sitting. This file is the "attack" step of the loop, kept as data.
#   data/learners/<user>/<lang>/drills.jsonl      one line per drill run: every try, his words, the marks, seconds.
_DRILLS = {}


def drill_bank(lang: str = "ja") -> list:
    fn = os.path.join(HERE, "content", lang, "drills.json")
    try:
        mt = os.path.getmtime(fn)
    except OSError:
        mt = 0
    if _DRILLS.get(lang, (None,))[0] != mt:  # re-read when the file changes: content edits need no restart
        ds = (load_json(fn, {}) or {}).get("drills", [])
        for d in ds:  # each card is also asked alone by ear, before the sentences (#82)
            d["words"] = [{"id": f"{d['id']}-w{n + 1}", "ja": c["ja"], "en": c["en"], "word": True, "points": [{"en": c["en"]}],
                           **({"say": c["say"]} if c.get("say") else {})} for n, c in enumerate(d.get("cards", []))]
        _DRILLS[lang] = (mt, ds)
    return _DRILLS[lang][1]


def _ruby(ja: str) -> str:
    # the everyday reading, as the drills tell it: the tagger gives 明日 as あす and 日本 as にっぽん
    say = {"明日": "あした", "日本": "にほん", "言う": "いう", "私": "わたし"}
    whole = {"夢十夜": "ゆめじゅうや"}  # a title the tagger cuts into ゆめ・じゅう・よる
    for w, r in whole.items():
        if w in ja:
            return f"<ruby>{w}<rt>{r}</rt></ruby>".join(_ruby(p) for p in ja.split(w))
    if not TAGGER:
        return ja
    ts = tokens(ja)
    out = []
    for i, t in enumerate(ts):
        r = say.get(t["s"], t["r"])
        if t["s"] == "何" and i + 1 < len(ts) and ts[i + 1]["s"] in ("を", "が", "も", "に", "か"):
            r = "なに"  # the tagger gives なん before を and が (2026-12-11, talk prompts): 何を is なにを
        out.append(f"<ruby>{t['s']}<rt>{r}</rt></ruby>" if t.get("r") and KANJI.search(t["s"]) else t["s"])
    return "".join(out)


def base_sentence(sid: str, lang: str):
    """A sentence to judge, by id: from the baseline bank or from a drill."""
    s = next((x for x in base_bank(lang) if x["id"] == sid), None)
    if s:
        return s
    m = re.match(r"x_([\w-]+?)_(\d+)_(\d+)_\d+_\d+$", sid)  # a sentence of a set made from a text
    if m:
        tset = text_drill_set(f"{m.group(1)}_{m.group(2)}-{m.group(3)}") or {}
        return next((it for d in tset.get("drills", []) for it in d["items"] if it["id"] == sid), None)
    return next((it for d in drill_bank(lang) for it in d["items"] + d.get("words", []) if it["id"] == sid), None)


def drill_runs(d: dict = None) -> list:
    user, lang = learner(d)
    out = []
    try:
        with open(os.path.join(LEARNERS, user, lang, "drills.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return out


def drill_plan(d: dict = None) -> dict:
    """His drills in order, each with why it is his, its sentences, and how earlier runs went."""
    user, lang = learner(d)
    tset = text_drill_set(str(d.get("set", "")), d) if d and d.get("set") else None
    bank = {x["id"]: x for x in (tset["drills"] if tset else drill_bank(lang))}
    focus = {} if tset else load_json(os.path.join(LEARNERS, user, lang, "focus.json"), {}) or {}
    order = [(f.get("id"), f.get("why", "")) for f in focus.get("drills", []) if f.get("id") in bank]
    order += [(k, "") for k in bank if k not in {i for i, _ in order}]
    runs = drill_runs(d)
    out = []
    for did, why in order:
        x = bank[did]
        past = []
        for r in runs:
            if r.get("drill") == did:
                firsts = [t for t in r.get("rows", []) if t.get("try") == 1]
                firsts = [t for t in firsts if t.get("hand") != "no answer"]  # a try the page spoiled is not a try
                past.append({"at": r.get("at", ""), "mode": r.get("mode", "hear"), "first_right": sum(1 for t in firsts if t.get("mine", t.get("hand", t.get("verdict"))) == "got"), "of": len(firsts)})
        out.append({"id": did, "title": x["title"], "tell": x["tell"], "why": why, "past": past, "kind": x.get("kind", ""),
                    "model": {**x["model"], "ruby": _ruby(x["model"]["ja"])},
                    "cards": [{**c, "ruby": _ruby(c["ja"])} for c in x.get("cards", [])],
                    "words": [{**it, "ruby": _ruby(it["ja"])} for it in x.get("words", [])],
                    "items": [{**it, "ruby": _ruby(it["ja"])} for it in x["items"]]})
    return {"drills": out, "focus_from": focus.get("by", ""), "focus_at": focus.get("at", ""),
            "set": {k: tset[k] for k in ("id", "title", "start", "end", "made", "about")} if tset else None}


def drill_save(d: dict) -> dict:
    rows = [r for r in d.get("rows") or [] if isinstance(r, dict) and r.get("item")][:80]
    if not rows or d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    user, lang = learner(d)
    fn = os.path.join(LEARNERS, user, lang, "drills.jsonl")
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    run = {"at": dt.datetime.now().isoformat(timespec="seconds"), "drill": str(d.get("drill", ""))[:60],
           "mode": d.get("mode") if d.get("mode") in ("say", "repeat") else "hear", "seconds": int(d.get("seconds") or 0), "model": MODEL, "rows": rows}
    run.update(eased_tag(d))  # #188
    with lock:
        with open(fn, "a", encoding="utf-8") as f:
            f.write(json.dumps(run, ensure_ascii=False) + chr(10))
    log.info("drill saved %s %s tries", run["drill"], len(rows))
    return {"ok": True, "saved": True}


# ---------------------------------------------------------------- kanji panel (PATCHES #84)
# with screenshots of a
# kanji dictionary app. From files only, no model: KANJIDIC2 (meanings, readings, grade, strokes), KanjiVG (stroke
# order, components), the Tanaka corpus (sentences), JMdict (words), and his own record. data/dict/kanji.sqlite is
# built by tools/build_kanji.py. The paid dictionary's written history of each form is not in any free file.
KANJI_DB = os.path.join(DATA, "dict", "kanji.sqlite")
_kanji_local = threading.local()


def _kanji_db():
    if not os.path.exists(KANJI_DB):
        return None
    c = getattr(_kanji_local, "c", None)
    if c is None:
        c = _kanji_local.c = sqlite3.connect(f"file:{KANJI_DB}?mode=ro", uri=True)
    return c


def lookups_path(d: dict = None, dry: bool = False) -> str:
    return os.path.join(LEARNERS, *learner(d), "lookups.dry.jsonl" if dry else "lookups.jsonl")


def kanji_seen(d: dict) -> dict:
    """#153 (Tutor chat request 12): a kanji he looked up (the hover card or the full panel), with where he was. Recorded
    only; nothing is shown. A cleared story mark can be reading or a lookup: this tells them apart."""
    c = str(d.get("c") or "")[:2]
    if not c:
        return {"ok": False}
    dry = bool(d.get("dry")) or sim_run()
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "c": c, "kind": "panel" if d.get("kind") == "panel" else "card",
           "block": str(d.get("block") or "")[:12], "where": str(d.get("where") or "")[:60]}
    if d.get("plan"):
        row["plan"], row["step"] = str(d["plan"])[:20], d.get("step")
    fn = lookups_path(d, dry)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with lock, open(fn, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + chr(10))
    return {"ok": True}


def kanji_info(d: dict) -> dict:
    ch = str(d.get("c", ""))[:1]
    db = _kanji_db()
    if not db:
        return {"error": "The kanji data is not built (tools/build_kanji.py)."}
    row = db.execute("SELECT info, strokes, tree FROM kanji WHERE ch=?", (ch,)).fetchone()
    if not row:
        return {"error": "no such kanji", "c": ch}
    info, tree = json.loads(row[0]), json.loads(row[2])

    def label(nodes):  # each component with its own meaning, where it is a kanji in the file
        for n in nodes:
            r = db.execute("SELECT info FROM kanji WHERE ch=?", (n["el"],)).fetchone()
            if r:
                i = json.loads(r[0])
                n["en"] = ", ".join(i["meanings"][:2])
                n["on"] = i["on"][:2]
            label(n.get("kids", []))
    label(tree)
    out = {"c": ch, **info, "paths": json.loads(row[1]), "tree": tree, "brief": bool(d.get("brief"))}
    # his own record: the words and forms on it that hold this kanji
    mine = []
    for it in progress()["items"].values():
        if ch in it.get("ja", ""):
            mine.append({"ja": it.get("ja", ""), "reading": it.get("reading", ""), "en": it.get("en", ""),
                         "met": [{"at": m.get("at", ""), "ok": m.get("ok")} for m in it.get("met", [])][-12:],
                         "touch": sum(t.get("n", 1) for t in it.get("touch", []))})
    out["mine"] = mine
    if d.get("brief"):
        return out
    # words, sorted under the reading of this kanji that each one uses (matched on the kana: a reading of the right
    # sound somewhere in the word; a guess for the odd word, said so on the page)
    jm = _dict()
    words, total = [], 0
    if jm:
        rows = jm.execute("SELECT DISTINCT e.id, e.kanji, e.kana, e.senses, e.common FROM form f JOIN entry e ON e.id=f.id "
                          "WHERE f.kind='kanji' AND f.form LIKE ?", (f"%{ch}%",)).fetchall()
        total = len(rows)
        for _id, kj, kn, senses, common in rows:
            form = next((k for k in json.loads(kj) if ch in k), "")
            kana = (json.loads(kn) or [""])[0]
            ss = json.loads(senses)
            words.append({"ja": form, "kana": kana, "common": bool(common),
                          "pos": ", ".join(ss[0].get("pos", [])[:2]) if ss else "",
                          "senses": ["; ".join(s.get("gloss", [])[:4]) for s in ss[:3]]})
        words.sort(key=lambda w: (not w["common"], len(w["ja"]), w["ja"]))
    voiced = str.maketrans("かきくけこさしすせそたちつてとはひふへほ", "がぎぐげござじずぜぞだぢづでどばびぶべぼ")
    reads = [("on", r, hira(r)) for r in info["on"]] + [("kun", r, r.split(".")[0].replace("-", "")) for r in info["kun"]]
    groups, used = [], set()
    for kind, shown, stem in sorted(reads, key=lambda r: -len(r[2])):
        if not stem:
            continue
        alts = {stem, stem.translate(voiced) if stem else stem, stem[:-1] + "っ" if kind == "on" and len(stem) > 1 else stem}
        ws = [w for w in words if id(w) not in used and any(a in hira(w["kana"]) for a in alts)]
        for w in ws:
            used.add(id(w))
        groups.append({"kind": kind, "reading": shown, "count": len(ws), "words": ws[:6]})
    order = {r[1]: i for i, r in enumerate(reads)}
    groups = [g for g in sorted(groups, key=lambda g: order[g["reading"]]) if g["count"]]
    rest = [w for w in words if id(w) not in used]
    if rest:
        groups.append({"kind": "other", "reading": "other readings", "count": len(rest), "words": rest[:6]})
    out["groups"], out["word_count"] = groups, total
    sents = db.execute("SELECT s.ja, s.en FROM sk JOIN sent s ON s.id=sk.id WHERE sk.ch=? AND sk.n>=8 ORDER BY sk.n LIMIT 6", (ch,)).fetchall()
    out["sentences"] = [{"ja": a, "en": b, "ruby": _ruby(a)} for a, b in sents]
    out["sentence_count"] = db.execute("SELECT count(*) FROM sk WHERE ch=?", (ch,)).fetchone()[0]
    return out


# ---------------------------------------------------------------- drills made from a text (PATCHES #87)
# So one press makes several KINDS for a stretch of a text, from specific to general:
#   itself   the text's own sentences, by ear                                  (most specific)
#   build    its longest sentences, piece by piece, then whole
#   words    its words, each in an everyday sentence from the example corpus
#   grammar  its forms, each in everyday sentences, ending on the text's own   (most general)
# No model: the text's own preparation (words, English, word-by-word line), JMdict spellings, the Tanaka corpus.
# A set is a file he can open, edit and delete (data/learners/<user>/<lang>/textdrills/); it is remade only when he
# presses Make again. The drills have the same shape as content/<lang>/drills.json, so they run the same way.
TD_KINDS = [("itself", "The text itself", "Its own sentences, by ear. The most specific: this is the text."),
            ("build", "Its longest sentences, built up", "Each hard sentence piece by piece, then whole."),
            ("words", "Its words, in everyday sentences", "Each word of the text in a short sentence from somewhere else."),
            ("grammar", "Its grammar, in everyday sentences", "Each form in other short sentences, ending on the text's own sentence.")]
# (id, pattern over the written sentence, title, one plain line, cards)
TD_FORMS = [
    ("teiru", r"[てで]い(?:る|ます|た|ました)(?![けか])", "〜ている: is doing, or is in that state", "Te iru. Something is going on, or has happened and stays that way.",
     [("食べる", "eat"), ("食べている", "is eating"), ("寝ている", "is asleep"), ("知っている", "know")]),
    ("towhen", r"(?:る|ている|いる)と、", "〜と: when, as", "A plain verb, then to. When that happens, this follows.",
     [("見る", "look"), ("見ると", "when I look"), ("坐っていると", "as I sit there")]),
    ("toquote", r"(?:[るいただすよね]|ない|」)と(?:云[うっい]|言[うっい]|思[うっい])", "〜と言う, 〜と思う: says that, thinks that", "What was said or thought comes first, then to, then the saying or thinking.",
     [("言う", "say"), ("行くと言った", "said they would go"), ("思う", "think"), ("高いと思う", "I think it's expensive")]),
    ("sou", r"(?:(?<![当う])[いきしちびみりえけせてねべめれ]|[死降]に)そう(?:に|な|だ|です)", "〜そう: looks like it will, seems", "A verb stem or adjective stem, then sou. It looks that way from outside.",
     [("降る", "to rain"), ("降りそう", "looks like rain"), ("おいしい", "tasty"), ("おいしそう", "looks tasty")]),
    ("nagara", r"[いきしちにびみりえけせてねべめれ]ながら", "〜ながら: while doing", "A verb stem, then nagara. Two things at once, by the same person.",
     [("歩く", "walk"), ("歩きながら", "while walking"), ("言いながら", "while saying")]),
    ("tekudasai", r"[てで](?:下|くだ)さい", "〜てください: please do", "The te form, then kudasai. A polite request.",
     [("待つ", "wait"), ("待ってください", "please wait"), ("待っていてください", "please keep waiting")]),
    ("deshou", r"でしょう|だろう", "〜でしょう, 〜だろう: probably, isn't it", "At the end of a sentence. The speaker thinks so, or asks you to agree.",
     [("雨です", "it's rain"), ("雨でしょう", "it's probably rain"), ("大丈夫だろう", "it's probably fine")]),
    ("temiru", r"[てで](?:見|み)(?:る|た|ます|ました|よう)", "〜てみる: try doing, do and see", "The te form, then miru. Do it to see what happens.",
     [("食べる", "eat"), ("食べてみる", "try eating it"), ("聞いてみた", "tried asking")]),
    ("youni", r"(?:[るいたの]|ない)ように", "〜ように: as if, so that, like", "You ni. In the way of, or so that something happens.",
     [("鳥のように", "like a bird"), ("見えるように", "so that it can be seen"), ("覗き込むようにして", "in a peering sort of way")]),
    ("passive", r"[わかがさたなばまら]れ(?:た|る|て|ます|ました)|られ(?:た|る|て)", "〜れる, 〜られる: is done to", "The passive. The thing it happens to comes first.",
     [("包む", "wrap"), ("包まれる", "is wrapped"), ("包まれた", "was wrapped"), ("言われた", "was told")]),
    ("mama", r"たまま", "〜たまま: still in that state", "A past verb, then mama. It was done and left that way.",
     [("開ける", "open"), ("開けたまま", "left open"), ("立ったまま", "still standing")]),
    ("hodo", r"(?:(?<!な)る|[いたぬ]|ない)ほど", "〜ほど: to the point that", "Hodo. So much that.",
     [("死ぬほど", "to death, so much I could die"), ("泣くほど", "enough to cry"), ("それほど", "that much")]),
    ("tara", r"(?:た|だ)ら(?:、|[^し])", "〜たら: if, when, once", "A past verb plus ra. If that happens, or once it has.",
     [("死ぬ", "die"), ("死んだら", "if I die, when I die"), ("行ったら", "if you go, once you go")]),
    ("kara", r"から(?:、|。|です|だ)", "〜から: because, so", "The reason comes first, then kara.",
     [("暑いから", "because it's hot"), ("来ますから", "because I will come")]),
    ("ndesu", r"[るいたな](?:んです|のです|んだ。|のか)", "〜んです, 〜のか: explaining, or asking for the reason", "No or n before desu or ka. The speaker explains, or wants it explained.",
     [("行きます", "I'm going"), ("行くんです", "the thing is, I'm going"), ("死ぬのか", "so she is dying?")]),
    ("uchini", r"うちに", "〜うちに: while, before it changes", "Uchi ni. Within the time that something lasts.",
     [("若いうちに", "while young"), ("見ているうちに", "while I was watching")]),
    ("tekuru", r"[てで](?:来|く)る|[てで](?:来|き)(?:た|ます|ました)", "〜てくる: comes to, has come this way", "The te form, then kuru. It happens toward the speaker, or up to now.",
     [("出る", "come out"), ("出てくる", "comes out toward me"), ("落ちてきた", "came falling")]),
    ("nikuru", r"[いきしちにびみり]に(?:来|行)[くるきっい]", "〜に来る, 〜に行く: come or go in order to", "A verb stem, then ni, then come or go.",
     [("会う", "meet"), ("会いに来る", "come to meet"), ("見に行く", "go to see")]),
    ("janaika", r"じゃありませんか|じゃないか(?![なも])", "〜じゃありませんか: isn't it, you see", "The speaker is sure and wants you to agree.",
     [("いいじゃありませんか", "it's fine, isn't it"), ("死ぬんじゃなかろうね", "you're not going to die, are you")]),
]
_td_corpus = {}


# ---------------------------------------------------------------- knowledge map and progress (#93)
# and
# "a huge thing that you can do is ... read back my results and give me a sense of progression that I don't otherwise
# get to have"; and on the target: "an idea of the maximum extent of it ... one plane to kind of move around and then
# measure from and measure depth from". So: a plane (the words worth knowing, in rings), his depth on it in two
# directions kept apart (hearing never counts for saying), and the record read back as progress.
KM_FUNC = re.compile(r"[ぁ-ゟ]{1,2}")
KM_GOOD = {"heard": 1.0, "said freely": 1.0, "said when asked": 0.5, "said back": 0.1, "in a heard sentence": 0.3,
           "question: understood": 0.6, "question: missed": 0.6, "question: did not know": 0.4}
_km_cache = {"t": 0, "v": None}
_core_cache = {"v": None}


def _km_lemma(s: str) -> str:
    t = tokens(s) if s else []
    return (t[0].get("lemma") or s).split("-")[0] if len(t) == 1 else s


def core_words(n: int = 1000) -> list:
    """The conversation core: the n words found in the most example sentences (Tanaka corpus), 1–2 kana words left out."""
    if _core_cache["v"] is None:
        c = _kanji_db()
        rows = c.execute("SELECT word, COUNT(*) AS k FROM sw GROUP BY word ORDER BY k DESC LIMIT 4000").fetchall() if c else []
        _core_cache["v"] = [w for w, k in rows if not KM_FUNC.fullmatch(w)]
    return _core_cache["v"][:n]


def knowledge_map(d: dict = None) -> dict:
    """{word: {"ja", "hear": [ev], "say": [ev]}}, ev = {at, how, ok}. Hearing and saying are kept apart."""
    if _km_cache["v"] is not None and time.time() - _km_cache["t"] < 30:
        return _km_cache["v"]
    user, lang = learner(d)
    base = os.path.join(LEARNERS, user, lang)
    km = {}
    def add(word, side, at, how, ok, eased=False):
        if not word:
            return
        k = _km_lemma(word)
        it = km.setdefault(k, {"ja": k, "hear": [], "say": []})
        it[side].append({"at": str(at)[:19], "how": how, "ok": bool(ok), **({"eased": True} if eased else {})})
    for w in words_view().get("words", []):  # lessons and reviews: meaning from Japanese = hearing side
        for m in w.get("met", []):
            add(w.get("ja", ""), "hear", m.get("at", ""), "heard", m.get("ok"), m.get("eased"))
    cards = {}
    for dr in drill_bank(lang):
        for i, c in enumerate(dr.get("cards", [])):
            cards[f"{dr['id']}-w{i + 1}"] = c["ja"]
        for it in dr.get("items", []):
            cards.setdefault("_items", {})[it["id"]] = [c["ja"] for c in dr.get("cards", []) if c["ja"] in it["ja"] or c["ja"][:-1] in it["ja"]]
    for pfn in _pack_files(d):  # #111: what a package session showed
        pk = load_json(pfn, None)
        res = load_json(_pack_result_path(d, pk["id"], False), {}) if pk else {}
        if not pk or not res:
            continue
        S = {s["i"]: s for s in pk["sentences"]}
        for (i, j), m in pack_marks(pk, res).items():
            pc = S[i]["pieces"][j] if i in S and j < len(S[i]["pieces"]) else None
            if pc and m == "dk" and pc["pos"] not in ("助詞", "助動詞"):
                add(pc.get("lemma") or pc["s"], "hear", res.get("started", ""), "circled", False)
        for r in ((res.get("steps") or {}).get("spot") or {}).get("data") or []:
            if r.get("got") in ("right", "wrong", "dk"):
                add(r.get("piece", ""), "hear", res.get("started", ""), "spot check", r.get("got") == "right" and not r.get("guessed"),
                    ((res.get("steps") or {}).get("spot") or {}).get("eased"))
    fn = os.path.join(base, "drills.jsonl")
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            mode = r.get("mode", "hear")
            for row in r.get("rows", []):
                v = row.get("mine") or row.get("verdict")
                if v in ("shown", "unjudged"):
                    if mode == "say" and row.get("step") == "new" and row.get("score", 0) >= 80:
                        add(cards.get(row["item"], ""), "say", r["at"], "said back", True, r.get("eased"))
                    continue
                if mode == "hear":
                    for w in cards.get("_items", {}).get(row["item"], []):
                        add(w, "hear", r["at"], "in a heard sentence", v == "got", r.get("eased"))
                elif mode == "say":
                    w = cards.get(row["item"]) or ""
                    add(w, "say", r["at"], "said when asked", v == "got", r.get("eased"))
    for r in ear_rows(d):
        if r.get("q") and r.get("ja"):
            how = {"idk": "question: did not know"}.get(r.get("ans"), "question: understood" if r.get("right") else "question: missed")
            add(r["ja"], "hear", r["at"], how, bool(r.get("right")), r.get("eased"))
    fn = os.path.join(base, "talk", "talk.jsonl")
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            for rd in r.get("rounds", []):
                for w in rd.get("used", []):
                    add(w, "say", r["at"], "said freely", True, r.get("eased"))
            for row in r.get("drill", []):
                add(row.get("fill", ""), "say", r["at"], "said when asked", row.get("ok") and not row.get("hint"), r.get("eased"))
    _km_cache.update(t=time.time(), v=km)
    return km


def km_state(evs: list) -> str:
    """solid: good evidence worth >= 0.5 on two different days, last try not a miss. growing: any good evidence.
    shaky: the last try missed. Light touches (said back, in a heard sentence) count toward growing only.
    #188: evidence made while "easier" was on is kept apart: it never moves a word's state."""
    evs = [e for e in evs if not e.get("eased")]
    if not evs:
        return ""
    evs = sorted(evs, key=lambda e: e["at"])
    if all(e["how"] == "question: did not know" for e in evs):
        return "unknown"  # he said he does not know it: not a miss, just not his yet
    if not evs[-1]["ok"] and KM_GOOD.get(evs[-1]["how"], 0) >= 0.5:
        return "shaky"
    strong_days = {e["at"][:10] for e in evs if e["ok"] and KM_GOOD.get(e["how"], 0) >= 0.5}
    if len(strong_days) >= 2:
        return "solid"
    return "growing" if any(e["ok"] for e in evs) else "shaky"


def km_known(d: dict = None, side: str = "") -> set:
    """Words he knows in some direction (growing or solid), in both the spelling met and the everyday one, so corpus
    headwords (其の) and modern forms (その) match."""
    km = knowledge_map(d)
    out = set()
    for k, it in km.items():
        for sd in ((side,) if side else ("hear", "say")):
            evs = it[sd]
            if km_state(evs) in ("growing", "solid"):
                out.add(k); out.add(modern_form(k))
                break
    return out


def pick_sentences(word: str, known: set, n: int = 3, max_len: int = 30) -> list:
    """Corpus sentences with `word` in which every other word is one he knows (fewest unknowns first, then shortest)."""
    c = _kanji_db()
    if not c:
        return []
    out = []
    for sid, ja, en in c.execute("SELECT s.id, s.ja, s.en FROM sw JOIN sent s ON s.id=sw.id WHERE sw.word=? AND length(s.ja)<=? ORDER BY sw.n LIMIT 400", (word, max_len)):
        hw = [h for (h,) in c.execute("SELECT word FROM sw WHERE id=?", (sid,))]
        unknown = [h for h in hw if h != word and h not in known and modern_form(h) not in known and not KM_FUNC.fullmatch(h)]
        unknown += [k for k in KATA_RUN.findall(ja) if k not in known]  # names and loanwords the index leaves out
        out.append({"ja": ja, "en": en, "unknown": unknown})
    out.sort(key=lambda x: (len(x["unknown"]), len(x["ja"])))
    return out[:n]


def progress_view(d: dict = None) -> dict:
    km = knowledge_map(d)
    lang = learner(d)[1]
    st = {k: {sd: km_state(it[sd]) for sd in ("hear", "say")} for k, it in km.items()}
    def ring(rid, name, words, why):
        words = list(dict.fromkeys(_km_lemma(w) if not KM_FUNC.fullmatch(w) else w for w in words))
        out = {"id": rid, "name": name, "why": why, "size": len(words)}
        for sd in ("hear", "say"):
            c = collections.Counter(st.get(w, {}).get(sd, "") for w in words)
            out[sd] = {"solid": c["solid"], "growing": c["growing"], "shaky": c["shaky"]}
        return out
    hd = [dr for dr in drill_bank(lang) if dr["id"] in profile(d).get("hobby_drills", [])]
    hobby = [c["ja"] for dr in hd for c in dr.get("cards", [])]
    hobby += [h["ja"] for p in talk_bank().get("prompts", []) for h in p.get("help", []) if not h["ja"].startswith("〜")] if hd else []
    texts = [w.get("ja", "") for w in words_view().get("words", [])]
    rings = [ring("core", "Most frequent words", core_words(1000), "the 1,000 most frequent: how useful a word is, not how easy"),
             ring("hobby", "Your hobbies", hobby, ", ".join(dr.get("title", dr["id"]) for dr in hd).lower() or "none chosen yet"),
             ring("texts", "Your texts", texts, "words from what you have read")]
    # when each word first reached growing / solid, by day
    days = collections.defaultdict(lambda: {"hear_growing": 0, "hear_solid": 0, "say_growing": 0, "say_solid": 0})
    for k, it in km.items():
        for sd in ("hear", "say"):
            evs = sorted(it[sd], key=lambda e: e["at"])
            for lvl in ("growing", "solid"):
                for i in range(1, len(evs) + 1):
                    if km_state(evs[:i]) in ((lvl, "solid") if lvl == "growing" else ("solid",)):
                        days[evs[i - 1]["at"][:10]][f"{sd}_{lvl}"] += 1
                        break
    run = {"hear_growing": 0, "hear_solid": 0, "say_growing": 0, "say_solid": 0}
    series = []
    for day in sorted(days):
        for k2 in run:
            run[k2] += days[day][k2]
        series.append({"day": day, **run})
    # talks: first answer and second, per pass
    talks = []
    fn = os.path.join(talk_dir(d), "talk.jsonl")
    if os.path.exists(fn):
        passes = {}
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            for rd in r.get("rounds", []):
                passes.setdefault(r.get("pass") or r["at"], {"at": r["at"], "prompt": r["prompt"]})["r%d" % rd.get("n", 1)] = rd.get("stats", {})
        talks = sorted(passes.values(), key=lambda x: x["at"])[-30:]
    drills = []
    fn = os.path.join(LEARNERS, *learner(d), "drills.jsonl")
    if os.path.exists(fn):
        agg = collections.defaultdict(lambda: [0, 0])
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            firsts = [t for t in r.get("rows", []) if t.get("try") == 1]
            a = agg[(r["at"][:10], r.get("mode", "hear"))]
            a[0] += sum(1 for t in firsts if (t.get("mine") or t.get("verdict")) == "got"); a[1] += len(firsts)
        drills = [{"day": k[0], "mode": k[1], "right": v[0], "of": v[1]} for k, v in sorted(agg.items())]
    recent = []
    for k, it in km.items():
        for sd in ("hear", "say"):
            if it[sd]:
                e = max(it[sd], key=lambda x: x["at"])
                recent.append({"ja": k, "side": sd, "state": st[k][sd], "at": e["at"], "how": e["how"]})
    recent.sort(key=lambda x: x["at"], reverse=True)
    return {"rings": rings, "series": series, "talks": talks, "drills": drills, "recent": recent[:24], "ear": ear_estimate(d),
            "words": len(km), "rule": "solid = right with real effort on two different days, last try not a miss; growing = right at least once; hearing never counts for saying"}


# ---------------------------------------------------------------- the ear check: what he already knows (#95)
# 
# The record only held words met in the tutor. This is the fastest honest way to see the rest: a yes/no check by ear
# (the "Yes/No" vocabulary test of the research, here spoken): a word is said, he answers know it / don't, then sees it
# with its meaning. One in six is a made-up word; saying yes to those tells how far his yes can be trusted, and the
# estimate is corrected for it ((yes to real - yes to made-up) / (1 - yes to made-up)). Words come from five frequency
# bands of the corpus, so a few minutes a day sketch the whole size and shape of what he knows, not one text.
# A yes is light evidence (0.4): it makes a word count as known for choosing sentences, never "solid" by itself.
EAR_SAY = {"私": "わたし", "言う": "いう", "日本": "にほん", "明日": "あした", "何か": "なにか", "何": "なに"}  # the everyday reading where the tagger gives another
EAR_BANDS = [(0, 300), (300, 1000), (1000, 2000), (2000, 3500), (3500, 5000)]
CORE_LIST = os.path.join(DATA, "dict", "core_list.json")
_core_list = {"v": None}


def core_list() -> list:
    """The corpus's most frequent words merged by everyday spelling, with reading and meaning: [{ja, kana, en, n, rank}]."""
    if _core_list["v"] is None:
        v = load_json(CORE_LIST, None)
        if not v:
            c, db = _kanji_db(), _dict()
            agg = collections.Counter()
            if c and db:
                for w, k in c.execute("SELECT word, COUNT(*) AS k FROM sw GROUP BY word ORDER BY k DESC LIMIT 9000"):
                    if KM_FUNC.fullmatch(w) or KATA_RUN.fullmatch(w) and len(w) < 3:
                        continue
                    agg[modern_form(w)] += k
            v = []
            for m, k in agg.most_common(6000):
                if KM_FUNC.fullmatch(m):
                    continue
                t = tokens(m) if TAGGER else []
                if len(t) > 2:  # set phrases (ここだけの話): the check is for words
                    continue
                kana = "".join(EAR_SAY.get(x["s"], x.get("r") or hira(x["s"])) for x in t) if t else m
                row = db.execute("SELECT e.kana, e.senses FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? ORDER BY e.common DESC", (m,)).fetchall()
                en = ""
                for ek, sens in row:
                    if hira(kana) in [hira(x) for x in json.loads(ek or "[]")] or not en:
                        try:
                            en = "; ".join(json.loads(sens)[0]["gloss"][:3])
                        except Exception:  # noqa: BLE001
                            pass
                        if hira(kana) in [hira(x) for x in json.loads(ek or "[]")]:
                            break
                if en:
                    v.append({"ja": m, "kana": kana, "en": en, "n": k})
            for i, x in enumerate(v):
                x["rank"] = i + 1
            os.makedirs(os.path.dirname(CORE_LIST), exist_ok=True)
            json.dump(v, open(CORE_LIST, "w", encoding="utf-8"), ensure_ascii=False)
        _core_list["v"] = v
    return _core_list["v"]


def core_by_ja() -> dict:
    """ja -> its commonest row. One spelling can have two rows (年 ねん / とし, 月 がつ / つき, list v2): a lookup by
    spelling alone gets the commonest; one that knows the reading uses core_row()."""
    out = {}
    for x in core_list():
        if x["ja"] not in out or x["rank"] < out[x["ja"]]["rank"]:
            out[x["ja"]] = x
    return out


def core_row(ja: str, kana: str = None):
    """The list's row for a word: by spelling and reading when the reading is known, else the commonest by spelling."""
    if kana:
        k = hira(kana)
        r = next((x for x in core_list() if x["ja"] == ja and hira(x["kana"]) == k), None)
        if r:
            return r
    return core_by_ja().get(ja)


def ear_file(d: dict = None) -> str:
    return os.path.join(LEARNERS, *learner(d), "ear.jsonl")


def ear_rows(d: dict = None) -> list:
    fn = ear_file(d)
    out = []
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


# #96: the word-by-word yes/no check was "lacking"; instead "simple questions that expect simple
# answers ... lowers the sum feedback quite a bit, but it's also much more precise". Each question is heard, never
# read, and turns on one target word: はい / いいえ / わからない. A right answer is real evidence (he understood the
# word in a sentence by ear); "don't know" is honest and costs nothing; a wrong answer is usually a guess. So per band
# known ~ (right - wrong) / asked: each wrong answer stands for about one lucky right one. Questions are in
# content/ja/questions.json (tools/make_questions.py), written by me, not checked by a native speaker.
QUESTIONS = os.path.join(HERE, "content", "ja", "questions.json")


def questions() -> list:
    try:
        return json.load(open(QUESTIONS, encoding="utf-8"))["questions"]
    except (OSError, ValueError, KeyError):
        return []


def ear_plan(d: dict = None, n: int = 20) -> dict:
    """The next questions: ones never asked, about words not already solid, spread over the bands least measured.
    A question he missed or did not know comes back after 3 days (the word may have been met since)."""
    km = knowledge_map(d)
    rows = [r for r in ear_rows(d) if r.get("q")]
    last = {}
    for r in rows:
        last[r["q"]] = r
    now = dt.datetime.now()
    def due(q):
        r = last.get(q["id"])
        if not r:
            return True
        return not r.get("right") and (now - dt.datetime.fromisoformat(r["at"])).days >= 3
    solid = {k for k, it in km.items() if km_state(it["hear"]) == "solid"}
    solid |= {modern_form(k) for k in solid}
    pool = [q for q in questions() if due(q) and q["target"] not in solid]
    est = ear_estimate(d)
    order = sorted(range(len(EAR_BANDS)), key=lambda b: est["bands"][b]["asked"])
    # #106. It did not: every band got an even share. Now the first
    # band that is clearly out of reach caps the set: that band and all above it pooled, 6+ answers, under 20% known
    # after the guess correction (pooled, so four noisy answers in one band don't cap someone who does fine above it).
    # Questions then come from that band and the ones below; the bands above get one probe in five.
    def _pooled(b):
        xs = est["bands"][b:]
        n = sum(x["asked"] for x in xs)
        return n, (sum(x["right"] - x["wrong"] for x in xs) / n if n else 1.0)
    cap = next((b for b in range(len(EAR_BANDS)) if _pooled(b)[0] >= 6 and _pooled(b)[1] < 0.2), len(EAR_BANDS) - 1)
    cl = core_by_ja()
    items, i = [], 0
    while len(items) < n and pool:
        b = order[i % len(order)]; i += 1
        if b > cap and len(items) % 5 != 4 and any(q["band"] <= cap for q in pool):
            continue
        c = [q for q in pool if q["band"] == b]
        if not c:
            if not any(q["band"] in order for q in pool):
                break
            if i > 50 * len(order):
                break
            continue
        q = random.choice(c); pool.remove(q)
        w = core_row(q["target"], q.get("kana")) or {}
        items.append({**q, "ruby": _ruby(q["q"]), "word_ruby": _ruby(q["target"]), "word_en": w.get("en", ""), "rank": w.get("rank", 0)})
    return {"items": items, "estimate": est, "left": len(pool), "cap": cap}


def ear_save(d: dict) -> dict:
    rows = [r for r in d.get("rows") or [] if isinstance(r, dict) and r.get("q")][:200]
    if not rows or d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    at = dt.datetime.now().isoformat(timespec="seconds")
    with lock:
        with open(ear_file(d), "a", encoding="utf-8") as f:
            for r in rows:
                ans = r.get("ans") if r.get("ans") in ("yes", "no", "idk") else "idk"
                f.write(json.dumps({"at": at, "q": str(r["q"])[:8], "ja": str(r.get("target", ""))[:20], "band": int(r.get("band", -1)),
                                    "rank": int(r.get("rank") or 0), "ans": ans, "right": bool(r.get("right")) and ans != "idk",
                                    "replays": int(r.get("replays") or 0), "ms": int(r.get("ms") or 0),
                                    "flipped": bool(r.get("flipped")), "guessed": bool(r.get("guessed")), **eased_tag(d)}, ensure_ascii=False) + chr(10))
    _km_cache["v"] = None
    return {"ok": True, "saved": True}


# quick questions should use words the learner already knows, test "my ability to understand syntax and
# the nuance in syntax" ("…"), and be "a very low frustration
# mode where I'm answering very easy questions and you're testing very likely to pass things more than likely to fail."
# So the default kind is syntax: content/ja/syntax_questions.json, a statement then a yes/no question that turns on its
# grammar. Only questions whose content words he knows (his map, or among the commonest) are asked, apart from words
# woven in on purpose (`new`). Mostly level 1; a level opens only after 5 of the last 6 at the one below were right.
# Rows go to quick.jsonl, apart from ear.jsonl, so the word estimate stays clean. The word kind (args kind "words")
# is the old bank, still the one that measures words by ear.
SYNTAX_Q = os.path.join(HERE, "content", "ja", "syntax_questions.json")
QUICK_COMMON_MIN = 300  # words this common count as known; more, as far as his quick answers by band say (quick_common_rank)
QUICK_KATA = re.compile(r"[ァ-ヺー]+")
QUICK_NUM = re.compile(r"[一二三四五六七八九十百千0-9０-９]")
QUICK_MIX = {1: (1.0, 0, 0), 2: (0.6, 0.4, 0), 3: (0.4, 0.4, 0.2)}  # by his level: share of level 1, 2, 3 questions


def syntax_questions() -> list:
    return [q for q in (load_json(SYNTAX_Q, None) or {}).get("questions") or [] if not q.get("skip")]


def quick_file(d: dict = None) -> str:
    return os.path.join(LEARNERS, *learner(d), "quick.jsonl")


def quick_common_rank(d: dict = None) -> int:
    """How far down the word list counts as known: each band from the top where his quick answers (5+) show 60%+
    known after the guess correction; at least QUICK_COMMON_MIN."""
    r = QUICK_COMMON_MIN
    for bd in ear_estimate(d)["bands"]:
        if bd["asked"] >= 5 and bd["corrected"] >= 0.6:
            r = max(r, bd["to"])
        else:
            break
    return r


def quick_unknown(q: dict, known: set, common: int = QUICK_COMMON_MIN) -> list:
    """Content words of a question he may not know: not in his map and not common enough. Words he needn't know
    (q["new"]: woven in on purpose, or the grammar word itself), names, numbers, helper verbs (しまう, いる) and katakana
    loanwords don't count (loanwords: my call, an English speaker mostly hears them; revisable). Nor does a word heard
    in both the statement and the question: it can be matched by sound and the grammar still answers (his "weave in
    words that I don't know for that purpose")."""
    new = set(q.get("new") or [])
    head, _, tail = q["q"].partition("。")
    out = []
    for w in (TAGGER(q["q"]) if TAGGER else []):
        f = w.feature
        pos, pos2 = getattr(f, "pos1", "") or "", getattr(f, "pos2", "") or ""
        if pos not in ("名詞", "動詞", "形容詞", "副詞") or pos2 in ("固有名詞", "数詞", "非自立可能") or QUICK_NUM.search(w.surface):
            continue
        if QUICK_KATA.fullmatch(w.surface) or KM_FUNC.fullmatch(w.surface) or (w.surface in head and w.surface in tail):
            continue
        forms = {x for x in (re.sub(r"-.*$", "", getattr(f, "lemma", "") or ""), getattr(f, "orthBase", "") or "", w.surface) if x and x != "*"}
        if forms & new or forms & known or {modern_form(x) for x in forms} & known:
            continue
        if any((core_row(x) or {}).get("rank", 99999) <= common for x in forms):
            continue
        out.append(sorted(forms, key=len)[-1])
    return list(dict.fromkeys(out))


def quick_level(rows: list) -> int:
    """His level: 1, and one more for each level where 5 of his last 6 answers were right."""
    lv = 1
    rows = [r for r in rows if not r.get("eased")]  # #188: eased answers (level 1 only) never move the level
    while lv < 3:
        xs = [r for r in rows if r.get("level") == lv and (r.get("right") or not r.get("unknown"))][-6:]  # #147
        if len(xs) >= 6 and sum(1 for r in xs if r.get("right")) >= 5:
            lv += 1
        else:
            break
    return lv


def quick_plan(d: dict = None, n: int = 12) -> dict:
    rows = _jsonl(quick_file(d))
    last = {r["q"]: r for r in rows if r.get("q")}
    now = dt.datetime.now()
    def due(q):
        r = last.get(q["id"])
        return not r or (not r.get("right") and (now - dt.datetime.fromisoformat(r["at"])).days >= 3)
    known, common = km_known(d), quick_common_rank(d)
    lv = 1 if eased_on(d or {}) else quick_level(rows)  # #188: tired = level 1 only
    pool = [q for q in syntax_questions() if due(q) and q.get("level", 1) <= lv and not quick_unknown(q, known, common)]
    random.shuffle(pool)
    mix = QUICK_MIX[lv]
    want = {L: round(n * mix[L - 1]) for L in (1, 2, 3)}
    items = []
    for L in (1, 2, 3):
        items += [q for q in pool if q.get("level", 1) == L][:want[L]]
    items += [q for q in pool if q not in items][:max(0, n - len(items))]  # short of one level: fill from the rest
    # an easy start and an easy end; harder ones in the middle
    easy = [q for q in items if q.get("level", 1) == 1]
    hard = [q for q in items if q.get("level", 1) > 1]
    items = easy[:2] + hard + easy[2:] if len(easy) > 2 else easy[:1] + hard + easy[1:]
    return {"items": [{**q, "ruby": _ruby(q["q"]), "words": quick_words(q["q"])} for q in items[:n]], "level": lv,
            "left": len(pool), "common": common, "kind": "syntax"}


def quick_words(q: str) -> list:
    """#147: the sentence word by word, for the reveal: each content word with its reading and the list's meaning; the
    particles and endings as they are. He clicks the words he didn't know."""
    out, prev = [], ""
    gloss = syntax_gloss()
    for t in tokens(q):
        base = re.sub(r"-.*$", "", t.get("lemma") or "") or t["s"]
        helper = t.get("pos2") == "非自立可能" and prev in ("て", "で")  # 食べて|しまう, 書いて|もらう: grammar, not a word
        content = (t.get("pos") in ("名詞", "動詞", "形容詞", "副詞", "形状詞", "代名詞") and not helper
                   and not QUICK_NUM.search(t["s"]))
        prev = t["s"]
        if not content:
            out.append({"s": t["s"], "r": "", "base": "", "en": ""})
            continue
        en = gloss.get(t["s"]) or gloss.get(base)
        if en is None:
            en = str((core_row(base) or core_row(t["s"]) or {}).get("en") or "").split(";")[0]
            en = en.split("(")[0].strip()  # "dog (Canis (lupus) familiaris)" -> "dog"
        out.append({"s": t["s"], "r": t.get("r") or "", "base": base, "en": en[:30]})
    return out


def syntax_gloss() -> dict:
    """The meaning to show where the list's first sense is the wrong one here (あげる "to raise"), by surface or base."""
    try:
        return (load_json(SYNTAX_Q, None) or {}).get("gloss") or {}
    except Exception:  # noqa: BLE001
        return {}


def quick_save(d: dict) -> dict:
    rows = [r for r in d.get("rows") or [] if isinstance(r, dict) and r.get("q")][:200]
    if not rows or d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    at = dt.datetime.now().isoformat(timespec="seconds")
    os.makedirs(os.path.dirname(quick_file(d)), exist_ok=True)
    with lock:
        with open(quick_file(d), "a", encoding="utf-8") as f:
            for r in rows:
                ans = r.get("ans") if r.get("ans") in ("yes", "no", "idk") else "idk"
                f.write(json.dumps({"at": at, "kind": "syntax", "q": str(r["q"])[:8], "point": str(r.get("point") or "")[:80],
                                    "level": int(r.get("level") or 1), "ans": ans, "right": bool(r.get("right")) and ans != "idk",
                                    "replays": int(r.get("replays") or 0), "ms": int(r.get("ms") or 0),
                                    "flipped": bool(r.get("flipped")), "guessed": bool(r.get("guessed")), **eased_tag(d),
                                    **({"unknown": unk} if (unk := quick_unk(r)) else {})}, ensure_ascii=False) + chr(10))
        unk = [(w, r) for r in rows for w in quick_unk(r)]
        if unk and learner(d)[0] == "main":  # review and the knowledge map are his (progress.json)
            p = progress()
            for w, r in unk:
                record(p, "word", w, False, note="quick questions: didn't know it by ear", sides={"ear": False},
                       more={"via": "quick"})
            p["updated"] = at
            save_json(PROGRESS, p)
    return {"ok": True, "saved": True}


def quick_unk(r: dict) -> list:
    return [str(w)[:20] for w in (r.get("unknown") or []) if isinstance(w, str) and w.strip()][:8]


def ear_estimate(d: dict = None) -> dict:
    """Per band: asked, right, wrong, don't know, the guess-corrected share known, words; total of the 5,000."""
    # one ruler: a row is banded by its question's place in the current word list, not the list it was answered under
    qb = {q["id"]: q["band"] for q in questions()}
    rows = [{**r, "band": qb.get(r["q"], r.get("band"))} for r in ear_rows(d) if r.get("q")]
    bands, total, asked = [], 0.0, 0
    for b, (lo, hi) in enumerate(EAR_BANDS):
        x = [r for r in rows if r.get("band") == b]
        right = sum(1 for r in x if r.get("right"))
        idk = sum(1 for r in x if r.get("ans") == "idk")
        wrong = len(x) - right - idk
        guessed = sum(1 for r in x if r.get("right") and r.get("guessed"))  # #106: a right answer he marked a guess counts half
        corr = max(0.0, (right - 0.5 * guessed - wrong) / len(x)) if x else 0.0
        bands.append({"from": lo + 1, "to": hi, "asked": len(x), "right": right, "wrong": wrong, "idk": idk,
                      "rate": round(right / len(x), 2) if x else 0.0, "corrected": round(corr, 2), "words": round(corr * (hi - lo))})
        total += corr * (hi - lo)
        asked += len(x)
    return {"bands": bands, "asked": asked, "words": round(total), "sure": all(b["asked"] >= 15 for b in bands),
            "wrong": sum(b["wrong"] for b in bands)}


# ---------------------------------------------------------------- Today: the tutor leads the day (#94)
# and the day must "balloon and shrink with the users interest in the moment".
# The day is a spine of blocks in an order chosen for him, each with one line of why. Front-loaded, so stopping early
# still keeps the most valuable part:
#   warm   a few sentences he has never seen, made only of words he knows: hear, say back, see the meaning. Near-certain
#          success to start (momentum), the mouth working, and dozens of known words touched (implicit review).
#   lesson new input while attention is freshest: the next part of his text.
#   talk   output the same day, aimed at the words he just met (heard but never said); talking about what he just read,
#          so the content is already in mind and the words are primed. Whether the aimed word came out is itself read.
#   review what is due, after the new work: spaced retrieval.
#   close  what today added, in numbers. Ends on the gain.
# After the spine, "keep going" offers the next most valuable thing, without end. Stop at any point goes to close.
# A day starts at the profile's hour (default 04:00, for study past midnight).
WARM_N = 6


# #97. What the tutor does differently for one learner
# lives in that learner's profile.json, over neutral defaults in content/ja/profile_default.json: goal, the hour a
# day starts, the day plan's weights, hobby drills, talk interests. Code and shared content stay general.
PROFILE_DEFAULT = os.path.join(HERE, "content", "ja", "profile_default.json")


def profile(d: dict = None) -> dict:
    out = {k: v for k, v in (load_json(PROFILE_DEFAULT, {}) or {}).items() if not k.startswith("_")}
    own = load_json(os.path.join(LEARNERS, *learner(d), "profile.json"), {}) or {}
    for k, v in own.items():
        if k.startswith("_"):
            continue
        out[k] = {**out.get(k, {}), **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def day_of(ts=None) -> str:
    t = ts if isinstance(ts, dt.datetime) else (dt.datetime.fromisoformat(ts[:19].replace(" ", "T")) if ts else dt.datetime.now())
    return (t - dt.timedelta(hours=int(profile().get("day_start_h", 4)))).date().isoformat()


def days_file(d: dict = None) -> str:
    return os.path.join(LEARNERS, *learner(d), "days.jsonl")


def days_rows(d: dict = None) -> list:
    fn = days_file(d)
    out = []
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def day_mark(d: dict) -> dict:
    """The page tells when a block of the day starts and ends: {block, phase: start|end, minutes, used, stopped}; a block
    that is a step of a session plan also carries {plan, step} (#117)."""
    if d.get("block") == "close" and eased_state(d):  # #188: the day closes, "easier" ends with it
        save_json(eased_file(d), {})
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "day": day_of(), "block": str(d.get("block", ""))[:20],
           "phase": "end" if d.get("phase") == "end" else "start", "minutes": round(float(d.get("minutes") or 0), 1)}
    if d.get("used"):
        row["used"] = [str(x)[:80] for x in d["used"]][:24]
    if d.get("seed"):
        row["seed"] = str(d["seed"])[:30]
    row.update(eased_tag(d))  # #188
    if isinstance(d.get("results"), list):  # #98: what he said to each warm-up sentence, kept (it was thrown away)
        row["results"] = [{"ja": str(x.get("ja", ""))[:80], "said": str(x.get("said", ""))[:120], "score": int(x.get("score") or 0),
                           # #103: which words did not come back (hearing) and which came back with sounds off (saying)
                           "ear": str(x.get("ear", ""))[:8], "miss": [str(w)[:12] for w in (x.get("miss") or [])][:20],
                           "off": [str(w)[:12] for w in (x.get("off") or [])][:20]}
                          for x in d["results"] if isinstance(x, dict)][:24]
    if d.get("plan") and d.get("step") is not None:
        row["plan"], row["step"] = str(d["plan"])[:60], d["step"]
        plan_mark(d, row)
    if d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    if row["phase"] == "start":
        model_prewarm()
    os.makedirs(os.path.dirname(days_file(d)), exist_ok=True)
    with lock:
        with open(days_file(d), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + chr(10))
    if row["block"] == "close" and row["phase"] == "end":  # #157: the day is closed: back the record up
        threading.Thread(target=record_backup, args=("day closed",), daemon=True).start()
    return {"ok": True, "saved": True}


def warm_pick(d: dict = None, n: int = WARM_N, eased: bool = False) -> list:
    """Corpus sentences made only of words he knows (any direction), not used in an earlier warm-up; the ones that touch
    the most different known words first, so each sentence reviews as much as it can."""
    c = _kanji_db()
    if not c:
        return []
    kn = km_known(d)
    used = {u for r in days_rows(d) if r.get("block") == "warm" for u in r.get("used", [])}
    cand = {}
    for w in kn:
        if KM_FUNC.fullmatch(w):
            continue
        for sid, ja, en in c.execute("SELECT s.id, s.ja, s.en FROM sw JOIN sent s ON s.id=sw.id WHERE sw.word=? AND length(s.ja) BETWEEN ? AND ? LIMIT 300",
                                     (w, 7 if eased else 5, 14 if eased else 24)):  # #188: tired = 7-14 characters (the Tutor chat: 5 is too thin to say)
            if sid in cand or ja in used:
                continue
            hw = [h for (h,) in c.execute("SELECT word FROM sw WHERE id=?", (sid,))]
            if any(h not in kn and modern_form(h) not in kn and not KM_FUNC.fullmatch(h) for h in hw) or any(k not in kn for k in KATA_RUN.findall(ja)):
                continue
            cand[sid] = {"ja": ja, "en": en, "touches": sorted({h for h in hw if h in kn})}
    out = sorted(cand.values(), key=lambda x: (-len(x["touches"]), len(x["ja"])))
    if eased:  # #188: random order (seeded by the day, so a reload keeps the same lines)
        random.Random(day_of()).shuffle(out)
    seen, pick = set(), []
    for x in out:  # spread: a sentence whose known words are all already touched today goes to the back
        if set(x["touches"]) - seen or len(pick) < 2:
            pick.append(x); seen |= set(x["touches"])
        if len(pick) >= n:
            break
    for x in pick:
        x["ruby"] = _ruby(x["ja"])
        x["touches"] = list(dict.fromkeys(modern_form(t) for t in x["touches"]))
    return pick


TALK_AIM_SCHEMA = {"type": "object", "properties": {"ja": S, "en": S}, "required": ["ja", "en"]}


def interest_seed(d: dict = None) -> dict:
    """The seed used least lately (the learner's interests, in their profile)."""
    seeds = profile(d).get("interests", [])
    if not seeds:
        return {}
    used = collections.Counter(r.get("seed", "") for r in days_rows(d) if r.get("block") == "talk")
    return min(seeds, key=lambda x: (used[x["ja"]], random.random()))


class _JoinedRanks(dict):
    """Core-list ranks that also rank a word the splitter joins (#109: 一つ, 急に, 怪しからん): the core list was counted
    from the unjoined pieces, so a joined word is as common as its rarest content piece (一つ as 一 and つ, not rank
    99999, which would make it a 'rare story word' in talk)."""

    def get(self, w, default=None):
        if w in self or not RAW_TAGGER:
            return dict.get(self, w, default)
        raw = RAW_TAGGER(w)
        parts = [x for x in raw if x.feature.pos1 not in ("助詞", "助動詞", "補助記号", "空白")]
        if len(raw) < 2 or not parts:
            return default
        rs = [dict.get(self, (getattr(x.feature, "lemma", "") or x.surface).split("-")[0], dict.get(self, x.surface)) for x in parts]
        return default if any(r is None for r in rs) else max(rs)


@functools.lru_cache(maxsize=20000)
def modern_form(w: str) -> str:
    """The everyday spelling of a word met in an old text (云う -> 言う, 然し -> しかし): the entry's common written form,
    or its common kana form when no kanji form is common. Unchanged when the word is already common or not found."""
    db = _dict()
    if not db or not w:
        return w
    if db.execute("SELECT 1 FROM form WHERE form=? AND common=1", (w,)).fetchone():
        return w  # already a common written form: re-tagging a lone kanji reads it as a name or suffix (時 -> ジ)
    w = _km_lemma(w)
    rows = db.execute("SELECT id, common FROM form WHERE form=?", (w,)).fetchall()
    if not rows and TAGGER:  # an inflected form (云った): its first word's dictionary form
        t = tokens(w)
        lem = (t[0].get("lemma") or "").split("-")[0] if t else ""
        if lem and lem != w:
            if db.execute("SELECT 1 FROM form WHERE form=? AND common=1", (lem,)).fetchone():
                return lem
            w, rows = lem, db.execute("SELECT id, common FROM form WHERE form=?", (lem,)).fetchall()
    if not rows or any(c for _, c in rows):
        return w
    com = _common_forms()  # the form table has no index on id: one pass, kept in memory
    for kind in ("kanji", "kana"):
        f = com.get((rows[0][0], kind))
        if f:
            return f
    return w


_common_cache = {"v": None}


def _common_forms() -> dict:
    if _common_cache["v"] is None:
        out = {}
        db = _dict()
        for i, f, k in (db.execute("SELECT id, form, kind FROM form WHERE common=1") if db else []):
            out.setdefault((i, k), f)
        _common_cache["v"] = out
    return _common_cache["v"]


TALK_AIM_MAX_RANK = 8000  # #100: a talk aims only at words this common (core_list rank)


def talk_followup(d: dict) -> dict:
    """#100. After
    he talks, one follow-up question on what HE said: the next thing a friend would ask, to get him saying more. Not
    aimed at any word. -> a prompt in talk.json's shape (kind "aim", no targets), or {"error"}."""
    q_ja, said_ja, said_en = str(d.get("q_ja", ""))[:120], str(d.get("ja", ""))[:600], str(d.get("en", ""))[:600]
    if not (said_ja.strip() or said_en.strip()):
        return {"error": "nothing was said to follow up on"}
    out = None
    # #129: 12-13, a dry follow-up on 「どんなゲームが好き？」 came back 「どんなゲームが好きですか？」: the same question.
    # A follow-up that only re-asks is refused and tried once more.
    core = lambda s: re.sub(r"(です|でした|ます)?か?[？?。!！、\s]*$", "", re.sub(r"\s", "", s))
    for attempt in range(2):
        if not ollama_up():
            break
        try:
            j = llm("You keep a beginner learner of Japanese talking. Answer only with JSON.",
                    f"You asked: {q_ja}\nThe learner answered (speech recognition, Japanese with some English mixed in):\n{said_ja}\n"
                    f"What the answer means: {said_en}\n\n"
                    "Write ONE short follow-up question in plain, friendly Japanese (at most 30 characters), the next thing a "
                    "friend would ask about something the learner actually said: pick one thing they mentioned and ask for more "
                    "about it (why, what it is like, a moment, a favourite, how they feel about it). Use only very common words. "
                    "It must be a NEW question: never ask again what you already asked. "
                    "Also give the English meaning of your question.", TALK_AIM_SCHEMA, temperature=0.6 + 0.2 * attempt, tries=1)
            ja = (j.get("ja") or "").strip()
            if 4 <= len(ja) <= 45 and core(ja) != core(q_ja):
                out = {"ja": ja, "en": (j.get("en") or "").strip()}
                break
            log.info("talk followup: re-asked or bad length (%s), again", ja[:40])
        except Exception:  # noqa: BLE001
            log.warning("talk followup: model failed")
    if not out:
        return {"error": "it only came up with the same question again" if ollama_up() else "the local model is not answering"}
    pid = "aim_" + dt.datetime.now().strftime("%H%M%S")
    return {"id": pid, "kind": "aim", "ja": out["ja"], "en": out["en"], "ruby": _ruby(out["ja"]), "aim": 25,
            "targets": [], "help": [], "made_by": "followup", "about": "what you said", "seed": "", "mode": "followup"}


def talk_aim(d: dict = None) -> dict:  # d["mode"]: "text" (about what he read) or "interest"
    """One talk prompt made for him now: aimed at words he has heard and understood but never said (today's first),
    about what he just read when there is a text, written by the local model with words he knows. Returns a prompt in
    the same shape as content/ja/talk.json's, plus target words. Falls back to a plain prompt if the model is down."""
    km = knowledge_map(d)
    today_ = day_of()
    def score(k, it):
        hear = sorted(it["hear"], key=lambda e: e["at"])
        last = hear[-1]["at"] if hear else ""
        return (day_of(last) == today_ if last else False, last)
    cands = [(k, it) for k, it in km.items() if not KM_FUNC.fullmatch(k) and km_state(it["hear"]) in ("growing", "solid")
             and km_state(it["say"]) in ("", "shaky")]
    cands.sort(key=lambda kv: score(*kv), reverse=True)
    wv = words_view().get("words", [])
    en_of = {w.get("ja", ""): w.get("en", "") for w in wv}
    for dr in drill_bank(learner(d)[1]):
        for c in dr.get("cards", []):
            en_of.setdefault(c["ja"], c.get("en", ""))
    st = state()
    text = lesson_text(st, d)
    # words from the text he is reading first: the question is about that text, so its words fit it
    mode = (d or {}).get("mode") or "text"
    if mode == "text" and not text:
        mode = "interest"
    in_text = {_km_lemma(w.get("ja", "")) for w in wv if text and text["id"] in (w.get("texts") or [])}
    ranks = _JoinedRanks({k: x["rank"] for k, x in core_by_ja().items()})
    if mode == "interest":  # everyday words first: the ones a conversation needs
        pool = sorted(cands, key=lambda kv: ranks.get(modern_form(kv[0]), 99999))
    else:
        pool = [kv for kv in cands if kv[0] in in_text] or cands
    # #100 (his first real day): the talk aimed at 怪しからん, a literary word from 注文の多い料理店, and he "didn't even
    # really see what one of them was relevant to". A talk is for words a conversation uses: only words in the
    # frequency list's first TALK_AIM_MAX_RANK aim a talk; when the text has none, his everyday words do.
    common = lambda kv: 40 < ranks.get(modern_form(kv[0]), 99999) <= TALK_AIM_MAX_RANK  # (the first 40 come anyway)
    pool = [kv for kv in pool if common(kv)] or sorted([kv for kv in cands if common(kv)], key=lambda kv: ranks.get(modern_form(kv[0]), 99999))
    targets = []
    cen = {k: x["en"] for k, x in core_by_ja().items()}
    for k, _ in pool:
        m = modern_form(k)
        if ranks.get(m, 99999) <= 40:  # 私, 行く, する: too basic to aim at, they come anyway
            continue
        if m not in [t["ja"] for t in targets]:
            targets.append({"ja": m, "en": cen.get(m) or en_of.get(m, "") or en_of.get(k, ""), "met_as": k})
        if len(targets) >= 2:
            break
    # #101: #100 overcorrected. Next to the everyday words, one rarer word from the story he is reading comes back,
    # shown with the place he met it, and drilled if it does not come out. Never more than one a question.
    if mode == "text" and text:
        rare = [kv for kv in cands if kv[0] in in_text and ranks.get(modern_form(kv[0]), 99999) > TALK_AIM_MAX_RANK]
        if rare:
            k = rare[0][0]
            m = modern_form(k)
            if len(targets) >= 2:
                targets.pop()
            targets.append({"ja": m, "en": cen.get(m) or en_of.get(m, "") or en_of.get(k, ""), "met_as": k, "story": True})
    ctx = ""
    seed = interest_seed(d) if mode == "interest" else {}
    if text and mode == "text":
        doc = load_json(text_path(text["id"]), None) or {}
        sents = doc.get("sentences") or []
        upto = max(1, min(len(sents), int(text.get("done") or 0) or len(sents)))
        ctx = "".join(x.get("ja", "") for x in sents[max(0, upto - 8):upto])[:600]
        for t in targets:  # where he met it, so the page can say why this word (#100)
            s = next((x for x in sents if t.get("met_as") and t["met_as"] in x.get("ja", "")), None)
            if s:
                sj, at = s.get("ja", ""), s.get("ja", "").find(t["met_as"])
                a, b = max(0, at - 16), min(len(sj), at + len(t["met_as"]) + 16)  # the words around it, not the whole sentence
                se = s.get("en", "")
                t.update(from_ja=("…" if a else "") + sj[a:b] + ("…" if b < len(sj) else ""),
                         from_en=se if len(se) <= 140 else "", from_title=text.get("title", ""))
    tw = "、".join(f'{t["ja"]}（{t["en"]}）' for t in targets) or "(none)"
    out = None
    if targets and ollama_up():
        try:
            j = llm("You write one speaking prompt for a beginner learner of Japanese. Answer only with JSON.",
                    (f"The learner has just read this passage:\n{ctx}\n\n" if ctx else "") +
                    (f"The learner likes {seed['en']} ({seed['ja']}). Ask about it, OR about something next to it that "
                     f"the learner would also enjoy talking about (a related person, thing, moment, opinion, or memory). "
                     f"Casual and personal, like a friend asking. " if seed else "") +
                    f"Write ONE short question in plain, friendly Japanese (at most 30 characters) that the learner can answer "
                    f"in a few sentences, and whose natural answer uses these words: {tw}. "
                    f"{'Ask about the passage, or about the learner themself in connection with it. ' if ctx else 'Ask about the learner themself. '}"
                    f"Do NOT put the target words in the question: the learner has to bring them. Use only very common words. "
                    f"Also give the English meaning of your question.", TALK_AIM_SCHEMA, temperature=0.6, tries=1)
            ja = (j.get("ja") or "").strip()
            if 4 <= len(ja) <= 45:
                out = {"ja": ja, "en": (j.get("en") or "").strip()}
        except Exception:  # noqa: BLE001
            log.warning("talk aim: model failed")
    if not out and seed:
        out = {"ja": f"{seed['ja']}について、少し話して。", "en": f"Tell me a little about {seed['en']}."}
    if not out:
        out = {"ja": "今日、何をしましたか。", "en": "What did you do today?"}
    pid = "aim_" + dt.datetime.now().strftime("%H%M%S")
    return {"id": pid, "kind": "aim", "ja": out["ja"], "en": out["en"], "ruby": _ruby(out["ja"]), "aim": 25,
            "targets": [{**t, "ruby": _ruby(t["ja"])} for t in targets],
            "help": [{"ja": t["ja"], "en": t["en"], "ruby": _ruby(t["ja"])} for t in targets], "made_by": "model" if targets and out["ja"] != "今日、何をしましたか。" else "fallback",
            "about": text["title"] if text and ctx else (seed.get("en", "") if seed else ""), "seed": seed.get("ja", "") if seed else "",
            "mode": mode}


EAR_DAY_MIN = 15  # #100: quick-question answers a day while the map is thin (under 300 answered in all)


def lesson_text(st: dict, d: dict = None):
    """#100: the text he is reading = the one with the latest LESSON step (a step or part finished), not the one touched
    last. 2026-12-11: a review played sentences of 夢十夜 (read days before), its history file got newer than 注文の多い
    料理店's, and the next lesson, the talk and the day's report all switched to 夢十夜."""
    texts = st.get("texts") or []
    if not texts:
        return None
    last = {}
    fn = os.path.join(LEARNERS, *learner(d), "events.jsonl")
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") in ("step_done", "part_done", "part_check") and r.get("text"):
                last[r["text"]] = max(last.get(r["text"], ""), r.get("at", ""))
    if not last:
        return texts[0]
    by = {t["id"]: t for t in texts}
    tid = max((k for k in last if k in by), key=lambda k: last[k], default=None)
    return by[tid] if tid else texts[0]



# ---------------------------------------------------------------- lesson packages: the chat <-> tutor pipeline (#111)
# notes/gist_framework.md, THE PIPELINE.
# OUT: the chat writes packs/<id>.spec.json (core words + his reads + a prediction per piece + spot checks + close);
#      tools/build_pack.py splits the lines once and writes packs/<id>.json.
# RUN: the page plays it (listen, circle, spot checks, the core, close); no model anywhere in it.
# BACK: every save rewrites packs/<id>.return.md, surprises first; the next chat reads it before anything else.
# A dry run (?dry=1) saves to <id>.dry.* and never touches the record.
def packs_dir(d: dict = None) -> str:
    return os.path.join(LEARNERS, *learner(d), "packs")


def _pack_files(d: dict = None) -> list:
    base = packs_dir(d)
    if not os.path.isdir(base):
        return []
    return [os.path.join(base, f) for f in sorted(os.listdir(base))
            if f.endswith(".json") and not any(f.endswith(x) for x in (".spec.json", ".result.json"))]


def _pack_result_path(d: dict, pid: str, dry: bool) -> str:
    return os.path.join(packs_dir(d), pid + (".dry" if dry else "") + ".result.json")


def pack_active(d: dict = None):
    """The first package not finished yet (the real result, never a dry one)."""
    for fn in _pack_files(d):
        pk = load_json(fn, None)
        if pk and not (load_json(_pack_result_path(d, pk["id"], False), {}) or {}).get("finished"):
            return pk
    return None


def pack_get(d: dict) -> dict:
    pid = re.sub(r"[^\w.-]", "", str(d.get("id") or ""))
    pk = load_json(os.path.join(packs_dir(d), pid + ".json"), None) if pid else pack_active(d)
    if not pk:
        return {"pack": None}
    res = load_json(_pack_result_path(d, pk["id"], bool(d.get("dry"))), {}) or {}
    return {"pack": pk, "result": res}


def pack_save(d: dict) -> dict:
    """{id, step, data, dry}: one step's results, merged in; the return package is rewritten every time."""
    pid = re.sub(r"[^\w.-]", "", str(d.get("id") or ""))
    pk = load_json(os.path.join(packs_dir(d), pid + ".json"), None)
    if not pk:
        return {"ok": False, "error": "no such package"}
    dry = bool(d.get("dry")) or sim_run()
    fn = _pack_result_path(d, pid, dry)
    fresh = {}
    with lock:
        res = load_json(fn, {}) or {}
        now = dt.datetime.now().isoformat(timespec="seconds")
        res.setdefault("started", now)
        if isinstance(d.get("chosen"), list):  # #117: the steps this session chose (the return says "not in this session")
            res["chosen"] = sorted(set(res.get("chosen") or []) | {str(x)[:10] for x in d["chosen"]})
        step = str(d.get("step") or "")[:20]
        if step == "finish":
            res["finished"] = now
            res["minutes"] = round(float(d.get("minutes") or 0), 1)
        elif step == "remark":
            res.setdefault("remarks", []).append({"at": now, "during": str(d.get("during", ""))[:40],
                                                  "text": str(d.get("text", ""))[:400]})
        elif step:
            before = pack_marks(pk, res) if step == "circle" else {}
            res.setdefault("steps", {})[step] = {"at": now, "data": d.get("data"), **eased_tag(d)}
            if step == "circle":
                fresh = {k: v for k, v in pack_marks(pk, res).items() if k not in before}
        save_json(fn, res)
        with open(fn.replace(".result.json", ".return.md"), "w", encoding="utf-8") as f:
            f.write(pack_return(pk, res, dry))
    if fresh and not dry:  # #171: a circled word becomes a review item, with its sentence (it fed nothing before)
        ev = pack_marked_events(pk, fresh)
        if ev:
            log_events({**d, "text_id": pk["text_id"], "events": ev})
    if step == "finish" and not dry:  # the lesson goes on after these parts: their gist is done (in the chat)
        ends = [int(str(g.get("part", "0-0")).split("-")[1]) for g in pk.get("gists", []) if "-" in str(g.get("part", ""))]
        if ends:
            log_events({"text_id": pk["text_id"], "events": [{"kind": "part_done", "end": max(ends)}]})
        _km_cache["v"] = None
    return {"ok": True, "saved": not dry, "dry": dry}


def pack_since(pk: dict, res: dict, marks: dict, secs: dict) -> list:
    """#150: a re-read against the last read of the same lines (an earlier package of the same text, matched by the
    line's Japanese): what he marked then and not now, still marks, and marks new now; and the time on each line."""
    rows = ((res.get("steps") or {}).get("circle") or {}).get("data") or []
    if not rows:
        return []
    now_ja = {S["ja"]: S for S in pk["sentences"]}
    best = None
    for fn in _pack_files():
        o = load_json(fn, None)
        if not o or o.get("id") == pk["id"] or o.get("text_id") != pk.get("text_id"):
            continue
        orr = load_json(_pack_result_path(None, o["id"], False), {}) or {}
        oc = ((orr.get("steps") or {}).get("circle") or {})
        if oc.get("data") and any(x["ja"] in now_ja for x in o["sentences"]) and (not best or oc.get("at", "") > best[2]):
            best = (o, orr, oc.get("at", ""))
    if not best:
        return []
    o, orr, at = best
    om, osecs = pack_marks(o, orr), {int(r.get("i", -1)): r.get("secs") for r in orr["steps"]["circle"]["data"]}
    oby = {x["ja"]: x for x in o["sentences"]}
    W = {"dk": "don't know", "ns": "not sure"}
    cleared, still, new, pace = [], [], [], []
    for r in rows:
        i = int(r.get("i", -1))
        S = next((x for x in pk["sentences"] if x["i"] == i), None)
        if not S or S["ja"] not in oby:
            continue
        OS = oby[S["ja"]]
        for j, p in enumerate(S["pieces"]):
            a, b = om.get((OS["i"], j)), marks.get((i, j))
            if a and not b:
                lk = [c for c in (r.get("look") or []) if c in p["s"]]  # #153: cleared, but he looked a kanji of it up
                cleared.append(f"{p['s']} (s{i}, was {W[a]}{', looked up ' + ''.join(lk) if lk else ''})")
            elif a and b:
                still.append(f"{p['s']} (s{i}, {W[a]} → {W[b]})" if a != b else f"{p['s']} (s{i}, {W[b]})")
            elif b:
                new.append(f"{p['s']} (s{i}, {W[b]})")
        if osecs.get(OS["i"]) and secs.get(i):
            pace.append(f"s{i} {osecs[OS['i']]} → {secs[i]} s")
    L = [f"## Since the last read ({o['id']}, circled {at[:10]})", "",
         f"- lines read again so far: {len(pace) or len(rows)} of {len(o['sentences'])}",
         f"- marked then, clear now ({len(cleared)}): {' · '.join(cleared) or '-'}",
         f"- still marked ({len(still)}): {' · '.join(still) or '-'}",
         f"- marked now, clear then ({len(new)}): {' · '.join(new) or '-'}"]
    if pace:
        L.append(f"- time per line, then → now: {' · '.join(pace)}")
    return L + [""]


CIRCLE_SKIP_POS = ("助詞", "助動詞", "記号", "補助記号", "接尾辞", "接頭辞")


def pack_marked_events(pk: dict, marks: dict) -> list:
    """#171: marked pieces -> review items ("dk" don't know and "ns" not sure alike): content words only, a verb or
    adjective by its dictionary form, the meaning the first dictionary sense, via "circle" with the mark kept."""
    S = {s["i"]: s for s in pk.get("sentences") or []}
    seen, ev = set(), []
    for (i, j), m in sorted(marks.items()):
        pcs = (S.get(i) or {}).get("pieces") or []
        if j < 0 or j >= len(pcs):
            continue
        pc = pcs[j]
        if pc.get("pos") in CIRCLE_SKIP_POS or not pc.get("s"):
            continue
        lem = str(pc.get("lemma") or "")
        ja = lem if lem and pc.get("pos") in ("動詞", "形容詞") else pc["s"]
        if ja in seen:
            continue
        seen.add(ja)
        rd = str(pc.get("r") or "")
        if ja != pc["s"]:
            rd = "".join(_token_reading(w) for w in TAGGER(ja)) if TAGGER else ""
        gl = str(pc.get("en") or "")
        gl = gl.split(":", 1)[1] if ":" in gl else gl
        gl = re.sub(r"^\s*1\)\s*", "", gl.split("|")[0]).strip()
        ev.append({"kind": "word", "ja": ja, "reading": rd, "en": gl[:80], "ok": False, "unaided": False, "via": "circle",
                   "mark": m, "sentence": i})
    return ev


def pack_marks(pk: dict, res: dict) -> dict:
    """{(sentence, piece index): "dk" | "ns"} from the circle step."""
    out = {}
    for row in ((res.get("steps") or {}).get("circle") or {}).get("data") or []:
        for j, m in (row.get("marks") or {}).items():
            out[(int(row.get("i", -1)), int(j))] = m
    return out


def pack_return(pk: dict, res: dict, dry: bool = False) -> str:
    """The return package (markdown), for the chat: surprises first."""
    S = {s["i"]: s for s in pk["sentences"]}
    steps = res.get("steps") or {}
    marks = pack_marks(pk, res)
    circled_rows = {int(r.get("i", -1)) for r in ((steps.get("circle") or {}).get("data") or [])}
    content = lambda p: p["pos"] not in ("助詞", "助動詞") and p["core"] is None
    chosen = res.get("chosen") or []
    nr = lambda name: "- (not in this session)" if chosen and name not in chosen else "- (not reached)"
    L = [f"# Return package: {pk['title']} ({pk['id']}){'  [DRY RUN]' if dry else ''}", "",
         f"Started {res.get('started', '-')} · finished {res.get('finished', 'not yet')}"
         + (f" · {res['minutes']} min" if res.get("minutes") else "")
         + f" · steps done: {', '.join(steps) or 'none'}", ""]
    # ---- surprises
    sur = []
    for (i, j), m in sorted(marks.items()):
        p = S.get(i, {}).get("pieces", [])[j] if i in S and j < len(S[i]["pieces"]) else None
        if p and p["pred"] == "known":
            sur.append(f"- predicted KNOWN, circled {'DON\'T KNOW' if m == 'dk' else 'not sure'}: {p['s']} (s{i})")
    for r in ((steps.get("spot") or {}).get("data") or []):
        if r.get("pred") == "known" and (r.get("got") != "right" or r.get("guessed")):
            sur.append(f"- predicted KNOWN, spot check {r.get('got')}{' (guessed)' if r.get('guessed') else ''}: {r.get('piece')} (s{r.get('s')})")
        if r.get("pred") == "half" and r.get("got") == "right" and not r.get("guessed"):
            sur.append(f"- predicted half, spot check right: {r.get('piece')} (s{r.get('s')})")
    for r in ((steps.get("core") or {}).get("data") or []):
        if r.get("got") == "lost it":
            c = pk["core"][int(r.get("c", 0))]
            sur.append(f"- a word he FOUND in the chat, lost: {''.join(c['pieces'])} ({c['read']})")
    secs = {int(r.get("i", -1)): r.get("secs") for r in ((steps.get("circle") or {}).get("data") or [])}
    ens = {int(r.get("i", -1)): r.get("en") for r in ((steps.get("circle") or {}).get("data") or [])}
    backs = {int(r.get("i", -1)): r.get("back") for r in ((steps.get("circle") or {}).get("data") or [])}
    looks = {int(r.get("i", -1)): r.get("look") or [] for r in ((steps.get("circle") or {}).get("data") or [])}
    # #117 (Tutor chat request 3): a line passed faster than it can be read (under 1 s per 8 characters, at least 4 s)
    # says little: its non-circles are listed apart as weak, not as surprises (s0 of his first run: 8 s, 110 characters)
    quick = {i for i in circled_rows if i in S and (secs.get(i) or 0) < max(4, len(S[i]["ja"]) / 8)}
    weak = []
    for i in sorted(circled_rows):
        unk = [p["s"] for j, p in enumerate(S.get(i, {}).get("pieces", [])) if content(p) and p["pred"] == "unknown" and (i, j) not in marks]
        if unk and i in quick:
            weak.append(f"- s{i} passed quickly ({secs.get(i, '?')} s for {len(S[i]['ja'])} characters): not circled, predicted unknown: {' '.join(unk)}")
        elif unk:
            sur.append(f"- predicted UNKNOWN, not circled, s{i} ({secs.get(i, '?')} s on the line): {' '.join(unk)}")
    L += ["## Surprises (where my predictions were wrong)", ""] + (sur or ["- none so far"]) + [""]
    L += pack_since(pk, res, marks, secs)
    if weak:
        L += ["## Weak evidence (lines passed too fast to count)", ""] + weak + [""]
    # ---- circled
    L += ["## Circled (don't know / not sure)", ""]
    for i in sorted(circled_rows):
        if i not in S:
            continue
        dk = [p["s"] for j, p in enumerate(S[i]["pieces"]) if marks.get((i, j)) == "dk"]
        ns = [p["s"] for j, p in enumerate(S[i]["pieces"]) if marks.get((i, j)) == "ns"]
        enx = {"hidden": " · read without the English", "seen": " · English seen"}.get(ens.get(i), "")  # #151
        enx += f" · went back to it {backs[i]}×" if backs.get(i) else ""  # #152
        enx += f" · looked up: {''.join(looks[i])}" if looks.get(i) else ""  # #153
        L.append(f"- s{i} ({secs.get(i, '?')} s{enx}): don't know: {' '.join(dk) or '-'} · not sure: {' '.join(ns) or '-'}")
    if not circled_rows:
        L.append(nr("circle"))
    L.append("")
    # ---- spot checks
    L += ["## Spot checks", ""]
    for r in ((steps.get("spot") or {}).get("data") or []):
        L.append(f"- s{r.get('s')} {r.get('piece')} (predicted {r.get('pred')}): {r.get('got')}{' · guessed' if r.get('guessed') else ''}")
    if not steps.get("spot"):
        L.append(nr("spot"))
    L.append("")
    # ---- core
    L += ["## The core (his reads)", ""]
    for r in ((steps.get("core") or {}).get("data") or []):
        c = pk["core"][int(r.get("c", 0))]
        L.append(f"- {''.join(c['pieces'])} ({c['read']}): {r.get('got')}")
    if not steps.get("core"):
        L.append(nr("core"))
    L.append("")
    # ---- listening
    L += ["## Listening", ""]
    for r in ((steps.get("listen") or {}).get("data") or []):
        if r.get("mode") == "hear":  # #117: heard, then seen; his own call on how much came through by ear
            L.append(f"- caught by ear: {r.get('got') or '?'}{' · heard ' + str(r['replays'] + 1) + ' times' if r.get('replays') else ''} · line: {r.get('ja', '')[:30]}")
            continue
        if "chunks" in r:  # #117: said back in pieces (halves / chunks); the whole line only if every piece landed
            ps = " | ".join(f"{c.get('score', 0)}% {c.get('ja', '')} -> {c.get('said', '') or '(nothing)'}{' [MIC WRONG]' if c.get('mic') else ''}" for c in r["chunks"])
            w = r.get("whole")
            L.append(f"- s{r.get('i')} {r.get('mode')}{' x' + str(r['hearings']) if (r.get('hearings') or 1) > 1 else ''}: {ps} · whole line: "
                     + (f"{w.get('score', 0)}% -> {w.get('said', '')}" if w else "not tried (a piece missed)" if len(r["chunks"]) > 1 else "(one piece)"))
            continue
        L.append(f"- {r.get('score', 0)}% · missing: {' '.join(r.get('miss') or []) or '-'} · off: {' '.join(r.get('off') or []) or '-'}"
                 f"{' · MIC WRONG (his flag)' if r.get('mic') else ''} · said: {r.get('said', '')} · line: {r.get('ja', '')[:30]}")
    if not steps.get("listen"):
        L.append(nr("listen"))
    L.append("")
    cl = (steps.get("close") or {}).get("data") or {}
    L += ["## Close", ""] + ([nr("close")] if not steps.get("close") and chosen and "close" not in chosen
                             else [f"- {pk.get('close', '')}", f"- his answer: {cl.get('text') or '(none)'}"]) + [""]
    if res.get("remarks"):
        L += ["## His remarks", ""] + [f"- ({r['during']}) {r['text']}" for r in res["remarks"]] + [""]
    return "\n".join(L)


# ---------------------------------------------------------------- session plans: the chat drives the day (#117)
# Today stays one button ("make it easy to get rolling"); plans are
# "dynamic ... but don't overcommit" (notes/toolbox_direction.md). The Tutor chat writes plans/<id>.plan.json: a
# priority in a sentence and a short list of tool steps, each with its own settings. While one is unfinished, Today
# plays it instead of the fixed spine. Every step's start and end are marked; plans/<id>.return.md is rewritten each
# time (his notes first, then each step with what happened in it), and the chat reads it first. Format:
# notes/plan_format.md. Dry runs (?dry=1) mark plans/<id>.dry.result.json and never the record.
PLAN_TOOLS = {"warm": ("Hear & say", 4), "ear": ("Quick questions", 3), "pack": ("Story", 15), "talk": ("Talk", 5),
              "review": ("Review", 6), "lesson": ("Lesson", 15), "check": ("Where am I?", 12), "recall": ("Say it from the English", 8),
              "net": ("The net: which words are close", 10), "chat": ("With Claude, in the chat", 15),
              "clerk": ("Clerk lines at full speed", 6),
              "line": ("Finish the line", 8)}


def plans_dir(d: dict = None) -> str:
    return os.path.join(LEARNERS, *learner(d), "plans")


def _plan_result_path(d: dict, pid: str, dry: bool) -> str:
    return os.path.join(plans_dir(d), pid + (".dry" if dry else "") + ".result.json")


def plan_load(d: dict, pid: str):
    pid = re.sub(r"[^\w.-]", "", str(pid or ""))
    pl = load_json(os.path.join(plans_dir(d), pid + ".plan.json"), None) if pid else None
    if pl:
        pl["id"] = pid
    return pl


def plan_done_today(d: dict, dry: bool, day: str, pl, done_steps: list) -> dict:
    """#171 / request 10: the done chips of the plan steps that ended today, by their own titles, from every plan file:
    the played plan is finished and no longer active, and the next one (already written) has none ended yet (12-16:
    with 16c written, the closed day showed ✓ Story · ✓ Review again)."""
    rows, tools = [], set()
    base = plans_dir(d)
    for f in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        if not f.endswith(".plan.json"):
            continue
        q = plan_load(d, f[:-len(".plan.json")])
        res = (load_json(_plan_result_path(d, q["id"], dry), {}) or {}) if q and q.get("steps") else {}
        for k, v in (res.get("steps") or {}).items():
            if v.get("end") and day_of(v["end"]) == day and k.isdigit() and int(k) < len(q["steps"]):
                s = q["steps"][int(k)]
                rows.append((v["end"], s.get("title") or PLAN_TOOLS.get(s.get("tool"), ("",))[0]))
                tools.add(s.get("tool"))
    return {"done_steps": [t for _, t in sorted(rows)], "plan_tools": sorted(t for t in tools if t)}


# ---------------------------------------------------------------- tired: step down, don't stop (#188, to_build 25 A)
# His words 12-16: "…". A Tired button
# on every step (and 疲れた / "tired" by voice) logs the press and offers: the day's low-power plan (power: low) if one
# is waiting, or the same work easier, or as is. Easier (the Tutor chat, 12-16) = higher success and nothing new, never
# a changed measurement; it lasts the rest of the session (until the day closes or "back to normal"). Rows made while
# it is on carry eased: true. The paused plan never comes back by itself: Home offers "Pick up" as a small button.
def eased_file(d: dict) -> str:
    dry = bool((d or {}).get("dry")) or bool(sim_run())
    return os.path.join(LEARNERS, *learner(d), "eased.dry.json" if dry else "eased.json")


def eased_state(d: dict) -> dict:
    s = load_json(eased_file(d), {}) or {}
    return s if s.get("day") == day_of() else {}


def eased_on(d: dict) -> bool:
    return bool(eased_state(d).get("on"))


def eased_tag(d: dict) -> dict:
    return {"eased": True} if eased_on(d) else {}


def tired_press(d: dict) -> dict:
    """d: action (press / low / easier / asis / normal / pickup), by (button / voice), plan, step, block, title."""
    act = str(d.get("action") or "press")
    if act not in ("press", "low", "easier", "asis", "normal", "pickup"):
        return {"error": "unknown action"}
    dry = bool(d.get("dry")) or bool(sim_run())
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "day": day_of(), "action": act,
           "by": str(d.get("by") or "button")[:10], "plan": str(d.get("plan") or ""),
           "step": int(d["step"]) if str(d.get("step", "")).isdigit() else None,
           "block": str(d.get("block") or "")[:20], "title": str(d.get("title") or "")[:100], "where": str(d.get("where") or "")[:40]}
    fn = os.path.join(LEARNERS, *learner(d), "tired.dry.jsonl" if dry else "tired.jsonl")
    s = eased_state(d)
    if act in ("low", "easier"):
        s = {**s, "day": day_of(), "on": True, "since": s.get("since") or row["at"]}
        if act == "low" and row["plan"]:
            s["paused"] = row["plan"]
    elif act == "normal":
        s = {**s, "day": day_of(), "on": False}
    elif act == "pickup":
        s = {**s, "day": day_of()}
        s.pop("paused", None)
    with lock:
        with open(fn, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if act not in ("press", "asis"):
            save_json(eased_file(d), s)
    return {"ok": True, "eased": bool(s.get("on")), "paused": s.get("paused"), "dry": dry}


def tired_rows(d: dict, dry: bool = False) -> list:
    return _jsonl(os.path.join(LEARNERS, *learner(d), "tired.dry.jsonl" if dry else "tired.jsonl"))


def eased_windows(d: dict, dry: bool = False) -> list:
    """[(from, to)] when easier was on: from easier/low to back-to-normal or the day's end."""
    out, on = [], None
    for r in tired_rows(d, dry):
        if on and r.get("day") != on[:10] and r.get("day"):
            out.append((on, on[:10] + "T23:59:59"))
            on = None
        if r.get("action") in ("easier", "low") and not on:
            on = r["at"]
        elif r.get("action") == "normal" and on:
            out.append((on, r["at"]))
            on = None
    if on:
        out.append((on, on[:10] + "T23:59:59"))
    return out


def tired_lines(rows: list) -> list:
    WHAT = {"press": "pressed Tired", "low": "went to the low-power block", "easier": "chose: keep going, easier",
            "asis": "chose: keep going as is", "normal": "pressed: back to normal", "pickup": "picked the paused plan back up"}
    return [f"- {r['at'][11:16]} {WHAT.get(r.get('action'), r.get('action'))}"
            f"{' (by voice)' if r.get('by') == 'voice' else ''}"
            f"{' · in: ' + (r.get('title') or r.get('block')) if r.get('action') == 'press' and (r.get('title') or r.get('block')) else ''}"
            f"{' · plan ' + r['plan'] + ' step ' + str(r['step'] + 1) if r.get('action') == 'press' and r.get('plan') and r.get('step') is not None else ''}"
            for r in rows]


def low_plan(d: dict, dry: bool, exclude: str = ""):
    """The day's low-power plan with steps left: (plan, result, left) or None."""
    for pl, res, left in plans_open(d, dry):
        if pl.get("power") == "low" and pl["id"] != exclude and plan_when(d, pl, left, day_of(), "") == "today":
            return pl, res, left
    return None


def plans_open(d: dict, dry: bool) -> list:
    out, base = [], plans_dir(d)
    if not os.path.isdir(base):
        return out
    for f in sorted(os.listdir(base)):
        if not f.endswith(".plan.json"):
            continue
        pl = plan_load(d, f[:-len(".plan.json")])
        if not pl or not pl.get("steps") or pl.get("retired"):
            continue
        res = load_json(_plan_result_path(d, pl["id"], dry), {}) or {}
        if res.get("finished"):
            continue
        ended = {k for k, v in (res.get("steps") or {}).items() if v.get("end")}
        left = [i for i, s in enumerate(pl["steps"]) if str(i) not in ended and s.get("tool") in PLAN_TOOLS]
        if left:
            out.append((pl, res, left))
    return out


# ---------------------------------------------------------------- his own media: clips and "finish the line" (#190)
# to_build 26 (the Tutor chat): recall cued by a show the learner knows well. A show lives in the
# learner's media/<show>/ folder: media.json (title, video path pattern with {ep}, subtitle pattern, audio language)
# and its Japanese .ass files. A clip is a caption line's audio, cut from his own file by its times (ffmpeg, local, no
# download) and cached in media/<show>/clips/. The step plays the clip up to a cut, he says what comes next, the net's
# judge reads it, then the rest plays and the line shows. The target and the line reach the page only after he answers.
LINE_PAD = 0.1   # seconds of audio kept before a caption's start (captions can lead the voice slightly)
LINE_TAIL = 0.35  # and after its end
_LINE_ITEMS = {}  # id -> resolved item (filled when Today builds a line step)


def media_dir(d: dict, show: str) -> str:
    return os.path.join(LEARNERS, *learner(d), "media", re.sub(r"[^\w-]", "", show or "")[:40])


def media_cfg(d: dict, show: str) -> dict:
    return load_json(os.path.join(media_dir(d, show), "media.json"), {}) or {}


def media_default(d: dict = None) -> str:
    """The learner's show when a plan names none: the only folder in media/ with a media.json, else ""."""
    base = os.path.join(LEARNERS, *learner(d), "media")
    shows = sorted(f for f in os.listdir(base) if os.path.isfile(os.path.join(base, f, "media.json"))) if os.path.isdir(base) else []
    return shows[0] if len(shows) == 1 else ""


def ffmpeg_bin(name: str = "ffmpeg") -> str:
    p = shutil.which(name)
    if p:
        return p
    for base in (os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links"), os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")):
        hits = sorted(glob.glob(os.path.join(base, "**", name + ".exe"), recursive=True))
        if hits:
            return hits[0]
    return ""


def _ass_t(s: str) -> float:
    h, m, sec = str(s).strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def ass_lines(d: dict, show: str, ep: int) -> list:
    """The Default-style caption lines of one episode: [{i, start, end, text, speaker, cont}] (NFKC; tags and line
    breaks dropped; a speaker name in （） at the start is split off; ➡ at the end = the line continues)."""
    cfg = media_cfg(d, show)
    fn = os.path.join(media_dir(d, show), (cfg.get("subs") or "ep{ep:02d}.jp.ass").format(ep=int(ep)))
    out = []
    if not os.path.isfile(fn):
        return out
    for ln in open(fn, encoding="utf-8-sig", errors="replace"):
        if not ln.startswith("Dialogue:"):
            continue
        f = ln[len("Dialogue:"):].split(",", 9)
        if len(f) < 10 or f[3].strip() != "Default":
            continue
        t = unicodedata.normalize("NFKC", re.sub(r"\{[^}]*\}", "", f[9]).replace("\\N", "").replace("\\n", "").strip())
        m = re.match(r"^[(（]([^)）]{1,12})[)）]\s*", t)
        sp = m.group(1) if m else ""
        t = t[m.end():] if m else t
        cont = t.endswith("➡")
        t = t.rstrip("➡ ").strip()
        if not t:
            continue
        s0, e0 = round(_ass_t(f[1]), 2), round(_ass_t(f[2]), 2)
        prev = out[-1] if out else None
        if prev and prev["start"] == s0 and prev["end"] == e0 and not sp and not prev["cont"]:
            prev["text"] += t  # two rows of one caption (top, then bottom): one line; a row naming a speaker is a new line
            prev["cont"] = cont
            continue
        out.append({"i": len(out), "start": s0, "end": e0, "text": t, "speaker": sp, "cont": cont})
    return out


def _secs(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    return _ass_t(s) if ":" in s else float(s)


def line_kana(t: str) -> str:
    if not TAGGER:
        return hira(t)
    return "".join(hira(getattr(w.feature, "kana", "") or "") if getattr(w.feature, "kana", "") not in ("", "*") else hira(w.surface) for w in TAGGER(t))


def line_resolve(d: dict, show: str, it: dict) -> dict:
    """A plan item {ep, start, end, cut, target, note, find} -> the clip's line(s), target, where the cut falls."""
    ep = int(it.get("ep") or 0)
    L = ass_lines(d, show, ep)
    if not L:
        return {"error": f"ep {ep}: no captions"}
    s, e = _secs(it.get("start")), _secs(it.get("end"))
    if s is None and it.get("find"):  # a piece of the line's text instead of its times
        hit = next((x for x in L if str(it["find"]) in x["text"]), None)
        if hit:
            s, e = hit["start"], hit["end"]
    if s is None:
        return {"error": f"ep {ep}: no line found"}
    if e is None or e <= s:
        e = next((x["end"] for x in L if abs(x["start"] - s) < 0.05), s + 4)
    lines = [x for x in L if x["start"] < e - 0.05 and x["end"] > s + 0.05]
    pick = str(it.get("target") or it.get("find") or "").strip()
    if len(lines) > 1 and pick and any(pick in x["text"] for x in lines):  # two speakers at once: the one with the target
        lines = [x for x in lines if pick in x["text"]][:1]
    while lines and lines[-1]["cont"]:  # a line that goes on (➡): take the next one too
        nxt = next((x for x in L if x["i"] == lines[-1]["i"] + 1), None)
        if not nxt or nxt in lines:
            break
        lines.append(nxt)
        e = max(e, nxt["end"])
    text = "".join(x["text"] for x in lines)
    target = str(it.get("target") or "").strip()
    cut = it.get("cut")
    before = cut if isinstance(cut, str) and not re.fullmatch(r"[\d.]+", cut) else (text[:text.find(target)] if target and target in text else "")
    item = {"show": show, "ep": ep, "start": round(s, 2), "end": round(e, 2), "text": text, "target": target,
            "kana": str(it.get("kana") or "") or line_kana(target), "note": str(it.get("note") or "")[:200],
            "speaker": next((x["speaker"] for x in lines if x["speaker"]), ""), "before": before,
            "cut": float(cut) if isinstance(cut, (int, float)) or (isinstance(cut, str) and re.fullmatch(r"[\d.]+", cut)) else None}
    item["id"] = hashlib.sha1(f"{show}|{ep}|{item['start']}|{item['end']}|{target}|{before}".encode()).hexdigest()[:10]
    return item


def line_args(a) -> dict:
    a = a if isinstance(a, dict) else {}
    its = [x for x in (a.get("items") or []) if isinstance(x, dict)][:60]
    n = a.get("n")
    return {"show": str(a.get("show") or media_default())[:40], "items": its,
            "n": max(1, min(60, int(n))) if str(n or "").isdigit() else len(its)}


def line_file(d: dict) -> str:
    return os.path.join(LEARNERS, *learner(d), "line.jsonl")


def line_done_ids(d: dict, plan: str, step) -> set:
    return {r.get("id") for r in _jsonl(line_file(d)) if r.get("plan") == plan and str(r.get("step")) == str(step)}


def line_items(d: dict, a: dict, plan: str = "", step=None) -> dict:
    """A plan step's items, resolved, minus the ones already answered in it. The page gets no target or line text."""
    la = line_args(a)
    done = line_done_ids(d, plan, step) if plan else set()
    out, bad = [], []
    for it in la["items"]:
        r = line_resolve(d, la["show"], it)
        if r.get("error"):
            bad.append(r["error"])
            continue
        _LINE_ITEMS[r["id"]] = r
        if r["id"] not in done:
            out.append({k: r[k] for k in ("id", "ep", "note", "speaker")} | {"dur": round(r["end"] - r["start"], 1)})
    return {"show": la["show"], "title": media_cfg(d, la["show"]).get("title", la["show"]),
            "items": out[:max(0, la["n"] - len(done))], "missing": bad}


def line_item(d: dict, iid: str) -> dict:
    if iid not in _LINE_ITEMS:  # after a restart: rebuild from the plans
        base = plans_dir(d)
        for f in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            pl = plan_load(d, f[:-len(".plan.json")]) if f.endswith(".plan.json") else None
            for s in (pl or {}).get("steps") or []:
                if s.get("tool") == "line":
                    line_items(d, s.get("args") or {})
    return _LINE_ITEMS.get(iid) or {}


def line_clip(d: dict, it: dict) -> str:
    """The clip's wav (24 kHz mono), cut once from his file and cached."""
    md = media_dir(d, it["show"])
    fn = os.path.join(md, "clips", f"ep{it['ep']:02d}_{int(it['start'] * 100)}_{int(it['end'] * 100)}.wav")
    if os.path.isfile(fn) and os.path.getsize(fn) > 1000:
        return fn
    cfg = media_cfg(d, it["show"])
    video = (cfg.get("video") or "").format(ep=it["ep"])
    if not video or not os.path.isfile(video):
        raise RuntimeError(f"episode {it['ep']}'s file can't be reached (is the drive or share with the videos connected?)")
    ff = ffmpeg_bin()
    if not ff:
        raise RuntimeError("ffmpeg is not found")
    lang = cfg.get("audio_lang") or "jpn"
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    sfn = os.path.join(md, "streams.json")  # the episode's first audio track in that language, found once
    streams = load_json(sfn, {}) or {}
    key = f"{it['ep']}|{lang}"
    if key not in streams:
        pr = subprocess.run([ffmpeg_bin("ffprobe"), "-v", "error", "-select_streams", "a", "-show_entries",
                             "stream=index:stream_tags=language", "-of", "csv=p=0", video], capture_output=True, text=True, timeout=60)
        idx = next((ln.split(",")[0] for ln in pr.stdout.splitlines() if ln.strip().endswith("," + lang)), None)
        if idx is None:
            raise RuntimeError(f"no {lang} audio in episode {it['ep']}")
        streams[key] = int(idx)
        save_json(sfn, streams)
    s0 = max(0.0, it["start"] - LINE_PAD)
    p = subprocess.run([ff, "-v", "error", "-y", "-ss", f"{s0:.2f}", "-i", video, "-t", f"{it['end'] + LINE_TAIL - s0:.2f}",
                        "-map", f"0:{streams[key]}", "-ac", "1", "-ar", "24000", fn], capture_output=True, timeout=90)
    if p.returncode or not os.path.isfile(fn):
        raise RuntimeError("the clip could not be cut: " + p.stderr.decode("utf-8", "replace")[-200:])
    return fn


def line_cut(d: dict, it: dict, fn: str) -> float:
    """Seconds into the clip where the cut falls: the plan's number (from the caption start), else the target's first
    word by the listener's word times on the clip (cached beside it), else by the share of sounds before it."""
    if it.get("cut") is not None:
        return it["cut"] + LINE_PAD
    side = fn[:-4] + ".json"
    allc = load_json(side, {}) or {}
    info = allc.get(it["id"]) if isinstance(allc.get(it["id"]), dict) else {}  # per item: one clip, several targets
    with wave.open(fn) as w:
        dur = w.getnframes() / w.getframerate()
    if it["before"] and "cut" not in info:
        info["cut"], info["by"] = None, "share"
        try:
            st = hear_state()
            if not (st and st.get("ready")):
                info["why"] = "listener not ready"
            else:
                import numpy as np
                with wave.open(fn) as w:
                    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
                b16 = np.interp(np.arange(0, len(a), 1.5), np.arange(len(a)), a).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as o:
                    o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(b16.tobytes())
                req = urllib.request.Request(HEAR + "/", json.dumps({"wav": base64.b64encode(buf.getvalue()).decode(), "lang": "ja", "both": False}).encode(),
                                             {"Content-Type": "application/json"})
                ws = (json.loads(urllib.request.urlopen(req, timeout=30).read()).get("ja") or {}).get("words") or []
                want, acc, bounds = len(say_kana(it["before"])), 0, []
                for w in ws:  # each word's start, with how many sounds came before it
                    if w.get("s") is not None:
                        bounds.append((acc, float(w["s"])))
                    acc += len(say_kana(w.get("w", "")))
                if bounds:  # the boundary nearest the sounds before the cut (a tie: the later one)
                    _, s_cut = min(bounds, key=lambda x: (abs(x[0] - want), -x[0]))
                    info["cut"], info["by"] = round(max(0.2, s_cut - 0.08), 2), "words"  # early rather than late: a late cut gives away the first sound
        except Exception as e:  # noqa: BLE001
            info["why"] = str(e)[:120]
        if info.get("cut") or info.get("why") != "listener not ready":  # tried with the listener: keep, even a miss
            save_json(side, {**{k: v for k, v in allc.items() if isinstance(v, dict)}, it["id"]: info})
    if info.get("cut") and 0.2 < info["cut"] < dur - 0.2:
        return info["cut"]
    k_all, k_before = len(say_kana(it["text"])) or 1, len(say_kana(it["before"]))
    span = it["end"] - it["start"]
    return round(LINE_PAD + span * k_before / k_all, 2) if it["before"] else round(LINE_PAD + span * 0.6, 2)


def line_audio(d: dict, iid: str, part: str) -> bytes:
    it = line_item(d, iid)
    if not it:
        raise RuntimeError("no such line (open Today again)")
    fn = line_clip(d, it)
    with wave.open(fn) as w:
        sr, ch, sw, fr = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())
    step = ch * sw
    if part in ("head", "tail"):
        k = int(line_cut(d, it, fn) * sr) * step
        fr = fr[:k] if part == "head" else fr[k:]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as o:
        o.setnchannels(ch); o.setsampwidth(sw); o.setframerate(sr); o.writeframes(fr)
    return buf.getvalue()


def line_judge(d: dict) -> dict:
    """His answer to one line -> the net's judge on the target (any inflection), or his reading holding the target's
    sounds; then the line itself, for the page to show."""
    it = line_item(d, str(d.get("id") or ""))
    if not it:
        return {"error": "no such line (open Today again)"}
    reveal = {"line": it["text"], "target": it["target"], "before": it["before"], "speaker": it["speaker"], "ep": it["ep"],
              "at": f"{int(it['start'] // 60)}:{int(it['start'] % 60):02d}"}
    if d.get("idk"):
        return {"verdict": "idk", **reveal}
    r = net_judge({"wav": d.get("wav"), "typed": d.get("typed"), "show": it["target"], "kana": it["kana"], "dry": d.get("dry")})
    if r.get("error") and not r.get("verdict"):
        return r
    heard = say_kana(r.get("ja") or r.get("typed") or str(d.get("typed") or ""))
    tk = say_kana(it["kana"]) if it["kana"] else ""
    if r.get("verdict") != "match" and tk and (heard.startswith(tk) or (len(tk) >= 4 and tk in heard)):
        r["verdict"], r["by_sound"] = "match", True
    return {**{k: r.get(k) for k in ("verdict", "ja", "en", "ja_all", "onset_s", "word_s", "clip", "rival", "by_sound")}, **reveal}


def line_save(d: dict) -> dict:
    it = line_item(d, str(d.get("id") or ""))
    tries = [{k: t.get(k) for k in ("verdict", "ja", "typed", "latency_ms", "onset_s", "word_s", "clip", "replays", "rival", "by_sound")}
             for t in (d.get("tries") or []) if isinstance(t, dict)][:6]
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "plan": str(d.get("plan") or "")[:40], "step": d.get("step"),
           "id": str(d.get("id") or "")[:12], "show": it.get("show"), "ep": it.get("ep"), "start": it.get("start"), "end": it.get("end"),
           "target": it.get("target"), "tries": tries, "replays": int(d.get("replays") or 0),
           "first": tries[0]["verdict"] if tries else "", "final": tries[-1]["verdict"] if tries else "", **eased_tag(d)}
    if d.get("dry") or sim_run():
        return {"ok": True, "dry": True, "row": row}
    with lock:
        with open(line_file(d), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + chr(10))
    return {"ok": True, "saved": True}


def line_lines(rows: list) -> list:
    if not rows:
        return ["- no lines answered"]
    c = collections.Counter(r.get("first") for r in rows)
    out = [f"- {len(rows)} lines · first try: " + " · ".join(f"{k or 'none'} {v}" for k, v in c.most_common())]
    for r in rows:
        t0 = (r.get("tries") or [{}])[0]
        lat = t0.get("latency_ms")
        out.append(f"  - ep {r.get('ep')} {int((r.get('start') or 0) // 60)}:{int((r.get('start') or 0) % 60):02d} · {r.get('target')} · "
                   f"{r.get('first')}{' (by its sounds)' if t0.get('by_sound') else ''}"
                   f"{f' · {lat / 1000:.1f} s' if isinstance(lat, (int, float)) else ''}"
                   f"{' · said: ' + (t0.get('ja') or t0.get('typed') or '') if (t0.get('ja') or t0.get('typed')) else ''}"
                   f"{' · ' + str(r['replays']) + ' replays' if r.get('replays') else ''}{' · eased' if r.get('eased') else ''}")
    return out


def plan_active(d: dict = None, dry: bool = False):
    """(plan, result, step indexes not ended) for the first plan (by file name) with a step left; else (None, {}, []).
    #188: while he stepped down to the low-power block (Tired), that plan comes first."""
    es = eased_state(dict(d or {}, dry=dry))
    if es.get("paused"):
        lp = low_plan(d, dry, exclude=es["paused"])
        if lp:
            return lp
    base = plans_dir(d)
    if not os.path.isdir(base):
        return None, {}, []
    for f in sorted(os.listdir(base)):
        if not f.endswith(".plan.json"):
            continue
        pl = plan_load(d, f[:-len(".plan.json")])
        if not pl or not pl.get("steps") or pl.get("retired"):
            continue
        res = load_json(_plan_result_path(d, pl["id"], dry), {}) or {}
        if res.get("finished"):
            continue
        ended = {k for k, v in (res.get("steps") or {}).items() if v.get("end")}
        left = [i for i, s in enumerate(pl["steps"]) if str(i) not in ended and s.get("tool") in PLAN_TOOLS]  # a misspelled tool never blocks the plan
        if left:
            return pl, res, left
    return None, {}, []


def net_saved_items(d: dict, pid: str, step) -> set:
    """#145: the words of a plan's net step that have a saved row (net.jsonl)."""
    return {r.get("item") for r in _jsonl(os.path.join(LEARNERS, *learner(d), "net.jsonl"))
            if r.get("plan") == pid and str(r.get("step")) == str(step)}


def plan_step_open(d: dict, pl: dict, i: int, spent: float = 0, since: str = "") -> bool:
    """#145: a net step is done only when every one of its words has a saved row. Opening it and leaving (a reload, Home,
    an old tab) used to end it: three nets on 12-14 closed with 0 or 1 of 8 words saved and Today moved on.
    #146: a review step is done when nothing is due or its planned minutes are spent (12-15: the model was down, review
    ended after 30 s and showed as done)."""
    s = pl["steps"][i]
    if s.get("tool") == "pack":  # #150: left part way, the story step stays open; it resumes at the next line
        return bool(pack_left(d, s))
    if s.get("tool") == "review":
        want = float(s.get("minutes") or PLAN_TOOLS["review"][1])
        # #171: one run of the words that fit, then the step is done (12-16: a 5-minute step ran three times, unannounced);
        # a run under a minute (the model was down, #146) leaves it open
        # #178: done by words answered, not by minutes open (12-16: the review screen sat open 62.8 min with nothing
        # answered; the step ended, Home said the day was done and offered the report)
        p = progress()
        if not due_items(p, d=d):
            return False
        n_want = max(1, int(want * 60 // review_pace(d)))
        answered = sum(1 for it in p["items"].values() for m in it.get("met") or []
                       if m.get("via") == "review" and since and str(m.get("at", "")) >= since)
        return spent < min(1.0, want * 0.8) or answered < n_want
    if s.get("tool") == "talk" and (s.get("args") or {}).get("mode") == "scene":  # #15: open until every run is kept
        return scene_runs_done(d, pl["id"], i) < scene_args(s.get("args"))["runs"]
    if s.get("tool") == "line":  # #190: open until its lines are answered
        la = line_args(s.get("args"))
        return len(line_done_ids(d, pl["id"], i)) < min(la["n"], len(la["items"]))
    if s.get("tool") == "clerk":  # #182: open until its n lines are answered
        return clerk_done(d, pl["id"], i) < clerk_args(s.get("args"))["n"]
    if s.get("tool") == "talk" and (s.get("args") or {}).get("mode") == "ramble":  # #172: open until n rambles are kept
        return ramble_done(d, pl["id"], i) < ramble_args(s.get("args"))["n"]
    if s.get("tool") != "net":
        return False
    items = net_items(d, dict(s.get("args") or {})).get("items") or []
    return bool(items) and not {it["id"] for it in items} <= net_saved_items(d, pl["id"], i)


def pack_left(d: dict, s: dict) -> list:
    """#150: the steps a plan's story step asked for that aren't done yet (the circle counts as done at its last line)."""
    a = dict(s.get("args") or {})
    pk = pack_get({**d, "id": a.get("pack") or "", "dry": False})
    P, R = pk.get("pack"), (pk.get("result") or {}).get("steps") or {}
    if not P:
        return []
    want = [x for x in (a.get("steps") or P.get("steps") or ["listen", "circle", "spot", "core", "close"])]
    left = [x for x in want if x not in R]
    if "circle" in want and "circle" in R and len((R["circle"] or {}).get("data") or []) < len(P["sentences"]):
        left.append("circle")
    return left


def plan_fire(d: dict) -> dict:
    """#154 (Tutor chat request 13): a trigger the chat wrote into a step met its condition. In test mode (live false)
    this record is all that happens; he sees nothing. Once per trigger and line."""
    pl = plan_load(d, d.get("plan"))
    try:
        i = int(d.get("step"))
    except (TypeError, ValueError):
        return {"ok": False}
    if not pl or not (0 <= i < len(pl.get("steps") or [])):
        return {"ok": False}
    dry = bool(d.get("dry")) or bool(sim_run())
    fn = _plan_result_path(d, pl["id"], dry)
    with lock:
        res = load_json(fn, {}) or {}
        st = res.setdefault("steps", {}).setdefault(str(i), {})
        fired = st.setdefault("fired", [])
        key = (str(d.get("trigger") or "")[:20], d.get("line"))
        if not any((x.get("trigger"), x.get("line")) == key for x in fired):
            v = d.get("values") if isinstance(d.get("values"), dict) else {}
            fired.append({"at": dt.datetime.now().isoformat(timespec="seconds"), "trigger": key[0], "line": key[1],
                          "live": bool(d.get("live")), "values": {k: v[k] for k in list(v)[:12]}})
        save_json(fn, res)
    plan_write_return(d, pl, dry)
    return {"ok": True}


def plan_mark(d: dict, row: dict) -> None:
    """A step of a plan started or ended (from day_mark: {plan, step, phase, minutes, results})."""
    pl = plan_load(d, d.get("plan"))
    try:
        i = int(d.get("step"))
    except (TypeError, ValueError):
        return
    if not pl or not (0 <= i < len(pl.get("steps") or [])):
        return
    dry = bool(d.get("dry")) or bool(sim_run())
    fn = _plan_result_path(d, pl["id"], dry)
    now = dt.datetime.now().isoformat(timespec="seconds")
    with lock:
        res = load_json(fn, {}) or {}
        res.setdefault("started", now)
        st = res.setdefault("steps", {}).setdefault(str(i), {})
        if row["phase"] == "end":
            if pl["steps"][i].get("tool") == "chat" and not d.get("chat_done"):  # #150: only his "done in chat" ends it
                st["left"] = now
                st.pop("end", None)
            elif not dry and plan_step_open(d, pl, i, float(st.get("minutes") or 0) + row["minutes"], str(st.get("start") or "")):
                st["left"] = now  # #145: left before every word was asked: still open, its remaining words come next time
                st.pop("end", None)
            else:
                st["end"] = now
            st["minutes"] = round(float(st.get("minutes") or 0) + row["minutes"], 1)
            if row.get("results"):
                st["results"] = row["results"]
            if d.get("stopped"):
                st["stopped"] = True
        else:
            st.setdefault("start", now)
            st["last_start"] = now
            if "lookup_on" in d:  # #153: was kanji lookup on when the step started
                st["lookup_on"] = bool(d.get("lookup_on"))
        if all((res["steps"].get(str(k)) or {}).get("end") for k, s in enumerate(pl["steps"]) if s.get("tool") in PLAN_TOOLS):
            res["finished"] = now
        save_json(fn, res)
    plan_write_return(d, pl, dry)


def notes_path(d: dict = None, dry: bool = False) -> str:
    return os.path.join(LEARNERS, *learner(d), "notes.dry.jsonl" if dry else "notes.jsonl")


def note_add(d: dict) -> dict:
    """His own note, from anywhere in the page (✎ Note). Kept as written, with where he was; it goes back to the chat
    in the session return, first. the tutor is where the learner makes notes."""
    txt = str(d.get("text") or "").strip()[:2000]
    if not txt:
        return {"ok": False, "error": "empty"}
    dry = bool(d.get("dry")) or bool(sim_run())
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "text": txt}
    for k in ("where", "block", "plan", "text_id", "title"):
        if d.get(k):
            row[k] = str(d[k])[:80]
    if d.get("step") is not None and str(d.get("step")).isdigit():
        row["step"] = int(d["step"])
    if d.get("sentence") is not None and str(d.get("sentence")).isdigit():
        row["sentence"] = int(d["sentence"])
    fn = notes_path(d, dry)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with lock:
        with open(fn, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pl, _, _ = plan_active(d, dry)
    if pl:
        plan_write_return(d, pl, dry)
    return {"ok": True, "saved": not dry, "dry": dry}


# ---------------------------------------------------------------- recall: chosen words from the English (#131)
# Tutor chat request #5: the words a learner recognizes but can't yet say are "the cheapest words to win", and no plan
# tool could ask chosen words from the English. A plan step {"tool": "recall", "args": {"words": [...]}} asks each
# from its English cue (the maps' `say` cue), or from a line of the story with the word blanked. "Not sure" climbs a
# ladder: the first sound, then the number of sounds, then two choices, then it is shown (heard, said back). A word
# comes back after 1, 3, then 6 others (the 🗣 drill's gaps) until it comes with no hint. Each answer is judged as the
# maps judge it (the word / another right word / one kana off / not) and kept as sound. Rows: recall.jsonl, shaped for
# the picture, which takes them once the Phase 0 gate opens (not before).
RECALL_GAPS = (1, 3, 6)
RECALL_MAX_ASKS = 4
RECALL_LEVELS = ("cold", "first sound", "how many sounds", "two choices", "shown")
SMALL_KANA = "ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ"


def _morae(kana: str) -> list:
    out = []
    for ch in kana:
        if ch in SMALL_KANA and out:
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _recall_bank():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import bands
    return bands.bank("ja")[0]


def recall_word(spec: str, words: dict = None):
    """'呼ぶ' or '月[つき]' -> the bank's word: by spelling (or a kana word by reading), the reading when given, the
    commonest when several."""
    words = words or _recall_bank()
    m = re.match(r"^\s*([^\[\]\s]+)\s*(?:\[([^\]]+)\])?\s*$", str(spec or ""))
    if not m:
        return None
    ja, kana = m.group(1), hira(m.group(2)) if m.group(2) else None
    hits = [w for w in words.values() if (w["ja"] == ja or w.get("show") == ja or (not KANJI.search(ja) and hira(w["kana"]) == hira(ja)))
            and (kana is None or hira(w["kana"]) == kana)]
    hits.sort(key=lambda w: (w.get("rank") or 99999, 0 if w["ja"] == ja else 1))
    return hits[0] if hits else None


def recall_items(d: dict, a: dict) -> dict:
    """A recall step's args -> {items, missing}. Each item: what the page needs to ask, hint and judge one word."""
    words = _recall_bank()
    specs = [str(x)[:30] for x in (a.get("words") or [])][:40]
    en_over, lines = a.get("en") or {}, a.get("lines") or {}
    story = a.get("cue") == "story"
    got, missing = [], []
    for sp in specs:
        w = recall_word(sp, words)
        if not w:
            missing.append(sp)
        else:
            got.append((sp, w))
    ids = {w["id"] for _, w in got}
    items = []
    for sp, w in got:
        kana = hira(w["kana"])
        mo = _morae(kana)
        riv = {r["id"] for r in w.get("rivals") or []}
        sense = {s.lower() for s in w.get("sense1") or []}
        ok_other = lambda x: (x["id"] != w["id"] and x["id"] not in riv and not (sense & {s.lower() for s in x.get("sense1") or []})
                              and "loan" not in (x.get("tags") or []) and hira(x["kana"]) != kana)
        # two choices: another word of the same list first (nothing new brought in), else a bank word near it in rank;
        # same part of speech, about as many sounds, never one that means the same (that would be a right answer)
        pool = [x for _, x in got if ok_other(x) and x.get("pos") == w.get("pos")]
        if not pool:
            r0 = w.get("rank") or 5000
            pool = [x for x in words.values() if x.get("rank") and r0 / 2 <= x["rank"] <= r0 * 2 and x.get("pos") == w.get("pos") and ok_other(x)]
        pool.sort(key=lambda x: (abs(len(_morae(hira(x["kana"]))) - len(mo)), abs((x.get("rank") or 0) - (w.get("rank") or 0)), x["id"]))
        other = pool[0] if pool else None
        choices = [kana] + ([hira(other["kana"])] if other else [])
        random.Random(w["id"]).shuffle(choices)
        it = {"spec": sp, "id": w["id"], "ja": w["ja"], "show": w.get("show") or w["ja"], "kana": kana, "ruby": _ruby(w.get("show") or w["ja"]),
              "rank": w.get("rank"), "pos": w.get("pos") or "", "cue": str(en_over.get(sp) or en_over.get(w["ja"]) or w.get("cue") or w.get("gloss") or "")[:120],
              "cue_from": "chat" if (en_over.get(sp) or en_over.get(w["ja"])) else "bank",
              "first": mo[0] if mo else "", "count": (mo[0] + " ・" * (len(mo) - 1)) if mo else "", "morae": len(mo),
              "choices": choices, "rivals": [{"show": r.get("show"), "kana": r.get("kana")} for r in (w.get("rivals") or [])[:12]],
              "in_list": bool(other and other["id"] in ids)}
        ln = (lines.get(sp) or lines.get(w["ja"])) if story else None
        if isinstance(ln, dict) and ln.get("ja"):
            s = str(ln["ja"])[:200]
            stem = w["ja"][:-1] if len(w["ja"]) > 1 and w.get("pos") in ("verb", "adjective") else w["ja"]
            surf = next((x for x in (ln.get("as"), w["ja"], w.get("show"), stem) if x and x in s), None)
            if surf:
                it["line"] = {"ja": s.replace(surf, "＿＿", 1), "en": str(ln.get("en") or "")[:300], "as": surf}
        it["cue_kind"] = "story" if it.get("line") else "plain"
        items.append(it)
    return {"items": items, "missing": missing}


def recall_dir(d: dict = None) -> str:
    return os.path.join(LEARNERS, *learner(d), "recall")


def recall_judge(d: dict) -> dict:
    """One spoken (or typed) answer -> the maps' judge (match / rival / close / other / silent), and the sound kept in
    recall/<stamp>.wav (not in a dry run)."""
    r = probe_say({**{k: d.get(k) for k in ("wav", "typed", "show", "kana", "rivals")}, "dry": 1})
    if d.get("wav") and not d.get("dry") and not sim_run() and not r.get("error"):
        os.makedirs(recall_dir(d), exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        with open(os.path.join(recall_dir(d), stamp + ".wav"), "wb") as f:
            f.write(base64.b64decode(d["wav"]))
        r["clip"] = stamp
    return r


def recall_save(d: dict) -> dict:
    """One ask of one word, as it went: every try on the ladder, the level it came at, his own call."""
    if d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    tries = [t for t in (d.get("tries") or []) if isinstance(t, dict)][:6]
    lv = d.get("level")
    lv = int(lv) if isinstance(lv, int) or str(lv).isdigit() else None
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "plan": str(d.get("plan") or "")[:40], "step": d.get("step"),
           "item": str(d.get("item") or "")[:60], "ja": str(d.get("ja") or "")[:20], "kana": str(d.get("kana") or "")[:30],
           "rank": d.get("rank"), "cue": str(d.get("cue") or "")[:120], "cue_kind": "story" if d.get("cue_kind") == "story" else "plain",
           "ask": int(d.get("ask") or 1), "gap": d.get("gap"),
           "level": lv, "came": RECALL_LEVELS[lv] if lv is not None and 0 <= lv < 4 else "not",
           "mine": d.get("mine") if d.get("mine") in ("got", "not") else None,
           "tries": [{k: t.get(k) for k in ("level", "verdict", "ja", "kana", "rival", "clip", "ms", "picked", "typed")} for t in tries],
           # for the picture, once the Phase 0 gate lets lessons in: form recall, its context, the cue kind, the ladder
           "picture": {"task": "recall", "dir": "form", "ctx": "story" if d.get("cue_kind") == "story" else "isolated",
                       "source": "lesson", "cold": int(d.get("ask") or 1) == 1, "pending": "Phase 0 gate"}}
    row.update(eased_tag(d))  # #188
    os.makedirs(os.path.dirname(recall_dir(d)), exist_ok=True)
    with lock:
        with open(os.path.join(os.path.dirname(recall_dir(d)), "recall.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + chr(10))
    return {"ok": True, "saved": True}


def recall_lines(rows: list) -> list:
    """The return's lines for a recall step: a summary, then each word's asks in order."""
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r.get("item") or r.get("ja"), []).append(r)
    if not by:
        return []
    came = lambda r: r.get("level") == 0  # his own "had it" sets the level of the try he called
    first_cold = sum(1 for rs in by.values() if came(rs[0]))
    end_cold = sum(1 for rs in by.values() if came(rs[-1]))
    never = [rs[0].get("ja") for rs in by.values() if all(r.get("level") is None for r in rs)]
    other = [f"{rs[0].get('ja')}→{t['rival']['show']}" for rs in by.values() for r in rs for t in r.get("tries") or [] if t.get("rival")]
    out = [f"- {len(by)} words · {first_cold} came with no hint at the first ask · {end_cold} with no hint at their last ask"
           + (f" · never came: {', '.join(never)}" if never else "")
           + (f" · another right word came instead: {', '.join(dict.fromkeys(other))}" if other else "")]
    for rs in by.values():
        r0 = rs[0]
        asks = []
        for r in rs:
            lvl = r.get("came") or "not"
            heard = next((t.get("ja") for t in reversed(r.get("tries") or []) if t.get("ja")), "")
            asks.append(f"{'' if r.get('ask', 1) == 1 else 'after ' + str(r.get('gap')) + ': '}{lvl}"
                        + (" (his call: had it)" if r.get("mine") == "got" else " (his call: didn't)" if r.get("mine") == "not" else "")
                        + (f", heard {heard}" if heard else ""))
        clips = [t["clip"] for r in rs for t in r.get("tries") or [] if t.get("clip")]
        out.append(f"  - {r0.get('ja')} {r0.get('kana')} (rank {r0.get('rank')}, {r0.get('cue_kind')} cue: {r0.get('cue')}): " + " · ".join(asks)
                   + (f" · sound: recall/{clips[0]}.wav{' +' + str(len(clips) - 1) if len(clips) > 1 else ''}" if clips else ""))
    return out


# ---------------------------------------------------------------- the net: which words are close (#133)
# the target is the middle ground between what he can and can't
# recall, teased out over many meetings, never speedrun from one fixed setup. The net is one wide pass that sorts
# words into out / middle / far. Each word is asked once, from its English. One recording holds whatever comes: a
# guess he'd bet against, a piece of the sound, the wrong word that keeps coming, English thinking aloud. All of it
# is data. Then the learner's own lever (below) and the first sound only. Rows: net.jsonl.
#
# The lever is data, not code. "It's in there" is "a personal lever" that the learner's cloud model designs with
# them and keeps changing ("for a really dry person ... a single axis ... for a more fun person, they have like
# wackier representations that maybe only even make sense to them"). The program draws three kinds (slider, plane,
# tokens) from a spec in the learner's folder, levers/<name>.json, and records the raw position with the spec's hash.
# It never decides what a position means: lever_read counts what happened at the word's next meeting, for each
# position.
NET_FAST_MS = 3000  # my judgment (2026-12-14): cue to the word under 3 s and no hint = out; slower = middle
NET_TRICKLE = 5     # "the faintest amount of wiggle room" for far words: every 5th (by rank) is touched again lightly
LEVER_KINDS = ("slider", "plane", "tokens")
# So the default lever IS the three piles, his call on every word, set beside mine.
NET_PILES = {"out": "it comes", "middle": "it's in there", "far": "far"}


def lever_spec(d: dict, name: str = "") -> dict:
    """The learner's lever (levers/<name>.json), else the shared default. -> a checked spec with a hash, or {} (none)."""
    name = re.sub(r"[^A-Za-z0-9_-]", "", str(name or "feel"))[:40] or "feel"
    if name == "none":
        return {}
    fn = os.path.join(LEARNERS, *learner(d), "levers", name + ".json")
    src = load_json(fn, None) if os.path.isfile(fn) else None
    if not isinstance(src, dict) or src.get("kind") not in LEVER_KINDS:  # missing or broken: the shared default
        if isinstance(src, dict):
            log.warning("lever %s: kind %r is not one of %s, the default is used", fn, src.get("kind"), LEVER_KINDS)
        src = load_json(os.path.join(HERE, "content", "ja", "lever_default.json"), None) or {}
    k = src.get("kind")
    if k not in LEVER_KINDS:
        return {}
    sp = {"id": str(src.get("id") or name)[:40], "version": src.get("version", 1), "kind": k,
          "ask": str(src.get("ask") or "")[:160], "when": "always" if src.get("when") == "always" else "miss"}
    if k == "slider":
        n = max(2, min(9, int(src.get("steps") or 5)))
        sp.update(steps=n, ends=[str(x)[:60] for x in (src.get("ends") or ["", ""])[:2]],
                  labels=[str(x)[:40] for x in (src.get("labels") or [])[:n]])
    elif k == "plane":
        sp.update(cells=3 if int(src.get("cells") or 3) <= 3 else 5,
                  x={"ends": [str(v)[:40] for v in ((src.get("x") or {}).get("ends") or ["", ""])[:2]]},
                  y={"ends": [str(v)[:40] for v in ((src.get("y") or {}).get("ends") or ["", ""])[:2]]})
    else:
        toks = [{"key": str(t.get("key") or i + 1)[:2], "label": str(t.get("label") or "")[:30], "hint": str(t.get("hint") or "")[:160]}
                for i, t in enumerate(src.get("tokens") or []) if isinstance(t, dict)][:9]
        if not toks:
            return {}
        sp["tokens"] = toks
    # #134: positions that say which shared pile the learner puts the word in ({"1": "out", ...}). Only these are read
    # by the program, to set the learner's call beside the program's sort; every other position stays uninterpreted.
    pm = {str(k)[:12]: v for k, v in (src.get("piles") or {}).items() if v in NET_PILES}
    if pm:
        sp["piles"] = pm
    sp["hash"] = hashlib.sha1(json.dumps(sp, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]
    return sp


# So a net word is asked
# from DESCRIBED cues: the Japanese meaning told in English (a scene, its edges, a Japanese frame), written by a cloud
# model, never the dictionary gloss. Several angles a word, spread through the session. Cues live in
# content/ja/net_cues.json (shared) or in the step's args (`cues`). A word with none is not asked (`gloss_ok` allows the
# bank's gloss, marked as such).
NET_CUES = os.path.join(HERE, "content", "ja", "net_cues.json")
NET_LANG_ORDER = ("ja", "mix", "en")


def cue_leaks(w: dict, text: str) -> list:
    """What in a described cue gives the word away: the word itself, its kana or romaji, or a head word of its
    dictionary gloss (the "word to thing" the cue is meant to avoid). For the writer to look at; nothing is blocked."""
    t, out = str(text or ""), []
    kana = hira(w.get("kana") or "")
    for x in {w.get("ja"), w.get("show"), kana, jaconv.hira2kata(kana)} - {None, ""}:
        if x in t:
            out.append(x)
    ro = jaconv.kana2alphabet(kana).lower() if kana else ""
    if len(ro) >= 3 and re.search(r"\b" + re.escape(ro) + r"\b", t.lower()):
        out.append(ro)
    heads = set()
    for sense in (w.get("sense1") or [])[:6]:
        for tok in re.findall(r"[A-Za-z]{4,}", re.sub(r"\([^)]*\)", "", sense)):
            if tok.lower() not in ("something", "someone", "oneself", "one's", "with", "from", "into", "onto", "upon", "about"):
                heads.add(tok.lower())
    for h in sorted(heads):
        if re.search(r"\b" + re.escape(h) + r"\w{0,3}\b", t.lower()):
            out.append(h)
    return out


def net_items(d: dict, a: dict) -> dict:
    """A net step's args -> the words to ask, each with its described cues, the lever, the hints. Args: words (as
    recall), cues ({"完全": [{"angle": "scene", "text": "..."}]}: over the shared file), angles (most cues a word: 1 = one
    wide pass), gloss_ok, lever, hints (["first"]; "count" may be added).
    #137: langs (["en", "ja", "mix"]: which descriptions, in that order); stack (true: a word's descriptions pile up on
    one screen and his sense is asked after each, instead of coming back later from another side)."""
    out = recall_items(d, {**a, "cue": "plain"})
    shared = load_json(NET_CUES, None) or {}
    own = a.get("cues") or {}
    stack = bool(a.get("stack"))
    n_ang = max(1, min(12, int(a.get("angles") or (12 if stack else 3))))  # a stack runs through every description
    langs = [x for x in (a.get("langs") or []) if x in ("en", "ja", "mix")]
    # English is a crutch; the goal is studying in Japanese alone ("at some point you can use
    # Japanese to teach more Japanese ... that's what a Japanese dictionary is"). So a stack leads with Japanese and
    # keeps English for last.
    if not langs:  # every net leads with Japanese (notes/DOCTRINE.md §8; stacks since #137, all nets since 2026-12-16)
        langs = list(NET_LANG_ORDER)
    bank = _recall_bank()
    items, no_cue = [], []
    for it in out["items"]:
        w = bank.get(it["id"]) or {}
        src = own.get(it["spec"]) or own.get(it["ja"]) or (shared.get(it["id"]) or {}).get("cues") or []
        cs = [{"angle": str(c.get("angle") or "")[:20], "text": str(c.get("text") or "")[:400],
               "lang": c.get("lang") if c.get("lang") in ("en", "ja", "mix") else ("ja" if c.get("angle") == "frame" else "en")}
              for c in src if isinstance(c, dict) and c.get("text")]
        if langs:
            cs = sorted((c for c in cs if c["lang"] in langs), key=lambda c: langs.index(c["lang"]))
        cs = cs[:n_ang]
        if not cs and a.get("gloss_ok"):
            cs = [{"angle": "gloss", "text": it["cue"], "lang": "en"}]
        if not cs:
            no_cue.append(it["spec"])
            continue
        for c in cs:
            c["leaks"] = [] if c["angle"] == "gloss" else cue_leaks(w, c["text"])
        it["cues"] = cs
        items.append(it)
    hs = [h for h in (a.get("hints") or (["first", "count"] if stack else ["first"])) if h in ("first", "count")]
    return {"items": items, "missing": out["missing"], "no_cue": no_cue, "stack": stack,
            "lever": lever_spec(d, a.get("lever") or "feel"), "hints": hs or ["first"]}


def net_dir(d: dict = None) -> str:
    return os.path.join(LEARNERS, *learner(d), "net")


def _wav_onset(b64: str):
    """Seconds into a 16-bit wav where speech starts, by loudness (20 ms frames over max(4x the floor, 20% of the
    peak)). Whisper's first word time can't be used: with no VAD it often says 0.0 (a clip with 4 s of silence)."""
    import wave
    import array
    try:
        w = wave.open(io.BytesIO(base64.b64decode(b64)))
        sr, ch = w.getframerate(), w.getnchannels()
        a = array.array("h", w.readframes(w.getnframes()))
    except Exception:  # noqa: BLE001
        return None
    if ch > 1:
        a = a[::ch]
    fr = max(1, int(sr * 0.02))
    rms = [(sum(x * x for x in a[i:i + fr]) / fr) ** 0.5 for i in range(0, len(a) - fr, fr)]
    if len(rms) < 3:
        return None
    thr = max(30, sorted(rms)[len(rms) // 10] * 4, max(rms) * 0.2)
    return next((round(i * 0.02, 2) for i in range(len(rms) - 1) if rms[i] > thr and rms[i + 1] > thr), None)


def net_said(ja: str, want_kana: str = "") -> tuple:
    """#140: what he said, as words: content words of the reading, in order, fillers dropped -> ([word], [near]), near =
    words one sound off the word asked (a list can hold a near miss next to other words)."""
    words, near = [], []
    want = say_kana(want_kana) if want_kana else ""
    prev = None
    for t in (TAGGER(ja) if ja and TAGGER else []):
        f, p_ = t.feature, prev
        prev = t
        pos, pos2 = getattr(f, "pos1", "") or "", getattr(f, "pos2", "") or ""
        if pos not in ("名詞", "動詞", "形容詞", "副詞", "形状詞") or pos2 == "数詞":
            continue
        # a helper verb hanging on a て-form (見ている, 食べてしまう) is part of the word before it; said alone (来る) it's a word
        if pos2 == "非自立可能" and p_ is not None and p_.surface in ("て", "で") and getattr(p_.feature, "pos1", "") == "助詞":
            continue
        base = getattr(f, "orthBase", None) or t.surface
        base = t.surface if base == "*" else base
        if base not in words:
            words.append(base)
        k = hira(getattr(f, "kanaBase", None) or getattr(f, "kana", None) or "")
        if want and len(want) >= 3 and k and k != "*" and _edit1(say_kana(k), want) and base not in near:
            near.append(base)
    return words[:20], near


def net_judge(d: dict) -> dict:
    """One recording -> the judge's call, both readings whole (the guesses and the thinking aloud), when speech began
    and (roughly) when the word itself came; the sound kept in net/<stamp>.wav (not in a dry run)."""
    r = probe_say({**{k: d.get(k) for k in ("wav", "typed", "show", "kana", "rivals")}, "dry": 1, "raw": 1})
    if r.get("error") and not r.get("verdict"):
        return r
    h = r.pop("heard", None) or {}
    ws_ja, ws_en = (h.get("ja") or {}).get("words") or [], (h.get("en") or {}).get("words") or []
    r["onset_s"] = _wav_onset(d["wav"]) if d.get("wav") else None
    show, kana = str(d.get("show") or ""), hira(str(d.get("kana") or ""))
    kanji = [c for c in show if KANJI.search(c)]
    hit = next((w for w in ws_ja if (kanji and any(c in w.get("w", "") for c in kanji))
                or (kana and hira(w.get("w", "")).startswith(kana[:2]))), None) if r.get("verdict") == "match" else None
    r["word_s"] = hit.get("s") if hit else None  # rough: Whisper's word times, never before the sound starts
    if r["word_s"] is not None and r["onset_s"] is not None:
        r["word_s"] = max(r["word_s"], r["onset_s"])
    r["ja_all"], r["en_all"] = (h.get("ja") or {}).get("text", "")[:300], (h.get("en") or {}).get("text", "")[:300]
    # #140: he may say a whole list of words; "if the word was in there, you can just give me a much
    # more specific clue". in_list = it was among several words: the page tells him so (not which) and asks for one.
    r["said"], r["near"] = net_said(r.get("ja") or "", kana)
    r["in_list"] = r.get("verdict") == "match" and len(r["said"]) > 1
    if d.get("wav") and not d.get("dry") and not sim_run():
        os.makedirs(net_dir(d), exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        with open(os.path.join(net_dir(d), stamp + ".wav"), "wb") as f:
            f.write(base64.b64decode(d["wav"]))
        r["clip"] = stamp
    return r


# #144: what the clues were doing for him, clue by clue (said words / getting warm / cold; #148 names), lower = nearer
NET_STATES = {"speak": 0, "stirring": 1, "nothing": 2}
NET_STATE_NAMES = {"speak": "said words", "stirring": "warm", "nothing": "cold"}


def net_save(d: dict) -> dict:
    """One word of the net, as it went."""
    if d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    tries = [t for t in (d.get("tries") or []) if isinstance(t, dict)][:16]
    lv = d.get("lever") if isinstance(d.get("lever"), dict) else None
    came = d.get("came") if d.get("came") in ("cold", "first sound", "how many sounds") else None
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "plan": str(d.get("plan") or "")[:40], "step": d.get("step"),
           "item": str(d.get("item") or "")[:60], "ja": str(d.get("ja") or "")[:20], "kana": str(d.get("kana") or "")[:30],
           "rank": d.get("rank"), "cue": str(d.get("cue") or "")[:400], "cue_kind": "story" if d.get("cue_kind") == "story" else "plain",
           "angle": str(d.get("angle") or "")[:20], "ask": int(d.get("ask") or 1), "of": int(d.get("of") or 1),
           "trail": [{"n": int(x.get("n") or i + 1), "angle": str(x.get("angle") or "")[:20], "lang": x.get("lang") if x.get("lang") in ("en", "ja", "mix") else None,
                      "pile": x.get("pile") if x.get("pile") in NET_PILES else None, "label": str(x.get("label") or "")[:30],
                      "state": x.get("state") if x.get("state") in NET_STATES else None, "hint": x.get("hint") if x.get("hint") in ("first", "count") else None}
                     for i, x in enumerate(d.get("trail") or []) if isinstance(x, dict)][:16] or None,
           "gave_up": bool(d.get("gave_up")),
           "came": came or "not", "mine": d.get("mine") if d.get("mine") in ("got", "not") else None,
           "lever": {**{k: lv.get(k) for k in ("id", "version", "hash", "kind", "value")},
                     **({"pile": lv["pile"], "label": str(lv.get("label") or "")[:30]} if lv.get("pile") in NET_PILES else {})} if lv and lv.get("value") is not None else None,
           "tries": [{k: t.get(k) for k in ("hint", "verdict", "ja", "en", "ja_all", "en_all", "rival", "clip", "rec_after_ms",
                                              "onset_s", "word_s", "latency_ms", "nothing", "after", "said", "near", "in_list", "looped")} for t in tries],
           "picture": {"task": "recall", "dir": "form", "ctx": "story" if d.get("cue_kind") == "story" else "isolated",
                       "source": "lesson", "cold": int(d.get("ask") or 1) == 1, "pending": "Phase 0 gate"}}
    row.update(eased_tag(d))  # #188
    os.makedirs(os.path.join(LEARNERS, *learner(d)), exist_ok=True)
    with lock:
        with open(os.path.join(LEARNERS, *learner(d), "net.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + chr(10))
    return {"ok": True, "saved": True}


def net_owned_first(d: dict, items: list) -> list:
    """#188: words whose last net step sorted them "out" (they came) first, the rest after, order kept within."""
    by = collections.defaultdict(list)
    for r in _jsonl(os.path.join(LEARNERS, *learner(d), "net.jsonl")):
        by[(r.get("item") or r.get("ja"), r.get("plan"), str(r.get("step")))].append(r)
    last = {}
    for (item, _, _), rs in sorted(by.items(), key=lambda kv: max(r.get("at", "") for r in kv[1])):
        last[item] = net_sort(net_word(rs))[0]
    return sorted(items, key=lambda it: last.get(it["id"]) != "out")


def net_word(rows: list) -> dict:
    """All the asks of one word in a step -> one record to sort: the best it came, every try, the first ask's call."""
    rows = sorted(rows, key=lambda r: (r.get("ask") or 1, r.get("at", "")))
    order = ("cold", "first sound", "how many sounds")
    came_at = next((r for r in rows if r.get("came") in order), None)
    best = min((r.get("came") for r in rows if r.get("came") in order), key=order.index, default="not")
    return {**rows[0], "came": best, "came_ask": (came_at or {}).get("ask"), "mine": rows[-1].get("mine"),
            "tries": [t for r in rows for t in (r.get("tries") or [])], "lever": rows[0].get("lever"), "asks": rows}


def net_sort(r: dict) -> tuple:
    """One word (net_word) -> (pile, why). My judgment, written down so it can be argued with."""
    t0 = next((t for t in r.get("tries") or [] if t.get("verdict") == "match"), (r.get("tries") or [{}])[0])
    lat = t0.get("latency_ms")
    lists = [t for t in r.get("tries") or [] if t.get("in_list")]
    if lists and r.get("mine") != "not":  # #140: it was among words he said; whether he then picked it out
        n = len(lists[0].get("said") or [])
        return "middle", (f"it was in a list you said ({n} words); you picked it out" if r.get("came") else
                          f"it was in a list you said ({n} words), not picked out")
    if r.get("angle") == "stack" and r.get("came") == "cold" and r.get("mine") != "not":
        shown = next((t.get("after") for t in r.get("tries") or [] if t.get("verdict") == "match" and t.get("after")), None) or len(r.get("trail") or [])
        return ("out", "came from the first description") if shown <= 1 else ("middle", f"came after {shown} descriptions")
    if r.get("came") == "cold" and (r.get("came_ask") or 1) > 1 and r.get("mine") != "not":
        return "middle", f"came from another side (ask {r['came_ask']} of {len(r.get('asks') or [])})"
    said_ja = any((t.get("ja") or t.get("ja_all")) and t.get("verdict") not in ("match", "silent") for t in r.get("tries") or [])
    lv = r.get("lever") or {}
    if r.get("came") == "cold" and r.get("mine") != "not":
        # #136: a described cue (#135) takes seconds to read, and reading can't be told apart from searching, so its
        # time is recorded and shown but doesn't decide the pile; the 3 s line holds for a one-line gloss only
        if r.get("angle") not in (None, "", "gloss"):
            return "out", "came" + (f" ({lat / 1000:.1f} s, reading included)" if lat is not None else "")
        if lat is not None and lat > NET_FAST_MS:
            return "middle", f"came, slow ({lat / 1000:.1f} s)"
        return "out", "came" + (f" ({lat / 1000:.1f} s)" if lat is not None else "")
    if r.get("came") in ("first sound", "how many sounds"):
        return "middle", f"came after the {r['came']}"
    if any(t.get("verdict") in ("rival", "close") for t in r.get("tries") or []):
        return "middle", "a near word came" if any(t.get("verdict") == "rival" for t in r.get("tries") or []) else "one sound off"
    if said_ja:
        return "middle", "a guess came"
    # the lever is never read here: what a position means is learned (lever_read), not assumed
    if r.get("gave_up"):
        return "far", f"nothing came; you gave up after {len(r.get('trail') or [])} descriptions" + (" and a hint" if any(t.get("hint") for t in r.get("tries") or []) else "")
    return "far", "nothing came, even with the first sound" + (" (lever set: see lever_read)" if lv.get("value") is not None else "")


def lever_read(rows: list) -> list:
    """For each lever position: how often the word came with no hint at its next meeting (a net or recall row of the
    same word, a later day). -> [(lever hash, value, n, came_next)]."""
    rows = sorted(rows, key=lambda r: r.get("at", ""))
    out = collections.OrderedDict()
    for i, r in enumerate(rows):
        lv = r.get("lever")
        if not lv or lv.get("value") is None:
            continue
        nxt = next((x for x in rows[i + 1:] if x.get("item") == r.get("item") and x.get("at", "")[:10] > r.get("at", "")[:10]), None)
        if not nxt:
            continue
        came = nxt.get("came") == "cold" or nxt.get("level") == 0
        k = (lv.get("hash"), json.dumps(lv.get("value")))
        n, c = out.get(k, (0, 0))
        out[k] = (n + 1, c + (1 if came else 0))
    return [(h, v, n, c) for (h, v), (n, c) in out.items()]


def net_lines(rows: list, later: list = None) -> list:
    """The return's lines for a net step: the three piles, then each word."""
    if not rows:
        return []
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r.get("item") or r.get("ja"), []).append(r)
    piles = collections.OrderedDict((k, []) for k in ("out", "middle", "far"))
    for rs in by.values():
        r = net_word(rs)
        p, why = net_sort(r)
        piles[p].append((r, why))
    far = sorted(piles["far"], key=lambda x: x[0].get("rank") or 99999)
    trickle = [r.get("ja") for i, (r, _) in enumerate(far) if i % NET_TRICKLE == 0]
    out = [f"- {len(by)} words, {len(rows)} asks · {' · '.join(f'{NET_PILES[k]} {len(v)}' for k, v in piles.items())} (my sort)"
           + (f" · far, to touch again lightly: {', '.join(trickle)}" if trickle else "")]
    # #134/#136: his call (his sense of the word, made before the answer) against what came out: a calibration, per
    # first ask (later asks are after more cues, so they're listed per word, not counted here)
    called = [(r, p, why, (r.get("lever") or {})) for p, xs in piles.items() for r, why in xs if (r.get("lever") or {}).get("pile")]
    if called:
        lvl = {"out": 0, "middle": 1, "far": 2}
        same = [r for r, p, _, lv in called if lv["pile"] == p]
        grp = collections.OrderedDict()
        for r, p, why, lv in called:
            if lv["pile"] != p:
                grp.setdefault((lv.get("label") or NET_PILES[lv["pile"]], NET_PILES[p], lvl[lv["pile"]] < lvl[p]), []).append(f"{r.get('ja')} ({why})")
        parts = [f"you: {h}, came out: {m} ({'sense ahead of what came' if ahead else 'more came than you sensed'}): {', '.join(ws)}"
                 for (h, m, ahead), ws in grp.items()]
        out.append(f"- where you placed it (a stack: after the answer; before #144 and in other nets: before it) against what came out: "
                   f"in line on {len(same)} of {len(called)}" + (f" · {'; '.join(parts)}" if parts else ""))
    # #137: in a stack, his sense after each description; a rise is credited to that description's language (raw counts)
    moved = collections.Counter()
    lvl = lambda x: NET_STATES[x["state"]] if x.get("state") in NET_STATES else {"out": 0, "middle": 1, "far": 2}.get(x.get("pile"))
    for xs in piles.values():
        for r, _ in xs:
            tr = [x for x in (r.get("trail") or []) if lvl(x) is not None]
            for a_, b_ in zip(tr, tr[1:]):
                if lvl(b_) < lvl(a_):
                    moved[b_.get("lang") or ("hint" if b_.get("hint") else "?")] += 1
    # toward studying in Japanese alone: words his sense reached "I know this word", or that came, before any English
    stacked = [r for xs in piles.values() for r, _ in xs if r.get("trail")]
    if stacked:
        def by_ja(r):
            tr = r["trail"]
            first_en = next((i for i, x in enumerate(tr) if x.get("lang") == "en"), len(tr))
            if any(x.get("state") for x in tr):  # #144: it came, or was in a list he said, before any English description
                n_en = next((x["n"] for x in tr if x.get("lang") == "en"), 99)
                return any((t.get("verdict") == "match" or t.get("in_list")) and (t.get("after") or 0) < n_en for t in r.get("tries") or [])
            known = any(x.get("pile") == "out" for x in tr[:first_en])
            return known or (first_en == len(tr) and r.get("came") == "cold")
        ja_n = sum(1 for r in stacked if by_ja(r))
        out.append(f"- carried without English (it came, or was in a list he said, before any English description; before #144: or his sense "
                   f"reached \"I know this word\"): {ja_n} of {len(stacked)}")
    if moved:
        out.append("- what moved you nearer (a clue after which you went from cold to warm, or to saying words; by its language): "
                   + " · ".join(f"{k} {v}" for k, v in moved.most_common()))
    for p, xs in piles.items():
        for r, why in xs:
            t = r.get("tries") or []
            said = " / ".join(dict.fromkeys(x for tt in t for x in (tt.get("ja_all") or tt.get("ja"), tt.get("en_all")) if x))
            lv = r.get("lever")
            asks = r.get("asks") or [r]
            per = " | ".join(f"{x.get('angle') or 'ask ' + str(x.get('ask') or 1)}: {x.get('came') or 'not'}"
                             + (f", you: {(x.get('lever') or {}).get('label') or NET_PILES[(x.get('lever') or {}).get('pile')]}" if (x.get("lever") or {}).get("pile") in NET_PILES else "")
                             for x in asks)
            trail = " → ".join((NET_STATE_NAMES.get(x.get("state")) or x.get("label") or NET_PILES.get(x.get("pile")) or "no call")
                               + (f" ({x['lang']})" if x.get("lang") else f" ({x['hint']} hint)" if x.get("hint") else "") for x in (r.get("trail") or []))
            out.append(f"  - {NET_PILES[p]}: {r.get('ja')} {r.get('kana')} (rank {r.get('rank')}): {why} · "
                       + (f"clue by clue: {trail}" if trail else f"asks: {per}")
                       + (f" · placed it: {lv.get('label') or NET_PILES[lv['pile']]}" if lv and lv.get("pile") in NET_PILES and any(x.get("state") for x in r.get("trail") or []) else "")
                       + (" (his call: had it)" if r.get("mine") == "got" else " (his call: didn't)" if r.get("mine") == "not" else "")
                       + (f" · lever {lv.get('kind')} {json.dumps(lv.get('value'), ensure_ascii=False)}" if lv and lv.get("pile") not in NET_PILES else "")
                       + (f" · said: {said[:200]}" if said else "")
                       + (f" · your lists: {' → '.join(str(len(tt['said'])) for tt in t if tt.get('said'))}" if any(len(tt.get("said") or []) > 1 for tt in t) else "")
                       + (f" · sound: net/{t[0]['clip']}.wav" if t and t[0].get("clip") else ""))
    reads = lever_read(later or [])
    if reads:
        out.append("  - lever so far (position: came with no hint at the next meeting): "
                   + " · ".join(f"{v} {c}/{n}" for _, v, n, c in reads))
    return out


def _jsonl(fn: str) -> list:
    out = []
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def _in(at: str, a: str, b: str) -> bool:
    return bool(at) and a[:16] <= str(at)[:19].replace(" ", "T")[:16] <= b[:16]


def plan_step_lines(d: dict, s: dict, st: dict, dry: bool) -> list:
    """What happened in one step, read from where each tool already keeps its results (the time window of the step)."""
    a, b = st.get("start", ""), st.get("end") or dt.datetime.now().isoformat(timespec="seconds")
    tool, out = s.get("tool"), []
    if not a:
        return ["- not reached"]
    if tool == "warm":
        for r in st.get("results") or []:
            out.append(f"- {r.get('score', 0)}% · missing: {' '.join(r.get('miss') or []) or '-'} · off: {' '.join(r.get('off') or []) or '-'} · said: {r.get('said', '')} · line: {r.get('ja', '')}")
        if dry and not out:
            out.append("- (dry: Hear & say results are not kept in a dry run)")
    elif tool == "ear":
        qr = [r for r in _jsonl(quick_file(d)) if _in(r.get("at", ""), a, b)]  # #138 syntax kind
        if qr:
            ok = sum(1 for r in qr if r.get("right"))
            idk = sum(1 for r in qr if r.get("ans") == "idk")
            out.append(f"- syntax: {ok} right of {len(qr)} · {idk} don't know · {len(qr) - ok - idk} not right · his level now {quick_level(_jsonl(quick_file(d)))}")
            miss = [f"{r.get('q')} {r.get('point')} (level {r.get('level')}{', idk' if r.get('ans') == 'idk' else ''})" for r in qr if not r.get("right")]
            if miss:
                out.append("- missed: " + "; ".join(miss))
        rows = [r for r in ear_rows(d) if _in(r.get("at", ""), a, b)]
        if rows:
            ok = sum(1 for r in rows if r.get("right"))
            idk = sum(1 for r in rows if r.get("ans") == "idk")
            out.append(f"- {ok} right of {len(rows)} · {idk} don't know · {len(rows) - ok - idk} not right")
            miss = [f"{r.get('ja')} (rank {r.get('rank')}{', idk' if r.get('ans') == 'idk' else ''})" for r in rows if not r.get("right")]
            if miss:
                out.append("- missed: " + ", ".join(miss))
    elif tool == "pack":
        pid = re.sub(r"[^\w.-]", "", str((s.get("args") or {}).get("pack") or ""))
        pk = load_json(os.path.join(packs_dir(d), pid + ".json"), None) if pid else pack_active(d)
        if pk:
            txt = pack_return(pk, load_json(_pack_result_path(d, pk["id"], dry), {}) or {}, dry)
            head = txt.split("## Circled")[0].split("## Surprises")[-1].strip().splitlines()[2:]
            out.append(f"- package {pk['id']}: full return in packs/{pk['id']}{'.dry' if dry else ''}.return.md")
            out += [x for x in head if x.strip()]
    elif tool == "talk":
        for r in _jsonl(os.path.join(talk_dir(d), "talk.jsonl")):
            if _in(r.get("at", ""), a, b) and r.get("phase") in ("first", "again"):
                said = " / ".join(x.get("ja", "") for x in r.get("rounds", []))
                gaps = ", ".join(g.get("said", "") + (f"→{g['fill']}" if g.get("fill") else "") + (" (not sure he said it: not drilled)" if g.get("sure") is False else "")
                                 for g in r.get("gaps", []))
                q = r.get("asked") or talk_asked(d, r.get("prompt", ""), r.get("at", ""))  # #129
                asked = f"asked 「{q['ja']}」{' (' + q['en'] + ')' if q.get('en') else ''}{', ' + q['made_by'] if q.get('made_by') else ''} · " if q.get("ja") else "question not saved · "
                out.append(f"- {r.get('phase')} ({r.get('prompt')}): {asked}said {said[:160]}{' · gaps: ' + gaps if gaps else ''}")
        if (s.get("args") or {}).get("mode") == "scene":  # #15
            if dry:
                out.append("- (dry: scene runs are not kept in a dry run)")
            out += scene_lines([r for r in _jsonl(scene_file(d)) if _in(r.get("at", ""), a, b)])
        if (s.get("args") or {}).get("mode") == "ramble":  # #172
            if dry:
                out.append("- (dry: rambles are not kept in a dry run)")
            out += ramble_lines([r for r in _jsonl(ramble_file(d)) if _in(r.get("at", ""), a, b)])
    elif tool == "line":  # #190
        if dry:
            out.append("- (dry: lines are not kept in a dry run)")
        out += line_lines([r for r in _jsonl(line_file(d)) if _in(r.get("at", ""), a, b)])
    elif tool == "clerk":  # #182
        if dry:
            out.append("- (dry: clerk lines are not kept in a dry run)")
        out += clerk_lines([r for r in _jsonl(clerk_file(d)) if _in(r.get("at", ""), a, b)])
    elif tool == "recall":  # #131
        if dry:
            out.append("- (dry: recall answers are not kept in a dry run)")
        out += recall_lines([r for r in _jsonl(os.path.join(LEARNERS, *learner(d), "recall.jsonl")) if _in(r.get("at", ""), a, b)])
    elif tool == "net":  # #133
        if dry:
            out.append("- (dry: net answers are not kept in a dry run)")
        allr = _jsonl(os.path.join(LEARNERS, *learner(d), "net.jsonl"))
        out += net_lines([r for r in allr if _in(r.get("at", ""), a, b)], allr + _jsonl(os.path.join(LEARNERS, *learner(d), "recall.jsonl")))
    elif tool == "review":
        right = wrong = 0
        missed = []
        for it in progress()["items"].values():
            for m in it.get("met") or []:
                if m.get("via") == "review" and _in(m.get("at", ""), a, b):
                    if m.get("ok"):
                        right += 1
                    else:
                        wrong += 1
                        missed.append(it.get("ja", ""))
        out.append(f"- {right} right, {wrong} missed" + (": " + ", ".join(missed[:20]) if missed else ""))
        slow = [f"{it.get('ja', '')} (back {it.get('due', '')})" for it in progress()["items"].values()  # #171
                if it.get("wrong") and slow_lane(it)]
        if slow:
            out.append(f"- slow lane ({len(slow)}): " + ", ".join(slow[:16]))
        says = [it.get("ja", "") for it in progress()["items"].values() if it.get("say_again")]
        if says:
            out.append(f"- say-backs pending ({len(says)}): " + ", ".join(says[:12]))
    elif tool in ("lesson", "check"):
        kinds = collections.Counter(r.get("kind") for r in _jsonl(os.path.join(LEARNERS, *learner(d), "events.jsonl")) if _in(r.get("at", ""), a, b))
        if kinds:
            out.append("- events: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
    return out or ["- (nothing recorded in this step's time)"]


def plan_return(d: dict, pl: dict, res: dict, dry: bool = False) -> str:
    steps = res.get("steps") or {}
    L = [f"# Session return: {pl['id']}{'  [DRY RUN]' if dry else ''}", "",
         f"Priority: {pl.get('priority', '-')}", ""]
    if pl.get("why"):
        L += [f"Why: {pl['why']}", ""]
    done = sum(1 for v in steps.values() if v.get("end"))
    L += [f"Started {res.get('started', '-')} · finished {res.get('finished', 'not yet')} · steps ended: {done} of {len(pl['steps'])}", ""]
    t0 = res.get("started") or "9999"
    notes = [n for n in _jsonl(notes_path(d, dry)) if n.get("at", "") >= t0[:19] and (not res.get("finished") or n.get("at", "") <= res["finished"])]
    L += ["## His notes (his words, first)", ""] + ([f"- ({n['at'][11:16]}, {n.get('block') or n.get('where') or '-'}"
                                                     f"{', step ' + str(n['step'] + 1) if 'step' in n else ''}) {n['text']}" for n in notes] or ["- none"]) + [""]
    fr = [r for r in _jsonl(field_file(d)) if r.get("at", "") >= t0[:19] and (not res.get("finished") or r.get("at", "") <= res["finished"])]
    od = outside_today(d, day_of(res["started"])) if res.get("started") else {}
    if od:  # #187
        L += ["## Japanese outside the tutor that day (his line)", "",
              f"- {str(od['minutes']) + ' min' if od.get('minutes') is not None else 'no minutes given'}{': ' + od['what'] if od.get('what') else ''} (written {od['at'][11:16]})", ""]
    if fr:  # #185
        L += ["## His field reports (what happened out there, his words)", ""] + field_lines(fr) + [""]
    fb = [r for r in _jsonl(feedback_file(d)) if r.get("at", "") >= t0[:19] and (not res.get("finished") or r.get("at", "") <= res["finished"])]
    tp = [r for r in tired_rows(d, dry) if r.get("at", "") >= t0[:19] and (not res.get("finished") or r.get("at", "") <= res["finished"])]
    if tp:  # #188
        L += ["## Tired (his presses, and what he chose)", ""] + tired_lines(tp) + [
            "(Rows made while easier was on carry eased: true. Read them apart from normal ones: easier = only what he"
            " already owns, nothing new, so a right answer there says less.)", ""]
    win = eased_windows(d, dry)
    L += ["## Steps", ""]
    for i, s in enumerate(pl["steps"]):
        st = steps.get(str(i)) or {}
        state = ("ended early (he moved on)" if st.get("stopped") else "done") if st.get("end") else ("started, not ended" if st.get("start") else "not reached")
        name = s.get("title") or PLAN_TOOLS.get(s.get("tool"), (s.get("tool"), 0))[0]
        L.append(f"### {i + 1}. {name} [{s.get('tool')}] · {state}{' · ' + str(st.get('minutes')) + ' min' if st.get('minutes') else ''}")
        if s.get("why"):
            L.append(f"(planned because: {s['why']})")
        ez = [a for a, b in win if st.get("start") and a <= (st.get("end") or "9999") and b >= st["start"]]
        if ez:  # #188
            L.append(f"- **eased**: easier was on for {'all' if ez[0] <= st['start'] else 'part'} of this step (from {max(ez[0], st['start'])[11:16]}); its rows carry eased: true")
        L += plan_step_lines(d, s, st, dry) + plan_step_extra(d, pl, i, s, st, dry)
        L += feedback_lines([r for r in fb if r.get("plan") == pl["id"] and r.get("step") == i]) + [""]  # #186
    other = [r for r in fb if r.get("plan") != pl["id"]]
    if other:
        L += ["## His one-tap feedback on other things in this window", ""] + feedback_lines(other, named=True) + [""]
    return "\n".join(L)


def step_triggers(s: dict) -> list:
    """#154: a step's triggers, on the step or in its args (both are read)."""
    t = s.get("triggers") if isinstance(s.get("triggers"), list) else (s.get("args") or {}).get("triggers")
    return [x for x in t if isinstance(x, dict)] if isinstance(t, list) else []


def plan_step_extra(d: dict, pl: dict, i: int, s: dict, st: dict, dry: bool) -> list:
    """#153 kanji lookups in the step (and whether lookup was on), #154 where its triggers fired."""
    out = []
    if "lookup_on" in st:
        out.append(f"- kanji lookup was {'on' if st['lookup_on'] else 'OFF'} when the step started")
    rows = [r for r in _jsonl(lookups_path(d, dry)) if r.get("plan") == pl["id"] and str(r.get("step")) == str(i)]
    if rows:
        by = collections.OrderedDict()
        for r in rows:
            by.setdefault(r["c"], []).append(r)
        out.append(f"- kanji looked up ({len(rows)}: {sum(r['kind'] == 'card' for r in rows)} card, "
                   f"{sum(r['kind'] == 'panel' for r in rows)} panel): "
                   + " · ".join(f"{c}{' ×' + str(len(x)) if len(x) > 1 else ''}{' (panel)' if any(r['kind'] == 'panel' for r in x) else ''}"
                                f" [{x[0].get('where', '')}]" for c, x in by.items()))
    trig = step_triggers(s)
    if trig:
        fired = st.get("fired") or []
        out.append(f"- triggers ({sum(not t.get('live') for t in trig)} in test mode): "
                   + ("; ".join(f"{f['trigger']} on line {f['line']}{' (LIVE: he was sent to the chat)' if f.get('live') else ' (test: would have fired)'}"
                                f" {json.dumps(f.get('values') or {}, ensure_ascii=False)}" for f in fired) or "none fired"))
    return out


def review_pace(d: dict = None) -> float:
    """#155: seconds per review word, the median gap between this learner's review answers (gaps over 4 min are breaks).
    45 s until there are 10 gaps."""
    ts = sorted(m["at"][:19] for it in progress()["items"].values() for m in it.get("met") or [] if m.get("via") == "review" and m.get("at"))
    gaps = sorted(g for g in ((dt.datetime.fromisoformat(b) - dt.datetime.fromisoformat(a)).total_seconds() for a, b in zip(ts, ts[1:])) if 0 < g < 240)
    return gaps[len(gaps) // 2] if len(gaps) >= 10 else 45.0


def plan_write_return(d: dict, pl: dict, dry: bool) -> None:
    res = load_json(_plan_result_path(d, pl["id"], dry), {}) or {}
    with open(os.path.join(plans_dir(d), pl["id"] + (".dry" if dry else "") + ".return.md"), "w", encoding="utf-8") as f:
        f.write(plan_return(d, pl, res, dry))


def today_view(d: dict = None) -> dict:
    day = day_of()
    rows = [r for r in days_rows(d) if r.get("day") == day]
    ended = {r["block"] for r in rows if r.get("phase") == "end" and (r.get("minutes") or 0) >= 0.5}  # opened and left at once: not done
    minutes = round(sum(r.get("minutes", 0) for r in rows if r.get("phase") == "end"), 1)
    st = state()
    # what he did today outside the director counts too
    p = progress()
    via = collections.Counter()
    for it in p["items"].values():
        for m in it.get("met") or []:
            if m.get("at") and day_of(m["at"]) == day:
                via[m.get("via", "")] += 1
    if via["review"]:
        ended.add("review") if not st["due"] else None
    # #114: a lesson outside the day plan counts when a part was FINISHED today (its last step, the check, marked
    # today). It used to count after any 3 words met today, so Home said ✓ Lesson while he was half way through Part 2.
    if any(day_of(m.get("check", {}).get("at", "")) == day for tx in p["texts"].values()
           for m in (tx.get("sent") or {}).values() if m.get("check", {}).get("at")):
        ended.add("lesson")
    tfn = os.path.join(talk_dir(d), "talk.jsonl")
    talks_today = 0
    if os.path.exists(tfn):
        for line in open(tfn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if day_of(r["at"]) == day and r.get("phase") in ("first", "again"):
                talks_today += 1
    if talks_today:
        ended.add("talk")
    text = lesson_text(st, d)
    # #114: a part left half way today (a step of it marked today, its check not), so "✓ Lesson" (today's lesson time
    # is used) is never read as "the lesson is done" while Part 2 is still open.
    lesson_open = None
    if text:
        tdoc = load_json(text_path(text["id"]), None) or {}
        tx = p["texts"].get(text["id"]) or {}
        up = int(tx.get("done_upto", 0) or 0)
        keys = sorted((tdoc.get("plans") or {}), key=lambda k: int(str(k).split("-")[0]))
        key = next((k for k in keys if int(str(k).split("-")[0]) == up), None)
        if key:
            a_, b_ = (int(x) for x in key.split("-"))
            ms = [(tx.get("sent") or {}).get(str(i)) or {} for i in range(a_, b_)]
            if any(day_of(v["at"]) == day for m in ms for v in m.values() if v.get("at")) and not any("check" in m for m in ms):
                lesson_open = {"title": text["title"], "part": keys.index(key) + 1}
    est = ear_estimate(d)
    # #100, exploring what he knows is budgeted: while the map is thin, the questions block
    # counts as done only when today's answers reached EAR_DAY_MIN, not when the block was merely opened and left.
    ear_today = sum(1 for r in ear_rows(d) + _jsonl(quick_file(d)) if r.get("at") and day_of(r["at"]) == day)
    if est["asked"] < 300 and ear_today < EAR_DAY_MIN:
        ended.discard("ear")
    # Every candidate block: its usual minutes, its shortest useful minutes, and its value now (my judgment, written
    # down so it can be argued with). Saying has the most room to grow; new input next; the ear check is worth most
    # while the map of what he knows is thin; the warm-up only opens a day.
    w = profile(d).get("day_weights", {})
    cand = []
    # #117: a session plan from the Tutor chat, while one has steps left, IS the day: its steps in its order, each with
    # its own settings; value falls with the order, so the dial drops the last steps first. Without one, the fixed
    # spine below still gets him rolling.
    dry = bool((d or {}).get("dry"))
    pl, pres, plan_left = plan_active(d, dry)
    eased = eased_on(dict(d or {}, dry=dry))  # #188
    plan_info = None
    done_steps = []  # #171 / request 10: a plan's done chips are its own step titles
    if pl:
        plan_info = {"id": pl["id"], "priority": pl.get("priority", ""), "why": pl.get("why", ""),
                     "power": str(pl.get("power") or "")[:10],  # #184: "low" = an easier block, shown as a chip only
                     "steps": len(pl["steps"]), "left": len(plan_left)}
        for rank, i in enumerate(plan_left):
            s = pl["steps"][i]
            tool = s.get("tool")
            if tool not in PLAN_TOOLS:
                continue
            a = dict(s.get("args") or {})
            mins = int(s.get("minutes") or PLAN_TOOLS[tool][1])
            b = {"id": tool, "title": s.get("title") or PLAN_TOOLS[tool][0], "minutes": mins, "min": max(2, mins // 2),
                 "value": 100 - rank, "why": s.get("why") or "", "plan": pl["id"], "step": i, "args": a,
                 **({"triggers": step_triggers(s)} if step_triggers(s) else {})}
            if tool == "warm":
                b["sentences"] = a.get("sentences") or warm_pick(d, int(a.get("n") or 16), eased=eased)
            elif tool == "pack":
                b["pack"] = a.get("pack") or (pack_active(d) or {}).get("id", "")
            elif tool == "lesson":
                b["text"] = a.get("text") or (text["id"] if text else "")
            elif tool == "review":
                b["due"] = len(st["due"])
            elif tool == "talk" and a.get("mode") == "scene":  # #15
                b["scene"] = scene_args({**a, "seed": a.get("seed") or f"{pl['id']}|{i}"})
                if eased:  # #188: goals he has handled first (the opening's goal stays first), two a run
                    b["scene"] = scene_eased(d, a, b["scene"], f"{pl['id']}|{i}")
                b["runs_done"] = scene_runs_done(d, pl["id"], i)
            elif tool == "line":  # #190
                b["line"] = line_items(d, a, pl["id"], i)
            elif tool == "clerk":  # #182
                ca = clerk_args(a)
                b["clerk"] = {**ca, "items": clerk_items(d, ca, pl["id"], i, eased=eased)}
                if eased and not b["clerk"]["items"]:  # #188: nothing caught at full speed yet: the step waits for a fresher moment
                    continue
                b["clerk_done"] = clerk_done(d, pl["id"], i)
            elif tool == "talk" and a.get("mode") == "ramble":  # #172
                b["ramble"] = ramble_args(a)
                if eased:  # #188: a prompt he has already talked to, again
                    b["ramble"] = ramble_eased(d, b["ramble"])
                b["ramble_done"] = ramble_done(d, pl["id"], i)
            elif tool == "recall":  # #131
                b.update(recall_items(d, a))
            elif tool == "net":  # #133
                b.update(net_items(d, a))
                done = net_saved_items(d, pl["id"], i)  # #145: a net left part way goes on with the words not yet asked
                if done:
                    b["items"] = [it for it in b["items"] if it["id"] not in done]
                if eased:  # #188: words that came out before go first; the first sound is offered at once (page)
                    b["items"] = net_owned_first(d, b["items"])
                    b["first_at_once"] = True
                    b["resumed"] = len(done)
            cand.append(b)
        for k, v in (pres.get("steps") or {}).items():
            if v.get("end") and k.isdigit() and int(k) < len(pl["steps"]):
                ended.add(pl["steps"][int(k)].get("tool"))
                done_steps.append((int(k), pl["steps"][int(k)].get("title") or PLAN_TOOLS.get(pl["steps"][int(k)].get("tool"), ("",))[0]))
    else:  # no plan: the fixed spine, so he can always get rolling
        if "warm" not in ended and not ended - {"close", "ear"}:
            warm = warm_pick(d, 16)  # #103: 16, heard once each
            if len(warm) >= 3:
                cand.append({"id": "warm", "title": "Hear & say", "minutes": 4, "min": 2, "value": w.get("warm", 2),
                             "why": f"Sentences you have never seen, every word in them one you know: heard once, say it back. It shows two things apart: words that don't come back at all (hearing) and words that come back with the sounds off (saying).",
                             "sentences": warm})
        if "ear" not in ended:
            thin = est["asked"] < 300
            cand.append({"id": "ear", "title": "Quick questions", "minutes": 3 if thin else 2, "min": 2, "value": w.get("ear_new", 3.5) if thin else w.get("ear_known", 1.5),
                         "why": ("Short questions by ear, answer はい or いいえ (or don't know). Each turns on one word, from the most common to the rare: "
                                 "the tutor only knows the words it has seen you get right, and this finds the rest, so everything else can aim where you really are.") if thin else
                                "A few questions by ear: they keep the picture of what you know up to date."})
        if est["asked"] < 300 and len(cand) == 2 and cand[0]["id"] == "warm":
            cand.reverse()  # while the map is thin the ear check goes first: its yeses widen the warm-up's sentences at once
        pk = pack_active(d)  # #111: a package from the chat is the lesson until it is finished
        if pk and "pack" not in ended:
            cand.append({"id": "pack", "title": "Story: " + pk["title"], "minutes": 15, "min": 8, "value": w.get("pack", 5), "pack": pk["id"],
                         "why": "Lines whose meaning you already worked out with Claude: hear them, circle what you can't read yet, and the results go back to Claude for next time."})
        # #117: the old Lesson (the local model questioning him part by part) is no longer in the day; it stays in Free
        # study (open a text), and a plan may still call it.
        if "talk" not in ended:
            cand.append({"id": "talk", "title": "Talk", "minutes": 5, "min": 3, "value": w.get("talk", 4),
                         "why": "Say something with words you have only heard so far: hearing a word and saying it are separate skills, and the second only grows by saying."})
        if "review" not in ended and st["due"]:
            cand.append({"id": "review", "title": "Review", "minutes": min(10, max(3, len(st["due"]) // 2)), "min": 3, "value": w.get("review", 3), "due": len(st["due"]),
                         "why": f"{len(st['due'])} words are due: bringing them back now, just before they fade, is what makes them stay."})
    # The dial: the page sends how
    # long he wants today to be and how long he has been at it. Short: drop the least valuable blocks, then shorten the
    # rest toward their minimum. Long: the spine at full length, then extras appended while time is left.
    budget = float((d or {}).get("budget") or 0)
    # #173: a plan played after the day was closed is a second session: the dial counts its own minutes, not the first
    # session's (12-16: 22 of 30 min were spent on 16a, so all of 16c's steps were dropped and "Start it now" offered
    # only "Another talk")
    closed_at = max((r.get("at", "") for r in rows if r.get("block") == "close" and r.get("phase") == "end"), default="")
    dial_minutes = minutes
    if pl and plan_left and closed_at:
        dial_minutes = round(sum(r.get("minutes", 0) for r in rows if r.get("phase") == "end" and r.get("block") != "close"
                                 and r.get("at", "") > closed_at), 1)
    left = max(0.0, budget - dial_minutes) if budget else None
    blocks = list(cand)
    if left is not None:
        keep = next((b for b in blocks if b.get("plan")), None)
        while blocks and sum(b["min"] for b in blocks) > left:
            blocks.remove(min(blocks, key=lambda b: b["value"]))
        if keep and not any(b.get("plan") for b in blocks):  # #178: while a plan step is open it is the big button,
            blocks.insert(0, keep)                              # never "done" (the dial only trims the steps after it)
        full, low = sum(b["minutes"] for b in blocks), sum(b["min"] for b in blocks)
        if blocks and full > left:
            f = (left - low) / max(0.1, full - low)
            for b in blocks:
                b["minutes"] = round(b["min"] + f * (b["minutes"] - b["min"]))
        # #155: a review fitted to a shorter day asks only the words that fit its minutes (12-15: "Wrap it up" cut the
        # chip, and Start still asked all 12 due). The pace is the learner's own, from the gaps between review answers.
        for b in blocks:
            if b["id"] == "review" and st["due"]:
                b["fits"] = max(1, min(len(st["due"]), int(b["minutes"] * 60 // review_pace(d))))
    more = [{"id": "talk", "title": "Another talk", "minutes": 5, "min": 3, "value": w.get("more_talk", 3), "why": "More saying: the side with the most room to grow."},
            {"id": "ear", "title": "More questions", "minutes": 3, "min": 2, "value": w.get("more_ear", 2), "why": "Sharpens the picture of what you know."}]
    if st["due"] and "review" in ended:
        more.insert(1, {"id": "review", "title": "Review", "minutes": 5, "min": 3, "value": w.get("more_review", 2.5), "why": f"{len(st['due'])} still due."})
    if left is not None:
        spare = left - sum(b["minutes"] for b in blocks)
        for _ in range(3):  # a long day takes the extras in order of value, each up to twice
            for m in sorted(more, key=lambda m: -m["value"]):
                if spare >= m["minutes"] and sum(1 for b in blocks if b["id"] == m["id"]) < 2:
                    blocks.append(dict(m, extra=True)); spare -= m["minutes"]
    last_base = ""
    bfn = os.path.join(LEARNERS, *learner(d), "baseline.jsonl")
    if os.path.exists(bfn):
        for line in open(bfn, encoding="utf-8"):
            try:
                last_base = max(last_base, json.loads(line).get("at", ""))
            except ValueError:
                pass
    if not last_base or (dt.date.fromisoformat(day) - dt.date.fromisoformat(day_of(last_base))).days >= 7:
        more.append({"id": "check", "title": "Where am I?", "minutes": 12, "why": "A week or more since the last: sentences you have not studied, to see what has moved."})
    # today's gains, for close
    km = knowledge_map(d)
    first_said, first_heard = [], []
    for k, it in km.items():
        for side, lst in (("say", first_said), ("hear", first_heard)):
            ok = sorted((e for e in it[side] if e["ok"]), key=lambda e: e["at"])
            if ok and day_of(ok[0]["at"]) == day:
                lst.append(k)
    gains = {"said_first_time": first_said[:30], "understood_first_time": first_heard[:30], "reviews": via["review"],
             "talks": talks_today, "minutes": minutes}
    gains["ear_words"] = est["words"] if est["asked"] else None
    # #100: he closed the day. #173: a block started after the close opens it again (a second session), until he
    # closes it again; Today then goes from step to step as on any open day
    last_start = max((r.get("at", "") for r in rows if r.get("phase") == "start" and r.get("block") != "close"), default="")
    closed = bool(closed_at) and closed_at >= last_start
    when = plan_when(d, pl, plan_left, day, closed_at)
    es = eased_state(dict(d or {}, dry=dry))
    low = low_plan(d, dry, exclude=pl["id"] if pl else "") if not closed else None
    pickup = None
    if es.get("paused") and pl and pl["id"] == es["paused"] and not low and not closed:  # #188: the low block is done
        pickup = {"plan": pl["id"], "title": blocks[0]["title"] if blocks else "", "step": blocks[0].get("step") if blocks else None}
        blocks = []
    if when == "later" and not closed:  # #177: a plan for another day never becomes tonight's "Next" (12-16: 16c ending
        blocks = []                     # would have offered 17a's first step); the open day shows its work done
    return {"day": day, "done": sorted(ended), "next": blocks[0] if blocks else None, "spine": blocks,
            "more": more, "gains": gains, "started": bool(rows), "minutes": minutes, "budget": budget, "left": left,
            "planned": sum(b["minutes"] for b in blocks), "estimate": est, "closed": closed, "lesson_open": lesson_open,
            "plan": plan_info, **plan_done_today(d, dry, day, pl, done_steps),
            "plan_when": when, "eased": bool(es.get("on")), "pickup": pickup,
            "low_waiting": {"plan": low[0]["id"], "title": low[0].get("priority") or low[0]["id"]} if low else None}


def plan_when(d: dict, pl, plan_left, day: str, closed_at: str):
    """#174 (to_build 20): a plan with steps left, seen on a closed day, is "today" (more for today, agreed after the
    lesson: the lesson reopened) or "later" (next time: another day). The plan's own "for" decides ("today", a date,
    or "later"); without it, a plan written after today's close is today's. Not from the file name."""
    if not (pl and plan_left):
        return None
    f = str(pl.get("for") or "").strip().lower()
    try:
        written = dt.datetime.fromtimestamp(os.path.getmtime(os.path.join(plans_dir(d), pl["id"] + ".plan.json"))).isoformat(timespec="seconds")
    except OSError:
        written = ""
    if f == "today":
        return "today"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", f):  # #177: a dated plan is today's from its day on
        return "today" if f <= day else "later"
    if f:  # "later": the next day it is today's
        return "later" if not written or written[:10] >= day else "today"
    if not closed_at:
        return "today"
    return "today" if written > closed_at and written[:10] == day else "later"


# ---------------------------------------------------------------- closing the day: the nuts and bolts (#100)
# And: "…"
# What the program can count is counted here; what only the agent (Claude, between sessions) can judge is read from the
# learner's plan_notes.json, which the agent keeps (AGENT.md). Each area says what it rests on, so a thin number shows
# as thin.
# ---------------------------------------------------------------- outside time (#187, to_build 23.4, JOURNEY P19)
# One optional line on the day's report: Japanese outside the tutor today, minutes and what (anime, a YouTube video,
# music, a chat). The last entry for a day is the day's answer. Rows: outside.jsonl; in the session return.
def outside_file(d: dict) -> str:
    return os.path.join(LEARNERS, *learner(d), "outside.jsonl")


def outside_today(d: dict, day: str = None) -> dict:
    day = day or day_of()
    rows = [r for r in _jsonl(outside_file(d)) if r.get("day") == day]
    return rows[-1] if rows else {}


def outside_save(d: dict) -> dict:
    m = str(d.get("minutes") or "").strip()
    what = str(d.get("what") or "").strip()[:300]
    if not m.isdigit() and not what:
        return {"error": "nothing to keep"}
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "day": day_of(),
           "minutes": min(1440, int(m)) if m.isdigit() else None, "what": what}
    if d.get("dry") or sim_run():
        return {"ok": True, "dry": True, "row": row}
    with lock:
        with open(outside_file(d), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pl, _, _ = plan_active(d, False)
    if pl:
        plan_write_return(d, pl, False)
    return {"ok": True, "row": row}


def day_close_view(d: dict = None) -> dict:
    tv = today_view(d)
    est = tv["estimate"]
    km = knowledge_map(d)
    hear = collections.Counter(km_state(it["hear"]) for it in km.values())
    say_ = collections.Counter(km_state(it["say"]) for it in km.values())
    talks_all, talks_today = 0, 0
    fn = os.path.join(talk_dir(d), "talk.jsonl")
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("phase") in ("first", "again"):
                talks_all += 1
                talks_today += day_of(r["at"]) == tv["day"]
    nb = max(1, len(est.get("bands") or []))
    areas = [
        {"area": "Everyday words by ear", "what": (f"about {est['words']:,} of the 5,000 most common" if est["asked"] else "not measured yet"),
         "rests_on": f"{est['asked']} quick questions answered", "sure": round(min(1.0, est["asked"] / (15 * nb)), 2),
         "next": "quick questions fill this in; about 15 per band of 1,000 words before the number holds"},
        {"area": "Words met in your texts", "what": f"{hear['growing'] + hear['solid']} understood, {hear['shaky']} shaky",
         "rests_on": f"{len(km)} words with a record", "sure": round(min(1.0, len(km) / 300), 2),
         "next": "every lesson and review adds to it"},
        {"area": "Saying", "what": f"{say_['growing'] + say_['solid']} words said and judged",
         "rests_on": f"{talks_all} talk answers, the warm-ups, Say it in review", "sure": round(min(1.0, talks_all / 20), 2),
         "next": "talks: each answer shows which words come out of your mouth and where English takes over"},
        {"area": "Grammar", "what": "barely mapped", "rests_on": "the pieces shown or not shown in lessons", "sure": 0.1,
         "next": "not measured on its own yet: open"},
    ]
    p = progress()
    tom = (today() + dt.timedelta(days=1)).isoformat()
    due_tom = sum(1 for v in p["items"].values() if v.get("wrong") and v.get("due") and v["due"] <= tom)
    st = state()
    text = lesson_text(st, d)
    nxt = []
    if text:
        doc = load_json(text_path(text["id"]), None) or {}
        n = len(doc.get("sentences") or [])
        nxt.append(f"Lesson: {text['title'] or 'your text'}, from sentence {int(text.get('done') or 0) + 1} of {n}")
    nxt.append(f"Review: {due_tom} words due by tomorrow" if due_tom else "Review: nothing due tomorrow")
    if est["asked"] < 300:
        nxt.append(f"Quick questions: the map of what you know is still thin ({est['asked']} answers)")
    nxt.append("Talk: a question about what you read, or about something you like")
    notes = load_json(os.path.join(LEARNERS, *learner(d), "plan_notes.json"), None) or {}
    return {"day": tv["day"], "minutes": tv["minutes"], "done": tv["done"], "gains": tv["gains"], "closed": tv["closed"],
            "areas": areas, "next_time": nxt, "talks_today": talks_today,
            "dial": notes.get("dial", []), "far": notes.get("far", []), "written": notes.get("written", "")}


# ---------------------------------------------------------------- talk rounds (#92)
# The loop: he talks on a prompt (English
# allowed where Japanese runs out), the gaps are caught (English islands, long pauses), filled from the dictionary,
# drilled, and he says it again. The recording and transcript are kept so Claude can correct them between sessions.
TALK_JSON = os.path.join(HERE, "content", "ja", "talk.json")
_talk_cache = {"m": 0, "v": None}
EN_IRREG = {"lost": "lose", "won": "win", "went": "go", "gone": "go", "ate": "eat", "saw": "see", "seen": "see", "did": "do",
            "done": "do", "made": "make", "took": "take", "bought": "buy", "thought": "think", "felt": "feel", "got": "get",
            "came": "come", "heard": "hear", "said": "say", "told": "tell", "left": "leave", "met": "meet", "ran": "run",
            "spoke": "speak", "wrote": "write", "slept": "sleep", "sat": "sit", "stood": "stand", "understood": "understand",
            "found": "find", "fought": "fight", "taught": "teach", "forgot": "forget", "began": "begin", "drank": "drink",
            "was": "be", "were": "be", "had": "have", "knew": "know", "gave": "give", "chose": "choose", "beat": "beat",
            "kept": "keep", "brought": "bring", "sent": "send", "spent": "spend", "built": "build", "fell": "fall", "held": "hold"}
LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z'\- ]*[A-Za-z]|[A-Za-z]")
KATA_RUN = re.compile(r"[ァ-ヺー]{3,}")
ISLAND_SURE_P = 0.5  # #129: an English island not in the English reading is drilled only if every piece was this sure


def island_sure(w: str, words: list, en_heard: str, mixed_from: str = "ja") -> dict:
    """#129: is an English island one he said? -> {p: Whisper's least sure piece, in_en, sure}."""
    ps = [x.get("p") for x in words if x.get("p") is not None and re.sub(r"[^A-Za-z]", "", x.get("w", ""))
          and re.sub(r"[^A-Za-z]", "", x["w"]).lower() in w.lower()]
    heard = re.findall(r"[a-z']+", (en_heard or "").lower())
    toks = re.findall(r"[a-z']{2,}", w.lower())
    in_en = mixed_from == "en" or (bool(toks) and all(t in heard for t in toks))
    return {"p": min(ps) if ps else None, "in_en": in_en, "sure": in_en or (bool(ps) and min(ps) >= ISLAND_SURE_P)}


def talk_bank() -> dict:
    try:
        m = os.path.getmtime(TALK_JSON)
    except OSError:
        return {"prompts": []}
    if _talk_cache["m"] != m:
        b = load_json(TALK_JSON, {"prompts": []})
        for p in b.get("prompts", []):
            p["ruby"] = _ruby(p["ja"])
            p["help"] = [{"ja": h[0], "en": h[1], "ruby": _ruby(h[0])} for h in p.get("help", [])]
        _talk_cache.update(m=m, v=b)
    return _talk_cache["v"]


def talk_dir(d: dict = None) -> str:
    user, lang = learner(d)
    return os.path.join(LEARNERS, user, lang, "talk")


def en_lemmas(w: str) -> list:
    w = w.lower().strip(" .,!?'\"")
    out = [EN_IRREG[w]] if w in EN_IRREG else []
    if " " not in w:
        if w.endswith("ies"): out.append(w[:-3] + "y")
        if w.endswith("es"): out.append(w[:-2])
        if w.endswith("s") and not w.endswith("ss"): out.append(w[:-1])
        if w.endswith("ed"): out += [w[:-2], w[:-1], w[:-3] if len(w) > 4 and w[-3] == w[-4] else w[:-2]]
        if w.endswith("ing"): out += [w[:-3], w[:-3] + "e", w[:-4] if len(w) > 5 and w[-4] == w[-5] else w[:-3]]
    out.append(w)
    return list(dict.fromkeys(x for x in out if len(x) >= 2))


def en_to_ja(word: str, n: int = 3) -> list:
    """English word -> Japanese candidates from JMdict: [{ja, kana, en, example}], best first. Ranked by how early the
    English is among the entry's meanings, whether JMdict marks the entry common, and how often the word appears in
    the example corpus."""
    db = _dict()
    if not db:
        return []
    found = {}
    for lem in en_lemmas(word):
        for q in (lem, "to " + lem):
            for eid, kj, kn, se, com in db.execute("SELECT id, kanji, kana, senses, common FROM entry WHERE senses LIKE ? LIMIT 600", (f'%"{q}"%',)):
                best = None
                for si, sn in enumerate(json.loads(se)[:4]):
                    g = [x.lower() for x in sn.get("gloss", [])]
                    if q in g:
                        sc = si * 3 + g.index(q)
                        best = sc if best is None else min(best, sc)
                if best is None:
                    continue
                kjl, knl = json.loads(kj or "[]"), json.loads(kn or "[]")
                head = (kjl or knl or [""])[0]
                if not head:
                    continue
                score = best + (0 if com else 6)
                if eid not in found or score < found[eid]["score"]:
                    first = json.loads(se)[0].get("gloss", [])[:3]
                    found[eid] = {"ja": head, "kana": (knl or [""])[0], "en": ", ".join(first), "score": score}
    out = sorted(found.values(), key=lambda x: x["score"])[:12]
    kdb = _kanji_db()
    for c in out:
        c["freq"], c["example"] = 0, None
        if kdb:
            try:
                c["freq"] = kdb.execute("SELECT COUNT(*) FROM sw WHERE word=?", (c["ja"],)).fetchone()[0]
                r = kdb.execute("SELECT s.ja, s.en FROM sw JOIN sent s ON s.id=sw.id WHERE sw.word=? ORDER BY sw.n LIMIT 1", (c["ja"],)).fetchone()
                if r:
                    c["example"] = {"ja": r[0], "en": r[1]}
            except Exception:  # noqa: BLE001
                pass
        c["score"] -= min(4.0, math.log10(c["freq"] + 1) * 1.5)
    out.sort(key=lambda x: x["score"])
    for c in out:
        c["ruby"] = _ruby(c["ja"])
        c.pop("score", None)
    return out[:n]


def _pauses(raw: bytes, min_s: float = 0.9) -> dict:
    """Silences inside the answer, from the audio itself (no recogniser): [{s, e}] and the speaking span."""
    import wave as _w
    with _w.open(io.BytesIO(raw)) as w:
        rate, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        fr = w.readframes(n)
    import array
    a = array.array("h"); a.frombytes(fr)
    if ch > 1:
        a = a[::ch]
    hop = int(rate * 0.02)
    en = [sum(abs(x) for x in a[i:i + hop]) / max(1, hop) for i in range(0, len(a) - hop, hop)]
    if not en:
        return {"pauses": [], "start": 0, "end": 0}
    srt = sorted(en)
    floor, top = srt[int(len(srt) * 0.1)], srt[int(len(srt) * 0.95)]
    th = floor + (top - floor) * 0.12
    sp = [e > th for e in en]
    if not any(sp):
        return {"pauses": [], "start": 0, "end": 0}
    first, last = sp.index(True), len(sp) - 1 - sp[::-1].index(True)
    out, i = [], first
    while i <= last:
        if not sp[i]:
            j = i
            while j <= last and not sp[j]:
                j += 1
            if (j - i) * 0.02 >= min_s:
                out.append({"s": round(i * 0.02, 2), "e": round(j * 0.02, 2)})
            i = j
        else:
            i += 1
    return {"pauses": out, "start": round(first * 0.02, 2), "end": round(last * 0.02, 2)}


def _talk_known(lang: str) -> dict:
    """His words: the drill cards, by dictionary form."""
    out = {}
    for d in drill_bank(lang):
        for c in d.get("cards", []):
            out[c["ja"]] = c["en"]
    return out


def talk_snag(d: dict) -> dict:
    """One spoken answer to a talk prompt -> what he said, its gaps and its numbers. d: wav, prompt, round, dry."""
    lang = learner(d)[1]
    st = hear_state()
    if not st or not st.get("ready"):
        if not st:
            hear_start()
        return {"error": (st or {}).get("error") or "local listening is starting"}
    import base64
    raw = base64.b64decode(d["wav"])
    req = urllib.request.Request(HEAR + "/", json.dumps({"wav": d["wav"], "lang": "ja", "both": True}).encode(), {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())
    if r.get("error"):
        return r
    ja_r, en_r = r.get("ja") or {}, r.get("en") or {}
    ja = cleaned_reading(ja_r.get("text", "")) or ""
    en = cleaned_reading(en_r.get("text", "")) or ""
    en_heard = en
    words = ja_r.get("words") or []
    # Whisper's Japanese reading sometimes drops the English words altogether (友達に lost しました → 友達にしました)
    # while its "English" reading of the same audio keeps the mix. Then that one is the transcript.
    if not LATIN_RUN.search(ja) and LATIN_RUN.search(en) and re.search("[\u3040-\u30ff\u3400-\u9fff]", en):
        ja, en, words, mixed_from = en, "", en_r.get("words") or [], "en"
    else:
        mixed_from = "ja"
    pz = _pauses(raw)
    # English islands: Latin letters in the Japanese reading, and katakana runs that are no Japanese word
    gaps, db = [], _dict()
    for m in LATIN_RUN.finditer(ja):
        w = m.group(0).strip()
        if w.lower() in ("ok", "okay", "a", "i"):
            continue
        # #129: an island Whisper made up is not a word he reached for (12-13: 「えっと」 + a long pause came back as
        # 「えっとAway」 and the drill had him say 脇). It is drilled only when it is sure: the English reading of the same
        # audio has it too, or Whisper was sure of every piece of it. Replayed clips: real islands (unsettling, "I'm
        # doing okay", happened) are in the English reading; "Away" (p .01/.46) and "Reno Tamadachi" (俺の友達, p .04)
        # are not. Six islands is a small base; the threshold is a guess.
        gaps.append({"kind": "english", "said": w, "at": m.start(), "fills": en_to_ja(w), **island_sure(w, words, en_heard, mixed_from)})
    for m in KATA_RUN.finditer(ja):
        w = m.group(0)
        known = db and db.execute("SELECT 1 FROM form WHERE form=? LIMIT 1", (w,)).fetchone()
        if not known:
            gaps.append({"kind": "katakana", "said": w, "at": m.start(), "fills": []})
    gaps.sort(key=lambda g: g["at"])
    # a pause goes after the last word that ended before it
    for p in pz["pauses"]:
        pos = 0
        acc = ""
        for w in words:
            if w["e"] <= p["s"] + 0.05:
                acc += w["w"]
        k = ja.replace(" ", "").find(acc.replace(" ", "")) if acc else -1
        pos = (k + len(acc.replace(" ", ""))) if k >= 0 else 0
        p["at"] = pos
        p["before"] = ja.replace(" ", "")[max(0, pos - 8):pos]
    # the local model picks among the dictionary's candidates, with his whole meaning (Whisper's English reading) as
    # context. It only chooses; every candidate is a dictionary entry.
    multi = [g for g in gaps if len(g["fills"]) > 1]
    if multi and ollama_up():
        try:
            lines = "\n".join(f'{i}. "{g["said"]}": ' + " | ".join(f'{k}) {c["ja"]} ({c["en"]})' for k, c in enumerate(g["fills"])) for i, g in enumerate(multi))
            j = llm("You choose dictionary entries. Answer only with JSON.",
                    f'A learner said, mixing English into Japanese: "{ja}"\n' + (f'What they meant, in English: "{en}"\n' if en else '') +
                    f'For each English word below, pick the number of the Japanese entry that fits what they meant.\n{lines}',
                    {"type": "object", "properties": {"picks": {"type": "array", "items": {"type": "integer"}}}, "required": ["picks"]}, tries=1)
            for g, k in zip(multi, j.get("picks", [])):
                if isinstance(k, int) and 0 < k < len(g["fills"]):
                    g["fills"].insert(0, g["fills"].pop(k)); g["picked_by"] = "model"
        except Exception:  # noqa: BLE001
            log.warning("talk: model pick failed")
    try:
        kn = km_known(d)
        for g in gaps:
            for c in g["fills"][:3]:
                ps = pick_sentences(c["ja"], kn, 1)
                if ps and not ps[0]["unknown"]:
                    c["example"] = {"ja": ps[0]["ja"], "en": ps[0]["en"], "all_known": True}
    except Exception:  # noqa: BLE001
        log.exception("talk: picker")
    jaonly = LATIN_RUN.sub("", ja)
    mora = len(say_kana(jaonly)) if jaonly.strip() else 0
    span = max(0.1, pz["end"] - pz["start"])
    paused = sum(p["e"] - p["s"] for p in pz["pauses"])
    known = _talk_known(lang)
    lem = {t.get("lemma", "").split("-")[0] for t in tokens(jaonly)} if jaonly.strip() else set()
    used = sorted(k for k in known if k in jaonly or k in lem)
    stats = {"seconds": round(span, 1), "mora": mora, "mora_min": round(mora / max(0.1, span - paused) * 60), "paused": round(paused, 1),
             "pauses": len(pz["pauses"]), "english": sum(1 for g in gaps if g["kind"] == "english"), "katakana": sum(1 for g in gaps if g["kind"] == "katakana"),
             "fluency": speech_measures(raw, d.get("lead"), mora)}  # #16
    aimed = []
    for t in (d.get("targets") or [])[:3]:
        tj = str(t.get("ja", ""))[:20]
        if not tj:
            continue
        hit = tj in jaonly or _km_lemma(tj) in lem or (len(tj) > 1 and tj[:-1] in jaonly)
        aimed.append({"ja": tj, "used": bool(hit)})
        if not hit and not any(g["fills"] and g["fills"][0]["ja"] == tj for g in gaps):  # already a gap: once is enough
            ent = (en_to_ja(t.get("en", ""), 5) if t.get("en") else [])
            f = next((x for x in ent if x["ja"] == tj), None) or {"ja": tj, "kana": say_kana(tj), "en": str(t.get("en", "")), "ruby": _ruby(tj)}
            # not every aimed word that did not come out is a drill item ("that's just too many items ... use it
            # to weigh how good of a drill item it would be"). Its weight: how common the word is, and how often it
            # was aimed at before and did not come out. Only the heaviest one is drilled, and only past a bar.
            rank = _JoinedRanks({k: x["rank"] for k, x in core_by_ja().items()}).get(tj, 99999)
            before = talk_avoided(d).get(tj, 0)
            weight = (2.0 if rank <= 1000 else 1.0 if rank <= 3000 else 0.5) + 1.5 * before
            gaps.append({"kind": "aimed", "said": str(t.get("en", "")) or tj, "at": len(ja), "fills": [f], "weight": weight,
                         "avoided_before": before, "rank": rank if rank < 99999 else None,
                         "story": bool(t.get("story")), "from_ja": str(t.get("from_ja", ""))[:80], "met_as": str(t.get("met_as", ""))[:20]})
    am = sorted((g for g in gaps if g["kind"] == "aimed" and not g.get("story")), key=lambda g: -g["weight"])
    for i, g in enumerate(am):
        g["drill"] = i == 0 and g["weight"] >= 2.5
    for g in gaps:  # #101: the story word is there to be drilled, with the place he met it
        if g["kind"] == "aimed" and g.get("story"):
            g["drill"] = True
    out = {"ja": ja, "en": en, "from": mixed_from, "gaps": gaps, "pauses": pz["pauses"], "stats": stats, "used": used, "aimed": aimed, "ms": r.get("ms")}
    if not d.get("dry") and not sim_run():
        os.makedirs(talk_dir(d), exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        with open(os.path.join(talk_dir(d), stamp + ".wav"), "wb") as f:
            f.write(raw)
        out["clip"] = stamp
    return out


# ---- #16: speaking measures at the research standard (Tutor chat request 16; notes/DOCTRINE.md §5, §5b)
FLUENCY_CUT = 0.25  # s: the cut-off fluency studies use (0.25-0.3). The 0.9 s list stays for the page's chips
FREEZE_S = 3.0  # s: a silent gap this long is a freeze (a filler is sound, so a silence from the audio has none)


def speech_measures(raw: bytes, lead=None, mora: int = 0) -> dict:
    """Pauses, onset and freezes from the audio's loudness, never from Whisper's text (it drops fillers like えーと).
    lead: seconds from the end of the partner's line to the start of the recording, so onset = lead + first sound.
    mora (from the transcript) gives the rates and mean length of run; the pauses do not depend on it."""
    pz = _pauses(raw, FLUENCY_CUT)
    if pz["end"] <= pz["start"]:
        return {"cut": FLUENCY_CUT, "spoke": False}
    ps, span = pz["pauses"], max(0.01, pz["end"] - pz["start"])
    paused = sum(x["e"] - x["s"] for x in ps)
    out = {"cut": FLUENCY_CUT, "spoke": True, "span": round(span, 2), "pauses": len(ps), "paused": round(paused, 2),
           "pause_mean": round(paused / len(ps), 2) if ps else 0, "freezes": sum(1 for x in ps if x["e"] - x["s"] >= FREEZE_S),
           "runs": len(ps) + 1}
    try:
        lead = float(lead) if lead is not None else None
    except (TypeError, ValueError):
        lead = None
    if lead is not None and 0 <= lead < 30:
        out["onset"] = round(lead + pz["start"], 2)
        out["freeze_at_start"] = out["onset"] >= FREEZE_S
    if mora:
        out.update({"mora": mora, "mlr": round(mora / out["runs"], 1), "speech_rate": round(mora / span * 60),
                    "artic_rate": round(mora / max(0.1, span - paused) * 60)})
    return out


# ---- #15: scenes, rehearsed trip exchanges in talk (Tutor chat request 15; notes/DOCTRINE.md §5, §5b). The same
# exchange `repeat` times with a shrinking time budget, then once varied. The partner (local model) asks back when it
# did not understand and prompts, never recasts, on the plan's 1-2 targets.
SCENE_SHRINK = (1.0, 0.8, 0.67, 0.55)
SCENE_SCHEMA = {"type": "object", "properties": {"understood": {"type": "boolean"}, "kind": {"type": "string", "enum": ["reply", "askback", "prompt", "close"]},
                "ja": S, "en": S, "goal_reached": {"type": "boolean"}, "why": S}, "required": ["understood", "kind", "ja", "en", "goal_reached", "why"]}


def scene_args(a) -> dict:
    """A plan step's scene, cleaned: the fields the Tutor chat writes, with defaults."""
    a = a if isinstance(a, dict) else {}
    t = lambda k, n=200: str(a.get(k) or "").strip()[:n]
    num = lambda k, lo, hi, dflt: max(lo, min(hi, int(a.get(k) or dflt))) if str(a.get(k) or dflt).isdigit() else dflt
    sc = {"situation": t("situation"), "situation_en": t("situation_en"), "his_role": t("his_role", 80), "partner_role": t("partner_role", 80),
          "goal": t("goal"), "opening": t("opening", 120), "opening_en": t("opening_en"), "vary": t("vary", 300),
          "targets": [x if isinstance(x, (str, dict)) else str(x) for x in (a.get("targets") or [])][:3],
          "repeat": num("repeat", 1, 5, 3), "seconds": num("seconds", 30, 600, 150), "max_turns": num("max_turns", 2, 16, 8),
          "faster": bool(a.get("faster")), "board": t("board", 20)}  # #189: which Gate 1 scene this is
    # #176 (to_build 21): a handful of small goals (a cafe: drink, hot or iced, size, here or to go, pay), raised one per
    # partner line in the listed order; per_run draws a subset (the first goal always) so the runs differ
    # a goal may be {"goal": "hot or iced", "says": ["ホット", "アイス"]}: words that settle it when he answers it early
    gl = [x if isinstance(x, dict) else {"goal": x} for x in (a.get("goals") or [])]
    gl = [x for x in gl if str(x.get("goal") or "").strip()][:8]
    sc["goals"] = [str(x["goal"]).strip()[:100] for x in gl]
    sc["goal_says"] = {str(x["goal"]).strip()[:100]: [str(w).strip() for w in (x.get("says") or []) if str(w).strip()][:12] for x in gl}
    # and "ask": the clerk's question for it, said as written (the 12B writer drifts to the size question)
    sc["goal_ask"] = {str(x["goal"]).strip()[:100]: [str(x["ask"]).strip()[:60], str(x.get("ask_en") or "").strip()[:120]] for x in gl if str(x.get("ask") or "").strip()}
    sc["per_run"] = num("per_run", 1, 8, len(sc["goals"]) or 1)
    if sc["goals"] and not sc["goal"]:
        sc["goal"] = "; ".join(sc["goals"])[:200]
    sc["id"] = hashlib.sha1(f"{sc['situation']}|{sc['goal']}|{sc['opening']}".encode()).hexdigest()[:10]
    sc["runs"] = sc["repeat"] + (1 if sc["vary"] else 0)
    G, n = sc["goals"], min(sc["per_run"], len(sc["goals"]))
    sc["seed"] = str(a.get("seed") or "")[:40]  # #183: the plan step, so a scene repeated in a later plan varies its later runs
    sd = f"{sc['id']}|{sc['seed']}" if sc["seed"] else sc["id"]
    # #183: after the first run (the first n goals, in order), each run raises the goals raised least so far; the seed breaks
    # ties (12-17: a sampled run could repeat the first one exactly, and runs 2-3 of 17a's cafe were the same set)
    used, rg = {g: 0 for g in G}, []
    for k in range(sc["runs"] if G else 0):
        if k == 0 or n >= len(G):
            pick = list(range(min(n, len(G))))
        else:
            rnd = random.Random(f"{sd}|{k}")
            last = set(rg[-1]) if rg else set()
            rest = sorted(range(1, len(G)), key=lambda i: (used[G[i]], G[i] in last, rnd.random()))
            pick = [0] + sorted(rest[:n - 1])
        for i in pick:
            used[G[i]] += 1
        rg.append([G[i] for i in pick])
    sc["run_goals"] = rg
    if G and sc["vary"]:  # #179: the varied run's surprise is one more small goal, raised on its own line before the last
        for k in range(sc["repeat"], sc["runs"]):
            rg = sc["run_goals"][k]
            rg.insert(max(1, len(rg) - 1), ("surprise: " + sc["vary"])[:100])
    sc["budgets"] = [round(sc["seconds"] * SCENE_SHRINK[min(k, len(SCENE_SHRINK) - 1)]) for k in range(sc["repeat"])] + ([sc["seconds"]] if sc["vary"] else [])
    return sc


def _scene_line(ja: str, en: str, kind: str, goal: bool = False, by: str = "model", why: str = "") -> dict:
    return {"ja": ja, "en": en, "ruby": _ruby(ja), "kind": kind, "goal_reached": goal, "by": by, "why": why}


SCENE_JUDGE_SCHEMA = {"type": "object", "properties": {
    "understood": {"type": "boolean"}, "unclear": S,
    "targets": {"type": "array", "items": {"type": "object", "properties": {"target": S, "said": S,
                "status": {"type": "string", "enum": ["right", "wrong", "absent"]}}, "required": ["target", "said", "status"]}},
    "goal_reached": {"type": "boolean"}, "why": S}, "required": ["understood", "unclear", "targets", "goal_reached", "why"]}


def _scene_slot(t, heard: str):
    """A slot target {"after": "コーヒー", "form": "を"}, checked in code: what follows the word in the heard line. None for a
    free-text target (the model judges those; a 12B model misquotes what was said, so slots are the reliable kind)."""
    if not (isinstance(t, dict) and t.get("after") and t.get("form")):
        return None
    name = f"{t['after']}{t['form']}"
    k = heard.find(str(t["after"]))
    if k < 0:
        return {"target": name, "said": "", "status": "absent", "by": "code"}
    rest = re.sub(r"^[\s、。]+", "", heard[k + len(str(t["after"])):])
    # #175: only a particle after the word fills the slot (12-16: です, お願い and nothing at all were each echoed back as a
    # wrong particle, 「コーヒーで？」 「コーヒーお？」); a word with no particle is absent, never wrong
    nx = None
    try:  # the token after the word, read in the whole line (alone, 「でお願い」 reads で as a copula)
        at, end = 0, len(heard) - len(rest)
        for x in tokens(heard):
            s = x.get("s", "")
            j = heard.find(s, at) if s else -1
            if j < 0:
                break
            at = j + len(s)
            if j >= end and s.strip(" \u3000、。"):
                nx = x
                break
    except Exception:  # noqa: BLE001
        nx = None
    if not nx or nx.get("pos") != "助詞":
        return {"target": name, "said": str(t["after"]), "status": "absent", "by": "code"}
    said = nx["s"]
    return {"target": name, "said": f"{t['after']}{said}", "status": "right" if said == str(t["form"]) else "wrong", "by": "code"}


SCENE_JUDGE_GOALS_SCHEMA = {**SCENE_JUDGE_SCHEMA, "properties": {**SCENE_JUDGE_SCHEMA["properties"], "handled": {"type": "array", "items": {"type": "integer"}}},
                            "required": SCENE_JUDGE_SCHEMA["required"] + ["handled"]}


def _scene_judge(sc: dict, hist: str, heard: str, heard_en: str, open_goals: list = None) -> dict:
    """One look at the learner's line: understood? each target right / wrong / absent? goal reached? {} when the model fails.
    #176: with open_goals, also which of them (numbered from 1) this line settles."""
    tg = "\n".join(f"- {t if isinstance(t, str) else json.dumps(t, ensure_ascii=False)}" for t in sc["targets"]) or "(none)"
    q = (f"Scene: {sc['situation']} ({sc['situation_en']}). Partner: {sc['partner_role']}. Learner: {sc['his_role']}.\n"
         f"The learner's goal: {sc['goal']}\nThe exchange so far:\n{hist}\n\nThe learner just said (speech recognition): \u300c{heard}\u300d"
         + (f"\nAn English reading of the same audio: {heard_en}" if heard_en else "")
         + f"\n\nTargets:\n{tg}\n\nJudge strictly:\n"
         "- understood: could a Japanese clerk tell what the learner wants from this line alone plus the exchange? If a key word is "
         "missing or garbled, false, and name the unclear part in unclear.\n"
         "- targets: for EACH target, quote what the learner said in that slot (said) and give status: right, wrong (a different or "
         "wrong form in that slot, e.g. が or に where を belongs), or absent (the line has no such slot). A wrong particle "
         "is wrong even when the meaning still comes through. If this line has no place for the target at all (a different "
         "request, another word), the status is absent, never wrong.\n"
         "- goal_reached: true once everything in the goal has been done in the exchange, counting this line. A request that "
         "finishes the last part of the goal (for example choosing how to pay) counts as done.")
    if open_goals:
        q += ("\n- handled: the numbers of these open goals that this line settles (it answers what was asked, or states the "
              "choice, even in very simple words or without particles). A goal is settled only by words that state it: naming a drink "
              "settles the drink (and hot or iced if it says ホット or アイス), never the size, where to drink it or how to pay. Never "
              "infer a choice that was not said. A goal the line does not touch is not handled. "
              "Open goals:\n" + "\n".join(f"{i + 1}. {g}" for i, g in enumerate(open_goals)))
    try:
        j = llm("You judge one line a beginner said in a rehearsed exchange. Answer only with JSON.", q,
                SCENE_JUDGE_GOALS_SCHEMA if open_goals else SCENE_JUDGE_SCHEMA, temperature=0.1, tries=1)
        return j if isinstance(j, dict) and "understood" in j else {}
    except Exception:  # noqa: BLE001
        log.warning("scene: judge failed")
        return {}


def _scene_goals(g) -> list:
    """#176: the run's goals as the page carries them: [{goal, status: open | handled | after_askback, asked}]."""
    out = []
    for x in (g or [])[:8]:
        x = x if isinstance(x, dict) else {"goal": str(x)}
        if str(x.get("goal") or "").strip():
            st = x.get("status") if x.get("status") in ("open", "handled", "after_askback") else "open"
            out.append({"goal": str(x["goal"]).strip()[:100], "status": st, "asked": bool(x.get("asked"))})
    return out


def _scene_goal_turn(sc: dict, ask: str, hist: str, heard: str, heard_en: str, gs: list) -> dict:
    """#176: one partner line in a run of several small goals. The judge says which open goals his line settled; the
    line then raises the next open goal (one question), asks back, prompts on a slot, or closes when none is left."""
    openi = [i for i, g in enumerate(gs) if g["status"] == "open"]
    jd = {}
    for _ in range(2):
        jd = _scene_judge(sc, hist, heard, heard_en, [gs[i]["goal"] for i in openi])
        if jd:
            break
    if not jd:
        return {"error": "the partner could not judge that line"}
    slots = [_scene_slot(t, heard) for t in sc["targets"]]
    if any(slots):
        free = [x for t, x in zip(sc["targets"], jd.get("targets") or []) if _scene_slot(t, heard) is None]
        jd["targets"] = [s for s in slots if s] + free
    wrong = [t for t in jd.get("targets") or [] if t.get("status") == "wrong"]
    cur = openi[0] if openi else None
    if not jd.get("understood"):
        if cur is not None:
            gs[cur]["asked"] = True
        kind, note = "askback", (f" Unclear part: {jd.get('unclear')}." if jd.get("unclear") else "")
    else:
        # #179: the judge (12B) credits goals from a drink order alone (dry cafe test: size, here or to go). A line settles
        # the goal just raised; a later one only when one of its own words was said (the goal's "says").
        says = sc.get("goal_says") or {}
        for n in jd.get("handled") or []:
            if isinstance(n, int) and 1 <= n <= len(openi):
                g = gs[openi[n - 1]]
                if openi[n - 1] != cur and not any(w in heard for w in says.get(g["goal"]) or []):
                    continue
                g["status"] = "after_askback" if g["asked"] else "handled"
        left = [g for g in gs if g["status"] == "open"]
        if wrong:
            kind, note = "prompt", ""
        elif not left:
            kind, note = "close", " Every goal is done: close the exchange in one short line (thanks, here you are), with no question in it."
        else:
            moved = cur is None or gs[cur]["status"] != "open"
            later = [g["goal"] for g in left[1:]]
            fixed = (sc.get("goal_ask") or {}).get(left[0]["goal"]) if moved else None
            if fixed:  # the plan's own question for this goal
                out = _scene_line(fixed[0], fixed[1], "reply", by="plan", why=f"goal: {left[0]['goal']}")
                out.update(understood=True, judge=jd, goals=gs)
                return out
            nxt = re.sub(r"^surprise:\s*", "", left[0]["goal"])
            kind, note = "reply", (f" Next, raise this one thing, as ONE short question: {nxt}. Do not ask about anything "
                                   f"else{(' (not yet: ' + ', '.join(later) + ')') if later else ''}; nothing outside this list." if moved else
                                   f" The learner has not settled this yet: {left[0]['goal']}. Reply to what they said, then ask about it again, simply.")
    if kind == "prompt" and wrong[0].get("by") == "code":
        said = wrong[0].get("said") or ""
        out = _scene_line(f"すみません、{said}？", f"Sorry, {said}?", "prompt", by="rule", why=f"slot {wrong[0].get('target')}: heard {said}")
        out.update(understood=True, judge=jd, goals=gs)
        return out
    ask += (f"\n\nA judge already decided: kind = \"{kind}\"." + note
            + (f" The slip to prompt on: {wrong[0].get('target')} (they said: {wrong[0].get('said')}). Point at the slot, never say the right form." if kind == "prompt" else "")
            + " Ask at most one question in your line. Write that line.")
    for attempt in range(2):
        try:
            j = llm("You play one side of a short everyday exchange in Japan, for a beginner rehearsing it. Answer only with JSON.",
                    ask, SCENE_SCHEMA, temperature=0.4 + 0.2 * attempt, tries=1)
            ja = (j.get("ja") or "").strip()
            en = (j.get("en") or "").strip()
            qs = re.findall(r"[^。？?！!]*[？?]", ja)
            if len(qs) >= 2:  # #179: one question a line (dry cafe test: 「サイズは…？あと、ポイントカードは…？」)
                if attempt == 0:
                    ask += f"\nYour line asked {len(qs)} things. Ask only about the one named above, in one question."
                    continue
                ja, en = qs[-1].strip("、 "), ""
            if 1 <= len(ja) <= 70:
                out = _scene_line(ja, en, kind, kind == "close", why=str(j.get("why") or "")[:200])
                out.update(understood=bool(jd.get("understood")), judge=jd, goals=gs)
                return out
        except Exception:  # noqa: BLE001
            log.warning("scene: model failed")
    return {"error": "the partner could not answer"}


def scene_turn(d: dict) -> dict:
    """The partner's next line. d: scene, history [{who, ja}], heard (his line, Whisper), heard_en, vary, start."""
    sc = scene_args(d.get("scene"))
    vary = bool(d.get("vary")) and bool(sc["vary"])
    role = f"Scene: {sc['situation']}\nYou are: {sc['partner_role']}. The learner is: {sc['his_role']}.\nThe learner's goal: {sc['goal']}.\n"
    if d.get("start"):
        if not vary or not ollama_up():
            return _scene_line(sc["opening"], sc["opening_en"], "reply", by="plan")
        try:
            j = llm("You write one line of an everyday exchange in Japan. Answer only with JSON.",
                    role + f"Your usual opening line: {sc['opening']}\nSay the same thing in different words, as a real person might "
                    f"(at most 40 characters, polite everyday Japanese). {sc['vary']}\n" + ("Ask ONE question only: anything else the variation adds comes in a later line.\n" if sc.get("goals") else "") + "Give its English meaning too.",
                    TALK_AIM_SCHEMA, temperature=0.7, tries=1)
            ja = (j.get("ja") or "").strip()
            if 2 <= len(ja) <= 60:
                return _scene_line(ja, (j.get("en") or "").strip(), "reply", by="model")
        except Exception:  # noqa: BLE001
            log.warning("scene: varied opening failed")
        return _scene_line(sc["opening"], sc["opening_en"], "reply", by="plan")
    heard, heard_en = str(d.get("heard") or "")[:400], str(d.get("heard_en") or "")[:400]
    nja = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", heard))
    if nja < 1 or nja + len(re.findall(r"[A-Za-zＡ-Ｚａ-ｚ0-9０-９]", heard)) < 2:  # nothing Japanese came through: ask again, never smooth over
        # (#179: 「Mで」 was asked back six times; a size letter beside one kana is an answer)
        return _scene_line("すみません、もう一度お願いします。", "Sorry, once more please.", "askback", by="rule", why="no Japanese heard")
    # #175: he asked for it again or slower (12-16: 「ゆっくりお願いします」 got 「コーヒーですか？」): the last line again, slowly
    last = next((h for h in reversed(d.get("history") or []) if h.get("who") == "partner" and h.get("ja")), None)
    if last and re.search(r"ゆっくり|もう一度|もういちど|もう一回|もういっかい", heard) and len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", heard)) <= 14:
        out = _scene_line(str(last["ja"]), str(last.get("en") or ""), "repeat", by="rule", why="asked to hear it again")
        out["slow"], out["understood"] = True, True
        return out
    if not ollama_up():
        return {"error": "the partner needs the local model, which is not running"}
    hist = "\n".join(f"{'you' if h.get('who') == 'partner' else 'learner'}: {str(h.get('ja', ''))[:120]}" for h in (d.get("history") or [])[-12:])
    tg = json.dumps(sc["targets"], ensure_ascii=False) if sc["targets"] else "none"
    ask = (role + ((f"This run is VARIED: {sc['vary']} Word your lines differently from before, and add one question the learner may not expect.\n"
                    if not d.get("goals") else "This run is VARIED: word your lines differently from before.\n") if vary else "")
           + f"The exchange so far:\n{hist}\n\nThe learner just said (speech recognition, it may mishear): 「{heard}」"
           + (f"\nAn English reading of the same audio: {heard_en}" if heard_en else "") + "\n\nRules:\n"
           "- You understand only Japanese, and only what was actually said. If you cannot tell what the learner means, or a key part "
           "is missing or unclear, ask back about that part in short polite Japanese (「すみません、〜ですか？」, 「もう一度お願いします」). "
           "Never guess generously; never answer as if you understood. kind = \"askback\".\n"
           f"- Targets to watch: {tg}. If the learner gets one of these wrong, do NOT say the right form: prompt them to fix it by "
           "pointing at the slot (for example 「駅に？駅で？」). kind = \"prompt\". Only for these targets; let every other mistake go "
           "if you still understand.\n"
           f"- Otherwise reply as {sc['partner_role']} would, moving the exchange on: ONE short line (at most 40 characters), polite "
           "everyday Japanese, very common words. kind = \"reply\".\n"
           "- When the learner's goal is reached, say one short closing line, goal_reached true, kind = \"close\".\n"
           "- en: the English meaning of your line. why: one short English note on why you chose this kind.")
    gs = _scene_goals(d.get("goals"))
    if gs:
        return _scene_goal_turn(sc, ask, hist, heard, heard_en, gs)
    # #168 fix (model test 12-16: one call never prompted on a target slip and never closed): judge first, then write
    # the line of the kind the judgement picks. The judge looks at targets and the goal one by one.
    jd = _scene_judge(sc, hist, heard, heard_en)
    slots = [_scene_slot(t, heard) for t in sc["targets"]]
    if jd and any(slots):
        free = [x for t, x in zip(sc["targets"], jd.get("targets") or []) if _scene_slot(t, heard) is None]
        jd["targets"] = [s for s in slots if s] + free
    if jd:
        wrong = [t for t in jd.get("targets") or [] if t.get("status") == "wrong"]
        kind = ("askback" if not jd.get("understood") else "prompt" if wrong else "close" if jd.get("goal_reached") else "reply")
        if kind == "prompt" and wrong[0].get("by") == "code":  # his own slip echoed as a question: the right form is never said
            said = wrong[0].get("said") or ""
            out = _scene_line(f"すみません、{said}？", f"Sorry, {said}?", "prompt", by="rule", why=f"slot {wrong[0].get('target')}: heard {said}")
            out["understood"], out["judge"] = True, jd
            return out
        ask += (f"\n\nA judge already decided: kind = \"{kind}\"." + (f" The slip to prompt on: {wrong[0].get('target')} (they said: {wrong[0].get('said')}). Point at the slot, never say the right form." if kind == "prompt" else "")
                + (f" Unclear part: {jd.get('unclear')}." if kind == "askback" and jd.get("unclear") else "") + " Write that line.")
    for attempt in range(2):
        try:
            j = llm("You play one side of a short everyday exchange in Japan, for a beginner rehearsing it. Answer only with JSON.",
                    ask, SCENE_SCHEMA, temperature=0.4 + 0.2 * attempt, tries=1)
            ja = (j.get("ja") or "").strip()
            if 1 <= len(ja) <= 70 and j.get("kind") in ("reply", "askback", "prompt", "close"):
                k = kind if jd else j["kind"]
                out = _scene_line(ja, (j.get("en") or "").strip(), k, k == "close" or (not jd and bool(j.get("goal_reached"))),
                                  why=str(j.get("why") or "")[:200])
                out["understood"] = bool(jd.get("understood")) if jd else bool(j.get("understood"))
                if jd:
                    out["judge"] = jd
                return out
            log.info("scene: bad line (%s), again", ja[:40])
        except Exception:  # noqa: BLE001
            log.warning("scene: model failed")
    return {"error": "the partner could not answer"}


REVIEW_NEIGHBOURS = os.path.join(HERE, "content", "ja", "review_neighbours.json")


def review_neighbour(d: dict) -> dict:
    """#171: one easy Japanese word next to a review word (near in meaning, its opposite, or what it is part of): the
    review's second rung, in place of the model's English riddles. Written once by the local model, checked (never the
    word, its kanji or its reading), kept in content/ja/review_neighbours.json for every learner."""
    ja = str(d.get("ja") or "").strip("〜~～ ")[:20]
    if not ja:
        return {}
    cache = load_json(REVIEW_NEIGHBOURS, None) or {}
    if isinstance(cache.get(ja), dict):
        return {} if cache[ja].get("none") else cache[ja]
    if not ollama_up():
        return {}
    sch = {"type": "object", "properties": {"ja": S, "kind": {"type": "string", "enum": ["near", "opposite", "part of"]}, "en": S},
           "required": ["ja", "kind", "en"]}
    rd = hira(str(d.get("reading") or ""))
    q = (f"Word: {ja}" + (f" (read {rd})" if rd else "") + (f", meaning: {str(d.get('en'))[:80]}" if d.get("en") else "")
         + (f"\nIn this sentence: {str(d.get('sentence'))[:200]}" if d.get("sentence") else "")
         + "\n\nGive ONE very easy, very common Japanese word (at most 6 characters) that a beginner already knows and that sits "
           "next to this word: nearly the same meaning (near), its opposite (opposite), or the bigger thing it is part of "
           "(part of). Never the word itself, none of its kanji, never a word that contains it. Write it as a beginner reads "
           "it: kana, or only the most basic kanji. en: its English, for the record.")
    kanji = {c for c in ja if KANJI.search(c)}
    for t in (0.2, 0.6):
        try:
            j = llm("You help a beginner of Japanese recall a word from an easier word next to it. Answer only with JSON.", q, sch,
                    temperature=t, tries=1)
        except Exception:  # noqa: BLE001
            continue
        w = str(j.get("ja") or "").strip("「」 。")
        kind = j.get("kind") if j.get("kind") in ("near", "opposite", "part of") else "near"
        # a second look, cold (model test 12-16: 潤 -> かわ "river", 確に -> いいえ, 色 "part of" 赤): kept only if it holds
        try:
            ck = llm("You check one claim about Japanese words. Answer only with JSON.",
                     f"「{ja}」" + (f" ({str(d.get('en'))[:60]})" if d.get("en") else "") + f" and 「{w}」"
                     + (f" ({str(j.get('en'))[:40]})" if j.get("en") else "") + ". Claim: in everyday Japanese these two words are closely "
                     "related in meaning (nearly the same, opposites, or one belongs with the other, as 頬 with 顔 or 冷たい with "
                     "あつい), so the second could help a learner recall the first. holds: true or false.",
                     {"type": "object", "properties": {"holds": {"type": "boolean"}}, "required": ["holds"]}, temperature=0, tries=1)
        except Exception:  # noqa: BLE001
            ck = {}
        if not ck.get("holds"):
            log.info("neighbour %s -> %s (%s) refused on the second look", ja, w, kind)
            continue
        if (1 <= len(w) <= 8 and re.fullmatch(r"[\u3040-\u30ff\u3400-\u9fffー]+", w) and not (kanji & set(w))
                and ja not in w and w not in ja and not (rd and (rd in hira(w) or hira(w) in rd))):
            out = {"ja": w, "kind": kind, "en": str(j.get("en") or "")[:60], "by": MODEL, "checked": True}
            with lock:
                c2 = load_json(REVIEW_NEIGHBOURS, None) or {}
                c2[ja] = out
                save_json(REVIEW_NEIGHBOURS, c2)
            return out
    with lock:  # none that holds: kept too, so the review doesn't wait on the model for it again (delete the row to retry)
        c2 = load_json(REVIEW_NEIGHBOURS, None) or {}
        c2[ja] = {"none": True, "by": MODEL}
        save_json(REVIEW_NEIGHBOURS, c2)
    return {}


# ---- #172: "Talk it out" (to_build 19). He talks 30-120 s to one prompt: no partner, no score, several in a row. Each
# ramble is kept for the Tutor chat to read in batches: the audio, Whisper's own reading (no prompt, no earlier text,
# temperature 0: the un-primed pass), the reading with the pauses written in place, the #169 measures and the restarts.
RAMBLE_JSON = os.path.join(HERE, "content", "ja", "ramble.json")
RAMBLE_JA = re.compile("[\u3040-\u30ff\u3400-\u9fff]")
RAMBLE_GAP = 0.4  # s: a gap between written words this much louder than silence = sound Whisper did not write (えーと, a mumble)


def ramble_file(d: dict) -> str:
    return os.path.join(talk_dir(d), "ramble.jsonl")


def ramble_args(a) -> dict:
    """A plan step's ramble: prompts ([{ja, en}] or strings) or the default list, how many to keep, seconds each."""
    a = a if isinstance(a, dict) else {}
    ps = [p if isinstance(p, dict) else {"ja": str(p)} for p in (a.get("prompts") or [])]
    if not ps:
        ps = load_json(RAMBLE_JSON, {}).get("prompts") or []
    ps = [{"ja": str(p.get("ja") or "")[:200], "en": str(p.get("en") or "")[:200], "group": str(p.get("group") or "")[:60]}
          for p in ps if p.get("ja")]
    for p in ps:
        p["id"], p["ruby"] = hashlib.sha1(p["ja"].encode()).hexdigest()[:8], _ruby(p["ja"])
    n = a.get("n")
    return {"prompts": ps, "n": max(1, min(10, int(n))) if str(n or "").isdigit() else min(3, len(ps) or 3),
            "seconds": max(30, min(150, int(a.get("seconds") or 90))) if str(a.get("seconds") or 90).isdigit() else 90}


RAMBLE_MINE = "自分の · mine"


def ramble_mine_file(d: dict) -> str:
    return os.path.join(talk_dir(d), "ramble_prompts.json")


def ramble_browse(d: dict, mine: list = None) -> dict:
    """#176 (to_build 22): every prompt for free Talk it out, grouped (the shared list, then his own), with how many times
    each was talked about."""
    a = ramble_args({})
    if mine is None:
        mine = [x for x in load_json(ramble_mine_file(d), []) or [] if isinstance(x, dict) and x.get("ja")]
    for x in mine:
        a["prompts"].append({"ja": x["ja"][:200], "en": str(x.get("en") or "")[:200], "group": RAMBLE_MINE, "mine": True,
                             "id": hashlib.sha1(x["ja"].encode()).hexdigest()[:8], "ruby": _ruby(x["ja"][:200])})
    done = collections.Counter(str((r.get("prompt") or {}).get("id")) for r in _jsonl(ramble_file(d)) if r.get("spoke"))
    for x in a["prompts"]:
        x["done"] = done.get(x["id"], 0)
    return a


def ramble_mine_edit(d: dict) -> dict:
    """Add {ja, en} to his own prompts, or remove {remove: id}. His file, never the shared list."""
    fn = ramble_mine_file(d)
    mine = [x for x in load_json(fn, []) or [] if isinstance(x, dict) and x.get("ja")]
    if d.get("remove"):
        mine = [x for x in mine if hashlib.sha1(x["ja"].encode()).hexdigest()[:8] != str(d["remove"])]
    else:
        ja = re.sub(r"\s+", " ", str(d.get("ja") or "")).strip()[:200]
        if not ja:
            return {"error": "Type the prompt first."}
        if not any(x["ja"] == ja for x in mine):
            mine.append({"ja": ja, "en": str(d.get("en") or "").strip()[:200], "at": dt.datetime.now().isoformat(timespec="seconds")})
    if not (d.get("dry") or sim_run()):
        os.makedirs(talk_dir(d), exist_ok=True)
        with lock:
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(mine, f, ensure_ascii=False, indent=1)
    return {"ok": True, **ramble_browse(d, mine)}


# ---------------------------------------------------------------- clerk lines at full speed (#182, to_build 23.1)
# JOURNEY.md P1/P6: in Japan the clerk speaks at full speed, in keigo, once. A line plays at 1.0x (VOICEVOX, no text);
# he says (or types) what it meant; the local model scores it on the line's gist: caught / partly / missed. Missed or
# partly: one slower hearing, a second answer, then the text. Test items: the page never lists them, before or after.
SERVICE_JSON = os.path.join(HERE, "content", "ja", "service_lines.json")
CLERK_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["caught", "partly", "missed"]}, "why": S},
                "required": ["verdict", "why"]}


def clerk_file(d: dict) -> str:
    return os.path.join(LEARNERS, *learner(d), "clerk_lines.jsonl")


def clerk_args(a) -> dict:
    a = a if isinstance(a, dict) else {}
    n = a.get("n")
    sc = a.get("scenes") if isinstance(a.get("scenes"), list) else []
    return {"n": max(1, min(32, int(n))) if str(n or "").isdigit() else 8, "scenes": [str(x) for x in sc][:12],
            "slow": max(0.5, min(0.95, float(a.get("slow") or 0.7)))}


def clerk_done(d: dict, plan: str, step) -> int:
    return len({r.get("id") for r in _jsonl(clerk_file(d)) if r.get("plan") == plan and str(r.get("step")) == str(step)})


def clerk_items(d: dict, a: dict, plan: str = "", step=None, eased: bool = False) -> list:
    """n lines: never heard first, then the longest ago; none twice in a day; those this step already has come off."""
    L = [x for x in (load_json(SERVICE_JSON, {}) or {}).get("lines") or [] if x.get("id") and x.get("ja")]
    if a.get("scenes"):
        L = [x for x in L if x.get("scene") in a["scenes"]]
    rows = _jsonl(clerk_file(d))
    last = {}
    for r in rows:
        last[r.get("id")] = max(last.get(r.get("id"), ""), r.get("at", ""))
    have = {r.get("id") for r in rows if plan and r.get("plan") == plan and str(r.get("step")) == str(step)}
    today = day_of()
    if eased:  # #188: tired = lines he has caught at full speed (replays, high success); never-heard ones wait
        caught = {r.get("id") for r in rows if r.get("first") == "caught"}
        L = [x for x in L if x["id"] not in have and x["id"] in caught]
    else:
        L = [x for x in L if x["id"] not in have and not str(last.get(x["id"], "")).startswith(today)]
    L.sort(key=lambda x: (last.get(x["id"], ""), x["id"]))
    by = {}
    for x in L:  # #183: one from each scene in turn, never heard first within a scene, then the longest ago (12-17: 8 lines
        by.setdefault(x.get("scene"), []).append(x)  # from café + konbini + pay were all café + konbini, in id order)
    L = [q[k] for k in range(max(map(len, by.values()), default=0)) for q in by.values() if k < len(q)]
    want = max(0, a["n"] - len(have))
    return [{k: x.get(k) for k in ("id", "scene", "ja", "kana", "en", "gist", "keigo")} for x in L[:want]]


def clerk_wav(d: dict):
    """The line in VOICEVOX at a rate (1.0 = full speed), cached in data/tts. -> wav bytes or None."""
    text = str(d.get("text") or "").strip()[:120]
    rate = max(0.5, min(1.5, float(d.get("rate") or 1.0)))
    if not text or not vv_up():
        return None
    fn = os.path.join(HERE, "data", "tts", "clerk-" + hashlib.sha1(f"{text}|{rate}|{VV_SPEAKER}".encode()).hexdigest()[:16] + ".wav")
    if os.path.exists(fn):
        return open(fn, "rb").read()
    q = json.loads(_vv("/audio_query", {"text": text, "speaker": VV_SPEAKER}, {}))
    q.update({"speedScale": rate, "outputSamplingRate": 24000, "outputStereo": False})
    wav = _vv("/synthesis", {"speaker": VV_SPEAKER}, q, timeout=60)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, "wb") as f:
        f.write(wav)
    return wav


def clerk_judge(d: dict) -> dict:
    """His answer (wav: English or Japanese, or typed; idk = he said he didn't know) against the line's gist."""
    it = next((x for x in (load_json(SERVICE_JSON, {}) or {}).get("lines") or [] if x.get("id") == d.get("id")), None)
    if not it:
        return {"error": "no such line"}
    if d.get("idk"):
        return {"verdict": "missed", "said": "", "by": "idk"}
    said = str(d.get("typed") or "").strip()[:300]
    if not said and d.get("wav"):
        st = hear_state()
        if not st or not st.get("ready"):
            if not st:
                hear_start()
            return {"error": (st or {}).get("error") or "local listening is starting"}
        req = urllib.request.Request(HEAR + "/", json.dumps({"wav": d["wav"], "lang": "en", "both": True}).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=30).read())
        if r.get("error"):
            return {"error": r["error"]}
        en, ja = cleaned_reading((r.get("en") or {}).get("text", "")), cleaned_reading((r.get("ja") or {}).get("text", ""))
        said = en or ja
    if not said:
        return {"verdict": "missed", "said": "", "by": "silent"}
    q = (f"A clerk in Japan said: 「{it['ja']}」 ({it.get('en', '')}).\nWhat counts as understood (the gist): {it.get('gist', '')}\n"
         f"A beginner heard it once at full speed and said what it meant: '{said}' (speech recognition, may be rough; may be "
         "in Japanese).\nverdict: caught = he got the gist (wording doesn't matter; a short answer that carries it counts); "
         "partly = part of it (the topic but not what was asked or offered, or the wrong half); missed = not the gist, or a "
         "guess with nothing of it. why: one short English line.")
    try:
        j = llm("You score a listening answer by meaning only. Answer only with JSON.", q, CLERK_SCHEMA, temperature=0.1, tries=1)
        if j.get("verdict") in ("caught", "partly", "missed"):
            return {"verdict": j["verdict"], "said": said, "why": str(j.get("why") or "")[:200], "by": "model"}
    except Exception:  # noqa: BLE001
        log.warning("clerk: judge failed")
    v = meaning_judge(said, [it.get("gist", ""), it.get("en", "")])
    return {"verdict": "partly" if v == "match" else "missed", "said": said, "by": "words", "why": "the model was not there: shared words only"}


def clerk_save(d: dict) -> dict:
    it = next((x for x in (load_json(SERVICE_JSON, {}) or {}).get("lines") or [] if x.get("id") == d.get("id")), None)
    if not it:
        return {"error": "no such line"}
    tries = [{"speed": float(t.get("speed") or 1.0), "verdict": str(t.get("verdict") or "")[:10], "said": str(t.get("said") or "")[:300],
              "latency": t.get("latency"), "by": str(t.get("by") or "")[:10], "why": str(t.get("why") or "")[:200]}
             for t in (d.get("tries") or [])[:3] if isinstance(t, dict)]
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "plan": str(d.get("plan") or ""), "step": d.get("step"),
           "id": it["id"], "scene": it.get("scene"), "keigo": it.get("keigo"), "tries": tries,
           "first": tries[0]["verdict"] if tries else "", "final": tries[-1]["verdict"] if tries else ""}
    row.update(eased_tag(d))  # #188
    if d.get("dry") or sim_run():
        return {"ok": True, "dry": True, "row": row}
    with lock:
        with open(clerk_file(d), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True}


def clerk_lines(rows: list) -> list:
    """For the Tutor chat's read of the day: each line's tries, at which speed, how fast."""
    return [f"- clerk line {r.get('id')} ({r.get('scene')}{', keigo' if r.get('keigo') else ''}): "
            + " → ".join(f"{t.get('speed')}x {t.get('verdict')} ({t.get('latency')} s; said: {t.get('said')})" for t in r.get("tries") or [])
            for r in rows]


def scene_eased(d: dict, a: dict, sc: dict, seed: str) -> dict:
    """#188: the goals he has handled in this scene come first (the opening's goal stays first), two a run."""
    handled = {g.get("goal") for r in _jsonl(scene_file(d)) if r.get("scene") == sc.get("id")
               for g in r.get("goals") or [] if g.get("status") in ("handled", "after_askback")}
    gl = [x if isinstance(x, dict) else {"goal": x} for x in (a.get("goals") or [])]
    if len(gl) < 2:
        return sc
    gl = gl[:1] + sorted(gl[1:], key=lambda x: str(x.get("goal", "")).strip()[:100] not in handled)
    out = scene_args({**a, "goals": gl, "per_run": 2, "seed": seed})
    out["eased"], out["id"] = True, sc["id"]  # the same scene: its rows stay together
    return out


def ramble_eased(d: dict, ra: dict) -> dict:
    """#188: prompts he has already talked to, most recent first (a repeat, not a new one); none yet = as planned."""
    seen, done = set(), []
    for r in reversed(_jsonl(ramble_file(d))):
        pr = r.get("prompt") or {}
        if pr.get("ja") and pr["ja"] not in seen:
            seen.add(pr["ja"])
            done.append({"ja": pr["ja"], "en": pr.get("en", ""), "group": pr.get("group", ""),
                         "id": hashlib.sha1(pr["ja"].encode()).hexdigest()[:8], "ruby": _ruby(pr["ja"])})
    return {**ra, "prompts": done[:max(3, ra.get("n") or 1)], "eased": True} if done else ra


def ramble_done(d: dict, plan: str, step: int) -> int:
    return sum(1 for r in _jsonl(ramble_file(d)) if r.get("plan") == plan and r.get("step") == step and r.get("spoke"))


def ramble_clean(words: list) -> tuple:
    """#180: Whisper's inventions out of a ramble's words, in place: a loop (どいどいどい… 200 characters, 12-16) becomes one
    [loop どい×67] mark over its seconds, never his speech or ten "restarts"; a stock video line on silence (ご視聴ありがとう
    ございました) is dropped. -> (words, dropped)."""
    ws = [dict(w) for w in words if w.get("w")]
    flat, at = "", []
    for k, w in enumerate(ws):
        at += [k] * len(w["w"]); flat += w["w"]
    cut, dropped = set(), []
    for s in _STOCK:
        for m in re.finditer(re.escape(s), flat):
            ks = set(at[m.start():m.end()])
            cut |= ks
            dropped.append({"kind": "stock", "text": s, "at": ws[min(ks)]["s"]})
    loops = {}
    for rx in (_LOOP_CH, _LOOP_RUN):
        for m in rx.finditer(flat):
            ks = sorted(set(at[m.start():m.end()]) - cut)
            if not ks or any(k in loops or k in cut for k in ks):
                continue
            piece = m.group(1)
            n = (m.end() - m.start()) // max(1, len(piece))
            crumb = lambda k: 0 <= k < len(ws) and k not in cut and k not in loops and set(ws[k]["w"].strip()) <= set(piece)
            while crumb(ks[0] - 1):  # its crumbs beside it (ど, いどい) are the same invention
                ks.insert(0, ks[0] - 1); n += 1
            while crumb(ks[-1] + 1):
                ks.append(ks[-1] + 1); n += 1
            loops[ks[0]] = {"w": f"[loop {piece}×{n}]", "s": ws[ks[0]]["s"], "e": ws[ks[-1]]["e"], "loop": True}
            cut |= set(ks[1:]) | {ks[0]}
            dropped.append({"kind": "loop", "text": piece, "times": n, "at": ws[ks[0]]["s"], "e": ws[ks[-1]]["e"]})
    out = [loops[k] if k in loops else w for k, w in enumerate(ws) if k in loops or k not in cut]
    return out, dropped


def ramble_marked(words: list, pauses: list) -> tuple:
    """The reading with the pauses written in place: カエル (0.8) たちの. A loudness pause goes where its middle falls among
    the written words; a gap between words that held sound but no writing is [~0.9]. Then the restarts: a piece said
    again after a pause (カエ (0.6) カエル) or straight away (のの, はたけはたけ), at the place it happens."""
    ws = [w for w in words if w.get("w")]
    if not ws:
        return "", []
    mid = lambda x: (x["s"] + x["e"]) / 2
    marks = {}  # index of the word a mark goes before -> [text]
    for p in pauses:
        k = sum(1 for w in ws if mid(w) < mid(p))
        if 0 < k < len(ws):
            marks.setdefault(k, []).append(f"({p['e'] - p['s']:.1f})")
    for k in range(1, len(ws)):
        gap = ws[k]["s"] - ws[k - 1]["e"]
        quiet = sum(max(0.0, min(p["e"], ws[k]["s"]) - max(p["s"], ws[k - 1]["e"])) for p in pauses)
        if gap - quiet >= RAMBLE_GAP:
            marks.setdefault(k, []).append(f"[~{gap - quiet:.1f}]")
    out, flat = "", ""
    talk = lambda w: "" if w.get("loop") else w["w"]  # a [loop] mark is shown, never read as his words below
    for k, w in enumerate(ws):
        if k in marks:
            out += " " + " ".join(marks[k]) + " "
        out += w["w"]
    repairs = []
    for k in marks:  # said again after a stop: the last 1-4 characters before it start what comes after
        before = "".join(talk(w) for w in ws[:k])
        after = "".join(talk(w) for w in ws[k:])
        for n in (4, 3, 2, 1):
            if len(before) >= n and after.startswith(before[-n:]) and RAMBLE_JA.search(before[-n:]):
                repairs.append({"kind": "restart", "at": ws[k]["s"], "piece": before[-n:],
                                "where": before[-8:] + " " + " ".join(marks[k]) + " " + after[:8]})
                break
    flat = "".join(talk(w) for w in ws)
    for m in re.finditer(r"(.{2,6}?)\1", flat):  # straight away (some are real words: いろいろ, ちょっとちょっと; the reader decides)
        if RAMBLE_JA.search(m.group(1)) and not any(x["piece"] == m.group(1) for x in repairs):  # a restart already has it
            repairs.append({"kind": "repeat", "piece": m.group(1), "where": flat[max(0, m.start() - 6):m.end() + 6]})
    return re.sub(r"\s{2,}", " ", out).strip(), repairs


def ramble_save(d: dict) -> dict:
    """d: wav (base64 16 kHz), prompt {ja, en, id}, plan, step, dry. -> {kept, seconds} (a dry run also gets the row)."""
    st = hear_state()
    if not st or not st.get("ready"):
        if not st:
            hear_start()
        return {"error": (st or {}).get("error") or "local listening is starting"}
    raw = base64.b64decode(d["wav"])
    req = urllib.request.Request(HEAR + "/", json.dumps({"wav": d["wav"], "lang": "ja", "long": True, "only": "ja"}).encode(),
                                 {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=180).read())
    if r.get("error"):
        return r
    ja = r.get("ja") or {}
    text = ja.get("text", "")
    pz = _pauses(raw, FLUENCY_CUT)
    cw, dropped = ramble_clean(ja.get("words") or [])
    said = "".join(w["w"] for w in cw if not w.get("loop"))  # his words: no loop, no stock line
    jaonly = LATIN_RUN.sub("", said)
    m = speech_measures(raw, mora=len(say_kana(jaonly)) if jaonly.strip() else 0)
    marked, repairs = ramble_marked(cw, pz["pauses"])
    p = d.get("prompt") if isinstance(d.get("prompt"), dict) else {}
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "id": stamp, "plan": str(d.get("plan") or ""),
           "step": d.get("step"), "prompt": {k: str(p.get(k) or "")[:200] for k in ("id", "ja", "en", "group")},
           **({"continues": str(d["continues"])[:20]} if d.get("continues") else {}),  # #22: "Add more" to the same answer
           "seconds": r.get("seconds"), "spoke": bool(m.get("spoke")) and bool(said.strip()),
           "audio": f"talk/ramble/{stamp}.wav", "raw": text, "marked": marked, "repairs": repairs, "dropped": dropped, "measures": m,
           "words": ja.get("words") or [], "whisper": {k: ja.get(k) for k in ("logprob", "no_speech", "looped") if ja.get(k) is not None},
           "key": "marked: (0.8) = a silence of 0.8 s (>= 0.25 s, from the loudness); [~0.9] = 0.9 s of sound Whisper did not write "
                  "(a filler, a mumble); [loop どい×67] = Whisper repeating itself over those seconds, not his speech; raw = Whisper's own "
                  "reading, no prompt or earlier text, temperature 0 (loops and stock lines left in: see dropped)"}
    row.update(eased_tag(d))  # #188
    if d.get("dry") or sim_run():
        return {"kept": False, "dry": True, "seconds": r.get("seconds"), "row": row, "id": stamp}
    os.makedirs(os.path.join(talk_dir(d), "ramble"), exist_ok=True)
    with open(os.path.join(talk_dir(d), "ramble", stamp + ".wav"), "wb") as f:
        f.write(raw)
    with open(ramble_file(d), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("ramble kept %s: %.0f s, %d pauses, %d restarts", stamp, r.get("seconds") or 0, m.get("pauses", 0), len(repairs))
    return {"kept": True, "seconds": r.get("seconds"), "spoke": row["spoke"], "id": stamp}


# ---------------------------------------------------------------- field reports (#185, to_build 23.3, JOURNEY Stage B)
# After an encounter in Japan: what happened, what they said, what he didn't catch. Any language, any length, from the
# mic, a recording made elsewhere (the phone's own recorder, when the PC couldn't be reached), or typed. Read in both
# languages, kept whole for the Tutor chat (talk/field.jsonl, and in the session return after his notes). Nothing scored.
FIELD_PLACES = ["café", "restaurant", "konbini", "shop", "pay", "station", "hotel", "bar", "street", "other"]
FIELD_CHUNK = 140  # s a reading: the listener's long cap is 150


def field_file(d: dict) -> str:
    return os.path.join(talk_dir(d), "field.jsonl")


def field_hear(raw: bytes) -> dict:
    """The whole recording read in pieces of FIELD_CHUNK s, as English and as Japanese. -> {en, ja, seconds} or {error}."""
    import wave
    w = wave.open(io.BytesIO(raw))
    sr, frames = w.getframerate(), w.readframes(w.getnframes())
    step = FIELD_CHUNK * sr * 2
    cuts = list(range(0, len(frames), step))
    if len(cuts) > 1 and len(frames) - cuts[-1] < 5 * sr * 2:  # a last scrap under 5 s goes with the piece before
        cuts.pop()
    out = {"en": [], "ja": [], "seconds": round(len(frames) / 2 / sr, 1)}
    for k, c in enumerate(cuts):
        piece = frames[c:cuts[k + 1] if k + 1 < len(cuts) else len(frames)]
        bio = io.BytesIO()
        with wave.open(bio, "wb") as o:
            o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr); o.writeframes(piece)
        body = {"wav": base64.b64encode(bio.getvalue()).decode(), "lang": "en", "both": True, "long": True}
        req = urllib.request.Request(HEAR + "/", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=240).read())
        if r.get("error"):
            if r["error"] == "too short":
                continue
            return {"error": r["error"]}
        for lang in ("en", "ja"):
            out[lang].append(cleaned_reading((r.get(lang) or {}).get("text", "")))
    return {"en": " ".join(x for x in out["en"] if x), "ja": "".join(out["ja"]), "seconds": out["seconds"]}


def field_save(d: dict) -> dict:
    """d: wav (base64 16 kHz) and/or typed; where (a place or ""), source (mic / file / typed), file (its name),
    recorded (when the recording was made, for a file), continues (the report this adds to), dry."""
    typed = str(d.get("typed") or "").strip()[:4000]
    if not d.get("wav") and not typed:
        return {"error": "nothing to keep"}
    heard, raw = {}, None
    if d.get("wav"):
        st = hear_state()
        if not st or not st.get("ready"):
            if not st:
                hear_start()
            return {"error": (st or {}).get("error") or "local listening is starting"}
        raw = base64.b64decode(d["wav"])
        heard = field_hear(raw)
        if heard.get("error"):
            return heard
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "id": stamp,
           "recorded": str(d.get("recorded") or "")[:25] or None, "where": str(d.get("where") or "")[:30],
           "source": str(d.get("source") or ("typed" if not raw else "mic"))[:10], "file": str(d.get("file") or "")[:120] or None,
           **({"continues": str(d["continues"])[:20]} if d.get("continues") else {}),
           "seconds": heard.get("seconds"), "en": heard.get("en", ""), "ja": heard.get("ja", ""), "typed": typed,
           **({"audio": f"talk/field/{stamp}.wav"} if raw else {}),
           "key": "en / ja = the listener's reading of the whole recording as English and as Japanese (pieces of 140 s). In a "
                  "mixed report the ja reading keeps the Japanese he quotes (in katakana or kanji) inside his English; the en "
                  "reading drops or translates it; "
                  "typed = his own words; recorded = when a recording brought in from elsewhere was made"}
    if d.get("dry") or sim_run():
        return {"kept": False, "dry": True, "row": row, "id": stamp}
    os.makedirs(os.path.join(talk_dir(d), "field"), exist_ok=True)
    if raw:
        with open(os.path.join(talk_dir(d), "field", stamp + ".wav"), "wb") as f:
            f.write(raw)
    with lock:
        with open(field_file(d), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("field report kept %s: %s s, %s", stamp, row["seconds"], row["source"])
    pl, _, _ = plan_active(d, False)
    if pl:
        plan_write_return(d, pl, False)
    return {"kept": True, "id": stamp, "row": row}


# ---------------------------------------------------------------- one-tap feedback on a step (#186, to_build 25 B)
# His words 12-16: "…". Every done screen asks
# "How was that?": good / too easy / too hard / boring, one tap, nothing required, plus an optional voice note. Rows sit
# beside the step in the session return. Separate from ✎ Note (anything, anywhere).
FEEDBACK_CHOICES = ("good", "too easy", "too hard", "boring")


def feedback_file(d: dict) -> str:
    return os.path.join(LEARNERS, *learner(d), "feedback.jsonl")


def feedback_save(d: dict) -> dict:
    choice = str(d.get("choice") or "")
    if choice and choice not in FEEDBACK_CHOICES:
        return {"error": "unknown choice"}
    if not choice and not d.get("wav"):
        return {"error": "nothing to keep"}
    heard, raw = {}, None
    if d.get("wav"):
        st = hear_state()
        if not st or not st.get("ready"):
            if not st:
                hear_start()
            return {"error": (st or {}).get("error") or "local listening is starting"}
        raw = base64.b64decode(d["wav"])
        heard = field_hear(raw)
        if heard.get("error"):
            return heard
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "id": stamp, "plan": str(d.get("plan") or ""),
           "step": int(d["step"]) if str(d.get("step", "")).isdigit() else None, "block": str(d.get("block") or "")[:20],
           "title": str(d.get("title") or "")[:100], "choice": choice,
           **({"said_en": heard.get("en", ""), "said_ja": heard.get("ja", ""), "seconds": heard.get("seconds"),
               "audio": f"talk/feedback/{stamp}.wav"} if raw else {})}
    if d.get("dry") or sim_run():
        return {"ok": True, "dry": True, "row": row}
    if raw:
        os.makedirs(os.path.join(talk_dir(d), "feedback"), exist_ok=True)
        with open(os.path.join(talk_dir(d), "feedback", stamp + ".wav"), "wb") as f:
            f.write(raw)
    with lock:
        with open(feedback_file(d), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pl, _, _ = plan_active(d, False)
    if pl:
        plan_write_return(d, pl, False)
    return {"ok": True, "row": row}


def feedback_lines(rows: list, named: bool = False) -> list:
    out = []
    for r in rows:
        said = r.get("said_en") or r.get("said_ja") or ""
        out.append(f"- his feedback ({r['at'][11:16]}{', ' + (r.get('title') or r.get('block')) if named else ''}): "
                   f"{r.get('choice') or 'no tap'}" + (f" · said: {said}" + (f" / as Japanese: {r['said_ja']}" if r.get('said_ja') and r.get('said_en') else "") if said else ""))
    return out


def field_lines(rows: list) -> list:
    return [f"- field report {r['id']}{' (adds to ' + r['continues'] + ')' if r.get('continues') else ''}"
            f" · {r.get('where') or 'no place'} · {r.get('source')}{', recorded ' + r['recorded'] if r.get('recorded') else ''}"
            f"{', %.0f s' % r['seconds'] if r.get('seconds') else ''}"
            + (f"\n  typed: {r['typed']}" if r.get("typed") else "") + (f"\n  heard as English: {r['en']}" if r.get("en") else "")
            + (f"\n  heard as Japanese: {r['ja']}" if r.get("ja") else "") for r in rows]


def ramble_lines(rows: list) -> list:
    return [f"- ramble {r['id']} ({r.get('seconds', 0):.0f} s) to 「{r['prompt'].get('ja', '')}」: {r.get('marked', '')[:300]}"
            + (f" · {len(r['repairs'])} restarts/repeats" if r.get("repairs") else "") for r in rows] + (
        [f"- (rows with audio, raw reading, words and measures: {os.path.join('talk', 'ramble.jsonl')} in the learner's folder)"] if rows else [])


def scene_file(d: dict) -> str:
    return os.path.join(talk_dir(d), "scene.jsonl")


def scene_runs_done(d: dict, plan: str, step: int) -> int:
    """Runs kept for a plan's scene step. A run cut short by the model or the mic is kept as data but not counted."""
    return len({r.get("run") for r in _jsonl(scene_file(d)) if r.get("plan") == plan and r.get("step") == step
                and r.get("ended") not in ("partner", "mic")})


def scene_save(d: dict) -> dict:
    """One run of a scene: every turn (his line with its measures, the partner's line and its kind) and the run's sums."""
    if d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    turns = (d.get("turns") or [])[:20]
    fl = [((t.get("him") or {}).get("fluency") or {}) for t in turns]
    on = [f["onset"] for f in fl if f.get("onset") is not None]
    kinds = collections.Counter(str((t.get("partner") or {}).get("kind", "")) for t in turns[1:])
    kinds.update([str((d.get("last") or {}).get("kind", ""))])
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "plan": str(d.get("plan") or "")[:40], "step": d.get("step"),
           "scene": str(d.get("scene_id") or "")[:12], "situation": str(d.get("situation") or "")[:200], "run": int(d.get("run") or 0),
           "board": str(d.get("board") or "")[:20],  # #189
           "kind": "varied" if d.get("varied") else "repeat", "budget": d.get("budget"), "seconds": round(float(d.get("seconds") or 0), 1),
           "reached": bool(d.get("reached")), "ended": str(d.get("ended") or "")[:12], "turns": turns, "last": d.get("last") or {},
           "goals": [{"goal": str(g.get("goal", ""))[:100], "status": str(g.get("status", ""))[:16]} for g in (d.get("goals") or [])[:8] if isinstance(g, dict)],
           **eased_tag(d),  # #188
           "sum": {"his_turns": len(turns), "askbacks": kinds["askback"], "prompts": kinds["prompt"],
                   "onset_mean": round(sum(on) / len(on), 2) if on else None, "freezes": sum(f.get("freezes", 0) + (1 if f.get("freeze_at_start") else 0) for f in fl),
                   "pauses": sum(f.get("pauses", 0) for f in fl), "speech_rate": round(sum(f.get("mora", 0) for f in fl) / max(0.1, sum(f.get("span", 0) for f in fl)) * 60) if fl else None},
           "model": MODEL}
    os.makedirs(talk_dir(d), exist_ok=True)
    with lock:
        with open(scene_file(d), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False)[:200000] + chr(10))
    log.info("scene saved %s run %s, reached %s", row["scene"], row["run"], row["reached"])
    return {"ok": True, "saved": True}


# ---------------------------------------------------------------- the scene board (#189, to_build 23.5)
# Gate 1 (notes/JOURNEY.md): the varied run of ~10 trip scenes passes when most goals are handled, at most one after an
# ask-back, and he never switches to English. One screen: each scene's latest varied run. Drilled runs are listed as
# practice only (rehearsed is not able, DOCTRINE §5b); runs made while "easier" was on (#188) are left out.
SCENE_BOARD = os.path.join(HERE, "content", "ja", "scene_board.json")
LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z']*(?:[\s,]+[A-Za-z][A-Za-z']*)+")  # two or more English words in a row


def scene_board_key(r: dict, scenes: list) -> str:
    if r.get("board"):
        return r["board"]
    s = str(r.get("situation") or "")
    return next((x["key"] for x in scenes if any(m in s for m in x.get("match") or [])), "")


def scene_english(r: dict) -> int:
    """His turns whose Japanese reading holds an English run (two or more English words): a guess at a switch."""
    return sum(1 for t in r.get("turns") or []
               if any(sum(c.isalpha() for c in m) >= 5 for m in LATIN_RUN.findall(str((t.get("him") or {}).get("ja") or ""))))


def scene_board(d: dict = None) -> dict:
    cfg = load_json(SCENE_BOARD, {}) or {}
    scenes, P = cfg.get("scenes") or [], cfg.get("pass") or {}
    share, max_ab = float(P.get("handled_share", 0.8)), int(P.get("max_after_askback", 1))
    rows = [r for r in _jsonl(scene_file(d)) if not r.get("eased")]
    by = collections.defaultdict(list)
    for r in rows:
        by[scene_board_key(r, scenes)].append(r)
    out = []
    for x in scenes:
        rs = sorted(by.get(x["key"], []), key=lambda r: r.get("at", ""))
        varied = [r for r in rs if r.get("kind") == "varied" and r.get("goals")]
        v = varied[-1] if varied else None
        res = None
        if v:
            gs = v["goals"]
            handled = sum(g["status"] in ("handled", "after_askback") for g in gs)
            ab = sum(g["status"] == "after_askback" for g in gs)
            en = scene_english(v)
            res = {"at": v["at"], "goals": [{"goal": g["goal"], "status": g["status"]} for g in gs], "handled": handled, "of": len(gs),
                   "after_askback": ab, "english": en,
                   "passed": bool(gs) and handled >= share * len(gs) - 1e-9 and ab <= max_ab and (en == 0 or P.get("english_ok"))}
        out.append({"key": x["key"], "name": x.get("name", x["key"]), "name_ja": x.get("name_ja", ""), "latest": res,
                    "varied_runs": len(varied), "passes": sum(1 for r in varied if r is v and res["passed"]),
                    "drilled_runs": sum(1 for r in rs if r.get("kind") != "varied"), "first": rs[0]["at"][:10] if rs else "",
                    "last": rs[-1]["at"][:10] if rs else ""})
    other = sorted({r.get("situation", "")[:60] for r in by.get("", [])})
    return {"scenes": out, "passed": sum(1 for s in out if s["latest"] and s["latest"]["passed"]), "of": len(out),
            "trip_ready": int(cfg.get("trip_ready", 8)), "rule": {"handled_share": share, "max_after_askback": max_ab},
            "unmatched": other, "eased_left_out": sum(1 for r in _jsonl(scene_file(d)) if r.get("eased"))}


def scene_lines(rows: list) -> list:
    out = []
    for r in rows:
        m = r.get("sum") or {}
        out.append(f"- scene {r.get('scene')} run {r.get('run')} ({r.get('kind')}, {r.get('budget')} s budget): "
                   f"{'goal reached' if r.get('reached') else 'not reached (' + (r.get('ended') or '?') + ')'} in {r.get('seconds')} s, "
                   f"{m.get('his_turns')} turns of his · ask-backs {m.get('askbacks')} · prompts {m.get('prompts')} · onset mean "
                   f"{m.get('onset_mean')} s · pauses ≥{FLUENCY_CUT} s {m.get('pauses')} · freezes {m.get('freezes')} · {m.get('speech_rate')} mora/min"
                   + (" · goals: " + "; ".join(f"{g.get('goal')} = {g.get('status')}" for g in r["goals"]) if r.get("goals") else ""))
        for t in r.get("turns") or []:
            pt, hm = t.get("partner") or {}, t.get("him") or {}
            out.append(f"  - them ({pt.get('kind')}): {pt.get('ja', '')} · him: {hm.get('ja', '')} (onset {(hm.get('fluency') or {}).get('onset')})")
    return out


def talk_avoided(d: dict = None) -> dict:
    """How many earlier answers were aimed at a word and did not use it."""
    out = collections.Counter()
    fn = os.path.join(talk_dir(d), "talk.jsonl")
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            for rd in r.get("rounds", []):
                for a in rd.get("aimed", []):
                    if not a.get("used"):
                        out[a.get("ja", "")] += 1
    return out


def talk_prompt_log(d: dict, p: dict) -> dict:
    """#129: every question the partner makes (aim, follow-up) goes to talk/prompts.jsonl when it is made, so a
    return can show what was asked next to the answer. Before this only the id was kept."""
    if not (d or {}).get("dry") and not sim_run() and p.get("id"):
        row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "id": p["id"], "ja": p.get("ja", ""), "en": p.get("en", ""),
               "made_by": p.get("made_by", ""), "mode": p.get("mode", ""), "about": p.get("about", ""),
               "after": str((d or {}).get("q_ja", ""))[:120], "targets": [t.get("ja", "") for t in p.get("targets") or []]}
        os.makedirs(talk_dir(d), exist_ok=True)
        with lock:
            with open(os.path.join(talk_dir(d), "prompts.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + chr(10))
    return p


def talk_asked(d: dict, pid: str, at: str = "") -> dict:
    """The question a talk row answered: the last one made under that id up to `at`, else the prompt bank's."""
    hit = None
    for r in _jsonl(os.path.join(talk_dir(d), "prompts.jsonl")):
        if r.get("id") == pid and (not at or r.get("at", "") <= at):
            hit = r
    if not hit:
        hit = next((x for x in (talk_bank().get("prompts") or []) if x.get("id") == pid), None)
    return {k: hit.get(k, "") for k in ("ja", "en", "made_by", "after")} if hit else {}


def talk_save(d: dict) -> dict:
    """One pass of the loop, as he left it: both answers, the gaps with the fills he kept, the drill tries."""
    if d.get("dry") or sim_run():
        return {"ok": True, "saved": False}
    row = {"at": dt.datetime.now().isoformat(timespec="seconds"), "prompt": str(d.get("prompt", ""))[:40],
           "pass": str(d.get("pass", ""))[:30], "phase": str(d.get("phase", ""))[:20],
           "rounds": d.get("rounds") or [], "gaps": d.get("gaps") or [], "drill": d.get("drill") or [], "model": MODEL}
    row.update(eased_tag(d))  # #188
    if row["phase"] in ("first", "again"):  # #129: the partner's line, next to his answer
        asked = {"ja": str(d.get("prompt_ja", ""))[:120], "en": str(d.get("prompt_en", ""))[:200], "made_by": str(d.get("made_by", ""))[:20]}
        row["asked"] = asked if asked["ja"] else talk_asked(d, row["prompt"], row["at"])
    os.makedirs(talk_dir(d), exist_ok=True)
    with lock:
        with open(os.path.join(talk_dir(d), "talk.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False)[:200000] + chr(10))
    log.info("talk saved %s, %s rounds, %s gaps", row["prompt"], len(row["rounds"]), len(row["gaps"]))
    return {"ok": True, "saved": True}


def talk_plan(d: dict) -> dict:
    """The prompts, with how often and when he last talked on each, and his open gaps (filled, not yet said freely)."""
    rows = []
    fn = os.path.join(talk_dir(d), "talk.jsonl")
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    last = {}
    for r in rows:
        last.setdefault(r["prompt"], []).append(r["at"])
    gaps = {}
    for r in rows:
        said = " ".join(x.get("ja", "") for x in r.get("rounds", []))
        for g in r.get("gaps", []):
            if g.get("fill"):
                gaps[g["fill"]] = {**g, "at": r["at"], "prompt": r["prompt"]}
        for k in list(gaps):
            if k in said and gaps[k]["at"] < r["at"]:
                gaps.pop(k)  # came out on its own in a later talk: closed
    ps = [{**p, "times": len(last.get(p["id"], [])), "last": (last.get(p["id"]) or [""])[-1]} for p in talk_bank().get("prompts", [])]
    return {"prompts": ps, "open_gaps": list(gaps.values())[-30:], "talks": len(rows)}


def td_dir(d: dict = None) -> str:
    user, lang = learner(d)
    return os.path.join(LEARNERS, user, lang, "textdrills")


def _td_grades() -> dict:
    if "g" not in _td_corpus:
        db = _kanji_db()
        _td_corpus["g"] = {ch: (json.loads(info).get("grade") or 9) for ch, info in db.execute("SELECT ch, info FROM kanji")} if db else {}
    return _td_corpus["g"]


def _td_ease(ja: str, skip: str = "") -> tuple:
    """How plain a corpus sentence looks: kanji past school grade 4 (the word asked about aside), then its length."""
    g = _td_grades()
    return (sum(1 for c in ja if KANJI.search(c) and c not in skip and g.get(c, 9) > 4), len(ja))


def _td_short() -> list:
    if "s" not in _td_corpus:
        db = _kanji_db()
        _td_corpus["s"] = db.execute("SELECT ja, en FROM sent WHERE n BETWEEN 7 AND 20").fetchall() if db else []
    return _td_corpus["s"]


def _td_word_sentence(word: str, rnd) -> tuple:
    """A short everyday sentence that has this word, under any spelling JMdict gives it (云う is 言う there)."""
    db, jm = _kanji_db(), _dict()
    forms = [word]
    if jm:
        for kj, kn in jm.execute("SELECT e.kanji, e.kana FROM form f JOIN entry e ON e.id=f.id WHERE f.form=? LIMIT 3", (word,)):
            forms += [f for f in json.loads(kj) if f not in forms][:4]
    for f in forms:
        rows = db.execute("SELECT s.ja, s.en FROM sw JOIN sent s ON s.id=sw.id WHERE sw.word=? AND sw.n BETWEEN 6 AND 20 ORDER BY sw.n LIMIT 150", (f,)).fetchall() if db else []
        if rows:
            rows.sort(key=lambda r: _td_ease(r[0], f))
            return rnd.choice(rows[:5])
    return None


def _td_pieces(s: dict) -> list:
    """A sentence cut at its commas; each piece with the meanings of its content words: the text's own word list
    first, JMdict's first gloss otherwise. (The text's word-by-word line was tried: its layout differs per sentence.)"""
    own = {}
    for w in s.get("words", []):
        if w.get("en"):
            own[w["ja"]] = w["en"]
    jm = _dict()
    skip = {"する", "いる", "ある", "なる", "こと", "もの", "の", "居る", "為る", "有る", "成る"}
    out = []
    cut = []
    for p in [p for p in re.split(r"(?<=、)", s["ja"]) if p.strip("、 ")]:
        if cut and len(cut[-1]) < 6:  # そら、 does not stand alone: it goes with what follows
            cut[-1] += p
        else:
            cut.append(p)
    for piece in cut:
        gl = []
        for t in tokens(piece):
            lem = (t.get("lemma") or t["s"]).split("-")[0]
            if t.get("pos") not in ("名詞", "動詞", "形容詞", "副詞", "形状詞", "連体詞", "代名詞") or lem in skip:
                continue
            en = own.get(lem) or own.get(t["s"])
            if not en and jm:
                kana = "" if KANJI.search(t["s"]) else " AND f.kind='kana'"  # また is 又 "again", not 股
                r = jm.execute("SELECT e.senses FROM form f JOIN entry e ON e.id=f.id WHERE f.form IN (?,?)" + kana + " ORDER BY (e.kanji LIKE ?) DESC, e.common DESC LIMIT 1", (lem, t["s"], f'%"{lem}"%')).fetchone()  # the entry UniDic means
                if r:
                    g = (json.loads(r[0]) or [{}])[0].get("gloss", [])
                    en = re.sub(r"\s*\([^)]*\)", "", g[0]).strip() if g else ""
            if en and en not in gl:
                gl.append(en)
        out.append({"ja": piece, "gloss": gl})
    return out


def _td_points(en: str) -> list:
    """The points of one of the text's own sentences: its English cut at commas and 'and', so a long sentence can be
    partly right. (Word glosses were tried first: 'to see' was not found in "I had a dream like this".)"""
    parts = []
    for p in re.split(r",\s+|;\s+|\s+and\s+(?=[a-z])", en):
        p = p.strip(' ."')
        if parts and len(parts[-1].split()) < 4:   # too short to stand alone: it goes with what follows
            parts[-1] += ", " + p
        elif p:
            parts.append(p)
    if len(parts) > 1 and len(parts[-1].split()) < 4:
        # (was parts[-2] += ", " + parts.pop(): the index is taken before the pop, so two parts crashed; #100)
        last = parts.pop()
        parts[-1] += ", " + last
    return parts[:4] if len(parts) >= 2 else [en]


def text_drills_make(d: dict) -> dict:
    tid = re.sub(r"[^\w-]", "", str(d.get("text_id", "")))
    doc = load_json(text_path(tid), None)
    if not doc:
        return {"error": "no such text"}
    sents = doc["sentences"]
    a = max(0, int(d.get("start") or 0)); b = min(len(sents), int(d.get("end") or len(sents)))
    rng = [(i, s) for i, s in enumerate(sents[a:b], a) if s.get("en")]
    if not rng:
        return {"error": "That stretch has not been prepared yet (no English for its sentences). Open it in a lesson first."}
    sid = f"{tid}_{a}-{b}"
    rnd = random.Random(f"{sid}:{dt.datetime.now().isoformat()}")
    drills, n = [], 0

    def drill(kind, title, tell, cards, model, items):
        nonlocal n
        n += 1
        did = f"x_{tid}_{a}_{b}_{n}"
        drills.append({"id": did, "kind": kind, "title": title, "tell": tell,
                       "cards": [dict(ja=c[0], en=c[1], **({"say": c[2]} if len(c) > 2 and c[2] else {})) for c in cards],
                       "model": {"ja": model[0], "en": model[1]},
                       "items": [{"id": f"{did}_{k + 1}", "ja": it[0], "en": it[1], "points": [{"en": p} for p in it[2]], **({"from": it[3]} if len(it) > 3 else {})}
                                 for k, it in enumerate(items)]})

    def wcards(ws):  # a word's card; a single kanji is said by its reading, so the voice does not pick another
        return [(w["ja"], w.get("en", ""), w.get("reading", "") if len(w["ja"]) <= 2 else "") for w in ws]

    # --- itself: the text's own sentences, four at a time
    for g in range(0, len(rng), 4):
        grp = rng[g:g + 4]
        ws, seen = [], set()
        for _, s in grp:
            for w in s.get("words", []):
                if w["ja"] not in seen and w.get("en"):
                    seen.add(w["ja"]); ws.append(w)
        drill("itself", f"Sentences {grp[0][0] + 1} to {grp[-1][0] + 1}", "The text's own sentences. First their words.", wcards(ws[:10]),
              (grp[0][1]["ja"], grp[0][1]["en"]),
              [(s["ja"], s["en"], _td_points(s["en"]), "the text") for _, s in grp])
    # --- build: the three longest sentences, piece by piece, then whole
    for i, s in sorted(rng, key=lambda x: -len(x[1]["ja"]))[:3]:
        ps = _td_pieces(s)
        if len(ps) < 2:
            continue
        items = [(p["ja"], ", ".join(p["gloss"]), p["gloss"][:4], "a piece of the text") for p in ps if p["gloss"]]
        items.append((s["ja"], s["en"], _td_points(s["en"]), "the text"))
        drill("build", f"Sentence {i + 1}, built up", "One long sentence of the text. Piece by piece, then whole. First its words.",
              wcards([w for w in s.get("words", []) if w.get("en")]), (s["ja"], s["en"]), items)
    # --- words: each word of the stretch in an everyday sentence, six words to a drill
    ws, seen = [], set()
    for _, s in rng:
        for w in s.get("words", []):
            if w["ja"] not in seen and w.get("en"):
                seen.add(w["ja"]); ws.append(w)
    for g in range(0, len(ws), 6):
        grp, items = ws[g:g + 6], []
        for w in grp:
            hit = _td_word_sentence(w["ja"], rnd)
            if hit:
                items.append((hit[0], hit[1], [w["en"] + " (the word from the text)", hit[1]], "everyday"))
        if len(items) >= 3:
            drill("words", "Words: " + "、".join(w["ja"] for w in grp[:3]) + " …", "Words from the text, each in a sentence from somewhere else.", wcards(grp),
                  (items[0][0], items[0][1]), items)
    # --- grammar: each form the stretch has, in everyday sentences, ending on the text's own
    for fid, pat, title, tell, cards in TD_FORMS:
        own = next(((i, s) for i, s in rng if re.search(pat, s["ja"])), None)
        if not own:
            continue
        pool = [r for r in _td_short() if re.search(pat, r[0])]
        pool.sort(key=lambda r: _td_ease(r[0]))
        pick = rnd.sample(pool[:40], min(5, len(pool[:40])))
        if len(pick) < 3:
            continue
        s = own[1]
        items = [(ja, en, [en], "everyday") for ja, en in pick]
        items.append((s["ja"], s["en"], _td_points(s["en"]), "the text"))
        drill("grammar", title, tell, cards, (pick[0][0], pick[0][1]), items)
    out = {"id": sid, "text_id": tid, "title": doc.get("title", ""), "start": a, "end": b, "made": dt.datetime.now().isoformat(timespec="seconds"),
           "about": "Made by the tutor from this text, with no model: the text's own preparation, JMdict, and the Tanaka corpus. "
                    "Yours to edit or delete; it is remade only when you press Make again.", "drills": drills}
    if d.get("dry") or sim_run():
        return {"ok": True, "saved": False, "set": out}
    os.makedirs(td_dir(d), exist_ok=True)
    with lock:
        with open(os.path.join(td_dir(d), sid + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    log.info("text drills made %s: %s drills", sid, len(drills))
    return {"ok": True, "saved": True, "id": sid, "drills": len(drills)}


def text_drill_set(sid: str, d: dict = None) -> dict:
    sid = re.sub(r"[^\w-]", "", sid)
    return load_json(os.path.join(td_dir(d), sid + ".json"), None) if sid else None


def text_drill_sets(d: dict = None) -> dict:
    """The texts drills can be made from, and the sets already made."""
    sets = []
    try:
        for fn in sorted(os.listdir(td_dir(d))):
            if fn.endswith(".json"):
                s = load_json(os.path.join(td_dir(d), fn), None)
                if s:
                    sets.append({"id": s["id"], "title": s.get("title", ""), "start": s["start"], "end": s["end"], "made": s.get("made", ""),
                                 "drills": len(s.get("drills", []))})
    except OSError:
        pass
    texts = []
    for fn in sorted(os.listdir(os.path.dirname(text_path("x")))):
        if fn.endswith(".json"):
            t = load_json(os.path.join(os.path.dirname(text_path("x")), fn), None)
            if t and t.get("sentences"):
                prep = [i for i, s in enumerate(t["sentences"]) if s.get("en")]
                if prep:
                    texts.append({"id": t["id"], "title": t.get("title", ""), "sentences": len(t["sentences"]), "prepared": len(prep)})
    return {"sets": sets, "texts": texts, "kinds": [{"id": k, "title": t, "about": ab} for k, t, ab in TD_KINDS]}


def text_drill_delete(d: dict) -> dict:
    sid = re.sub(r"[^\w-]", "", str(d.get("id", "")))
    fn = os.path.join(td_dir(d), sid + ".json")
    if sid and os.path.isfile(fn) and not d.get("dry"):
        os.makedirs(os.path.join(DATA, "backup"), exist_ok=True)
        os.replace(fn, os.path.join(DATA, "backup", f"textdrills.{sid}.{dt.datetime.now():%Y%m%d-%H%M%S}.json"))  # kept, not destroyed
        return {"ok": True}
    return {"ok": False}


# ---------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        log.info("%s %s", self.address_string(), fmt % a)

    def _send(self, code, obj=None, raw=None, ctype="application/json; charset=utf-8"):
        body = raw if raw is not None else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        m = re.search(r"[?&]sim=([\w-]+)", self.path) if path.startswith("/api/") else None
        _ctx.sim = m.group(1)[:40] if m else ""
        if path in ("/", "/index.html", "/follow", "/sim", "/probe"):
            page = {"/follow": "follow.html", "/sim": "sim.html", "/probe": "probe.html"}.get(path, "index.html")
            with open(os.path.join(STATIC, page), "rb") as f:
                return self._send(200, raw=f.read(), ctype="text/html; charset=utf-8")
        if path == "/api/health":
            # build: changes when a page file changes, so open pages can offer a reload
            build = int(max(os.path.getmtime(os.path.join(STATIC, f)) for f in ("index.html", "follow.html")))
            return self._send(200, {"ok": True, "ollama": ollama_up(), "model": MODEL, "furigana": bool(TAGGER), "build": build,
                                    "hear": hear_health(), "voicevox": vv_up(wait=0),
                                    "listener_check": {k: _selfcheck.get(k) for k in ("state", "at", "right_ja", "n_ja", "right_en", "n_en", "missed", "why") if k in _selfcheck},
                                    "backup": {k: _backup.get(k) for k in ("state", "at", "ok", "problems", "recordings", "free_gb") if k in _backup}})
        if path == "/api/selfcheck":  # the listener's known-answer check, every detail of the latest run and the last ten
            return self._send(200, selfcheck_view())
        if path == "/api/state":
            return self._send(200, state())
        if path == "/api/baseline":  # the "Where am I" sittings, with their sentences
            return self._send(200, base_view())
        if path == "/api/words":  # his history with each word, to look through (Home, "Your words")
            return self._send(200, words_view())
        if path.startswith("/audio/"):  # a book's own recording (data/audio), played per sentence
            name = os.path.basename(path)
            full = os.path.join(DATA, "audio", name)
            if not re.fullmatch(r"[\w.-]+\.(ogg|mp3|m4a|wav|flac)", name) or not os.path.isfile(full):
                return self._send(404, {"error": "no such audio"})
            with open(full, "rb") as f:
                return self._send(200, raw=f.read(), ctype={"ogg": "audio/ogg", "mp3": "audio/mpeg", "m4a": "audio/mp4",
                                                            "wav": "audio/wav", "flac": "audio/flac"}[name.rsplit(".", 1)[1]])
        if path.startswith("/api/book/"):  # a picture book's pages (#164)
            b = book_view(path.rsplit("/", 1)[1])
            return self._send(200 if b else 404, b or {"error": "no such book"})
        if path.startswith("/book/"):  # a page image: /book/<text id>/<NNN>.png
            m = re.fullmatch(r"/book/([\w-]+)/(\d{3})\.png", path)
            full = m and os.path.join(BOOKS, m.group(1), "pages", m.group(2) + ".png")
            if not full or not os.path.isfile(full):
                return self._send(404, {"error": "no such page"})
            with open(full, "rb") as f:
                return self._send(200, raw=f.read(), ctype="image/png")
        if path.startswith("/api/text/"):
            tid = path.rsplit("/", 1)[1]
            doc = load_json(text_path(tid), None)
            if doc:
                doc["resume"] = int(progress()["texts"].get(tid, {}).get("done_upto", 0))  # first sentence not yet taught
            return self._send(200 if doc else 404, doc or {"error": "no such text"})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        _ctx.sim = ""
        try:
            n = int(self.headers.get("Content-Length", 0))
            d = json.loads(self.rfile.read(n) or b"{}")
            _ctx.sim = re.sub(r"[^\w-]", "", str(d.get("sim") or ""))[:40] if isinstance(d, dict) else ""
            if path.startswith("/api/probe/"):  # the probe runner (probe.py, CORE.md): the core's own tool
                if HERE not in sys.path:  # run with -I, the server's own folder isn't on the path
                    sys.path.insert(0, HERE)
                import probe as P
                if path == "/api/probe/say":
                    return self._send(200, probe_say(d))
                if path == "/api/probe/selfcheck":  # run the listener's known-answer check again (background)
                    threading.Thread(target=listener_selfcheck, daemon=True).start()
                    return self._send(200, {"ok": True, "state": "started"})
                if path == "/api/probe/audio":
                    wav = probe_wav(d.get("text", ""), d.get("rate", 1.0))
                    return self._send(200, raw=wav, ctype="audio/wav") if wav else self._send(503, {"error": "no voice"})
                fn = {"/api/probe/briefs": P.briefs, "/api/probe/next": P.next_item, "/api/probe/answer": P.answer,
                      "/api/probe/end": P.end}.get(path)
                if not fn:
                    return self._send(404, {"error": "not found"})
                with PROBE_LOCK:
                    return self._send(200, fn(d))
            if path == "/api/sim/answer":
                return self._send(200, sim_answer(d))
            if path == "/api/sim/save":
                return self._send(200, sim_save(d))
            if path == "/api/sim/runs":
                return self._send(200, sim_runs(d))
            if path == "/api/clean":
                return self._send(200, clean_paste(d.get("text", "")))
            if path == "/api/text":
                if not PUNCT.sub("", d.get("text", "")):
                    return self._send(400, {"error": "paste some Japanese text first"})
                return self._send(200, make_text(d["text"], d.get("title", "").strip()))
            if path == "/api/prepare":
                return self._send(200, prepare_batch(d["text_id"], int(d.get("start", 0))))
            if path == "/api/text_note":
                return self._send(200, set_text_note(d))
            if path == "/api/questions":
                return self._send(200, prepare_questions(d["text_id"]))
            if path == "/api/part":
                return self._send(200, part_plan(d))
            if path == "/api/circle":
                return self._send(200, circle(d))
            if path == "/api/hear":
                return self._send(200, hear_answer(d))
            if path == "/api/bridge":
                return self._send(200, bridge(d))
            if path == "/api/part_words":
                return self._send(200, part_words(d))
            if path == "/api/wipe_checks":
                return self._send(200, wipe_checks(d))
            if path == "/api/check_speech":
                toks = None
                if d.get("text_id") and d.get("sentence") is not None:
                    doc = load_json(text_path(d["text_id"]), None)
                    if doc and doc["sentences"][int(d["sentence"])]["ja"] == d.get("target"):
                        toks = doc["sentences"][int(d["sentence"])]["tokens"]
                return self._send(200, compare_speech(d.get("target", ""), d.get("heard", ""), toks))
            if path == "/api/book/look":
                return self._send(200, book_look(d))
            if path == "/api/dict":
                return self._send(200, {"line": dict_line(str(d.get("ja", ""))[:40], str(d.get("context", ""))[:300])})
            if path == "/api/history":
                return self._send(200, history_add(d))
            if path == "/api/history_get":
                return self._send(200, history_get(d))
            if path == "/api/accent":
                return self._send(200, {"phrases": accent(str(d.get("text", ""))[:80])})
            if path == "/api/voice_wav":  # the model as the Windows voice says it, so its pitch can be checked
                wav, name = voice_wav(d)
                if not wav:
                    return self._send(500, {"error": name or "render failed"})
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.send_header("X-Voice", name.encode("ascii", "replace").decode())
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(wav)
                return
            if path == "/api/drill/sets":
                return self._send(200, text_drill_sets(d))
            if path == "/api/ear/plan":
                return self._send(200, ear_plan(d, int(d.get("n") or 20)))
            if path == "/api/ear/save":
                return self._send(200, ear_save(d))
            if path == "/api/quick/plan":
                return self._send(200, quick_plan(d, int(d.get("n") or 12)))
            if path == "/api/quick/save":
                return self._send(200, quick_save(d))
            if path == "/api/today":
                return self._send(200, today_view(d))
            if path == "/api/pack/get":
                return self._send(200, pack_get(d))
            if path == "/api/pack/save":
                return self._send(200, pack_save(d))
            if path == "/api/day/mark":
                return self._send(200, day_mark(d))
            if path == "/api/note":
                return self._send(200, note_add(d))
            if path == "/api/talk/aim":
                return self._send(200, talk_prompt_log(d, talk_aim(d)))
            if path == "/api/progress":
                return self._send(200, progress_view(d))
            if path == "/api/pick":
                return self._send(200, {"sentences": pick_sentences(str(d.get("word", ""))[:20], km_known(d), int(d.get("n") or 3))})
            if path == "/api/talk/plan":
                return self._send(200, talk_plan(d))
            if path == "/api/talk/snag":
                return self._send(200, talk_snag(d))
            if path == "/api/talk/save":
                return self._send(200, talk_save(d))
            if path == "/api/review/neighbour":  # #171
                return self._send(200, review_neighbour(d))
            if path == "/api/talk/ramble":  # #172
                return self._send(200, ramble_save(d))
            if path == "/api/talk/ramble/prompts":
                return self._send(200, ramble_browse(d))
            if path == "/api/line/preview":  # #190: a list checked before it goes in a plan (what the page would get)
                return self._send(200, line_items(d, {"show": d.get("show"), "items": d.get("items")}))
            if path == "/api/line/judge":  # #190
                return self._send(200, line_judge(d))
            if path == "/api/line/save":
                return self._send(200, line_save(d))
            if path == "/api/line/audio":
                try:
                    return self._send(200, raw=line_audio(d, str(d.get("id") or ""), str(d.get("part") or "full")), ctype="audio/wav")
                except Exception as e:  # noqa: BLE001
                    return self._send(503, {"error": str(e)[:200]})
            if path == "/api/scene/board":  # #189
                return self._send(200, scene_board(d))
            if path == "/api/tired":  # #188
                return self._send(200, tired_press(d))
            if path == "/api/step/feedback":  # #186
                return self._send(200, feedback_save(d))
            if path == "/api/field/save":  # #185
                return self._send(200, field_save(d))
            if path == "/api/field/places":
                return self._send(200, {"places": FIELD_PLACES, "recent": [{k: r.get(k) for k in ("id", "at", "where", "seconds", "source")}
                                                                          for r in _jsonl(field_file(d))[-5:]]})
            if path == "/api/clerk/judge":  # #182
                return self._send(200, clerk_judge(d))
            if path == "/api/clerk/save":
                return self._send(200, clerk_save(d))
            if path == "/api/clerk/wav":
                wav = clerk_wav(d)
                if not wav:
                    return self._send(500, {"error": "the Japanese voice (VOICEVOX) is not running"})
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.end_headers()
                self.wfile.write(wav)
                return
            if path == "/api/talk/ramble/mine":  # #22: his own prompts
                return self._send(200, ramble_mine_edit(d))
            if path == "/api/talk/scene":  # #15
                return self._send(200, scene_turn(d))
            if path == "/api/talk/scene/save":
                return self._send(200, scene_save(d))
            if path == "/api/recall/judge":
                return self._send(200, recall_judge(d))
            if path == "/api/recall/save":
                return self._send(200, recall_save(d))
            if path == "/api/net/judge":
                return self._send(200, net_judge(d))
            if path == "/api/net/save":
                return self._send(200, net_save(d))
            if path == "/api/lever":
                return self._send(200, lever_spec(d, d.get("name") or "feel"))
            if path == "/api/talk/fill":
                return self._send(200, {"fills": en_to_ja(str(d.get("en", ""))[:40], 5)})
            if path == "/api/breakdown":
                return self._send(200, breakdown(d))
            if path == "/api/leadin":
                return self._send(200, lead_in(d))
            if path == "/api/talk/followup":
                return self._send(200, talk_prompt_log(d, talk_followup(d)))
            if path == "/api/day/close":
                return self._send(200, {**day_close_view(d), "outside": outside_today(d)})
            if path == "/api/day/outside":  # #187
                return self._send(200, outside_save(d))
            if path == "/api/drill/make":
                return self._send(200, text_drills_make(d))
            if path == "/api/drill/unmake":
                return self._send(200, text_drill_delete(d))
            if path == "/api/kanji":
                return self._send(200, kanji_info(d))
            if path == "/api/kanji/seen":  # #153
                return self._send(200, kanji_seen(d))
            if path == "/api/plan/fire":  # #154
                return self._send(200, plan_fire(d))
            if path == "/api/drill/plan":
                return self._send(200, drill_plan(d))
            if path == "/api/drill/save":
                return self._send(200, drill_save(d))
            if path == "/api/baseline/next":
                return self._send(200, base_next(d))
            if path == "/api/baseline/judge":
                return self._send(200, base_judge(d))
            if path == "/api/baseline/save":
                return self._send(200, base_save(d))
            if path == "/api/baseline/read":  # a sitting's counts before it is saved (and for a dry run)
                return self._send(200, base_read(d.get("rows") or [], base_bank(learner(d)[1])))
            if path == "/api/soft":  # words he says he's soft on: due tomorrow at the latest
                return self._send(200, soft(d))
            if path == "/api/vv_set":  # every pattern of the phrase, rendered: the model, and what his try is matched to
                return self._send(200, vv_set(d))
            if path == "/api/old_more":
                return self._send(200, old_more(d))
            if path == "/api/earmark":
                return self._send(200, earmark(d))
            if path == "/api/kana":
                return self._send(200, {"kana": say_kana(d.get("text", ""))})
            if path == "/api/grade":
                return self._send(200, grade(d))
            if path == "/api/talk":
                return self._send(200, talk(d))
            if path == "/api/ask":
                return self._send(200, ask(d))
            if path == "/api/log":
                return self._send(200, log_events(d))
            if path == "/api/end":
                return self._send(200, end_session(d))
            if path == "/api/clientlog":  # mic / speech events from the page, for diagnosing (tutor.log)
                log.info("client %s", json.dumps(d, ensure_ascii=False)[:500])
                return self._send(200, {"ok": True})
            return self._send(404, {"error": "not found"})
        except KeyError as e:
            return self._send(404, {"error": f"missing: {e}"})
        except Exception as e:  # noqa: BLE001
            log.exception("POST %s", path)
            return self._send(500, {"error": str(e)})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"Japanese tutor on http://127.0.0.1:{PORT}  (model {MODEL}, furigana {'on' if TAGGER else 'off'})", flush=True)
    log.info("start port %s model %s furigana %s", PORT, MODEL, bool(TAGGER))
    threading.Thread(target=listener_selfcheck, daemon=True).start()  # known answers through the listener, once per start
    threading.Thread(target=record_backup, args=("server start",), daemon=True).start()  # #157
    srv.serve_forever()
