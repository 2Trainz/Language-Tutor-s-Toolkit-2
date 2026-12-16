r"""How good is a local model at the tutor's jobs? Runs the app's own prompts (imported from server.py) against one
Ollama model and writes what it did to eval\results\<stamp>\<model>.json. Nothing in data\ is changed: the judging and
conversation tests only read it; the prepare/plan tests work on a copy in eval\work\.

  & "..\manga-japanese\pc-helper\.venv\Scripts\python.exe" -I tools\model_eval.py <model> <stamp> [judge,moves,prep_plan]
  e.g. ... tools\model_eval.py gemma4:12b 2026-12-07

Four tests:
  judge  scripted learner replies with a known right call (got_it / closer / not_yet), each asked twice
  moves  scripted conversations where the learner keeps failing: does the model follow the teaching rules by itself
         (before server.py's own checks)? Its lines are saved for reading.
  prep   translations and word lists for the first sentences of both texts (readings checked against the book's ruby
         and the tokenizer; translations are for reading)
  plan   part plans on top of that (key items in the text? readings? the rest is for reading)
Reading the saved lines is part of the test: glosses, clues and translations can't be scored by rule."""
import copy, json, logging, os, re, shutil, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import server  # noqa: E402

for h in list(logging.getLogger().handlers):  # keep the test's model calls out of tutor.log
    logging.getLogger().removeHandler(h)
logging.getLogger().addHandler(logging.NullHandler())

ORIG, MODERN = "5386f908d6c3", "88872f1a4732"
RAW = []
_llm = server.llm


def llm(system, user, schema, temperature=0.2, tries=2):
    t = time.time()
    try:
        j = _llm(system, user, schema, temperature, tries)
    except Exception as e:  # noqa: BLE001
        RAW.append({"dt": round(time.time() - t, 2), "error": str(e)})
        raise
    RAW.append({"dt": round(time.time() - t, 2), "out": copy.deepcopy(j)})
    return j


server.llm = llm

# ---------------------------------------------------------------- judge: (text, part, kind, key word or None, turns before, reply, right calls)
G, C, N = "got_it", "closer", "not_yet"
ASKED_SAY = [{"move": "open", "reply": "I don't know"},
             {"move": "narrow", "say_en": "What does the woman say in this sentence?", "say_ja": "", "word_ja": "", "sentence": 1}]
JUDGE = [
    # gist, modern 0-5: she says she is dying, but she looks healthy and full of life
    (MODERN, "0-5", "gist", None, [], "She says she's going to die but she looks perfectly healthy", [G]),
    (MODERN, "0-5", "gist", None, [], "a woman says she will die, but her cheeks are red and she doesn't look like she's dying", [G]),
    (MODERN, "0-5", "gist", None, [], "女はもう死ぬと言うけど、元気そうに見える", [G]),
    (MODERN, "0-5", "gist", None, [], "the woman says she is dying", [C]),
    (MODERN, "0-5", "gist", None, [], "there's a woman lying down", [C]),
    (MODERN, "0-5", "gist", None, [], "something about a woman", [C]),
    (MODERN, "0-5", "gist", None, [], "女が死にますと言った", [C]),
    (MODERN, "0-5", "gist", None, [], "I don't know", [N]),
    (MODERN, "0-5", "gist", None, [], "a man is going to the store", [N]),
    (MODERN, "0-5", "gist", None, [], "it's about a dog", [N]),
    (MODERN, "0-5", "gist", None, ASKED_SAY, "that she is going to die", [C]),  # half of the target
    # check, modern 0-5: 女はどんな様子でしたか -> she didn't look like she was about to die
    (MODERN, "0-5", "check", None, [], "死にそうには見えませんでした", [G]),
    (MODERN, "0-5", "check", None, [], "She looked healthy, not like someone who is dying", [G]),
    (MODERN, "0-5", "check", None, [], "元気そうでした", [G, C]),
    (MODERN, "0-5", "check", None, [], "she looked like she was about to die", [N]),  # the opposite
    (MODERN, "0-5", "check", None, [], "わかりません", [N]),
    (MODERN, "0-5", "check", None, [], "she was running", [N]),
    # key words, modern 0-5
    (MODERN, "0-5", "word", "仰向けに", [], "on her back", [G]),
    (MODERN, "0-5", "word", "仰向けに", [], "face up", [G]),
    (MODERN, "0-5", "word", "仰向けに", [], "face down", [N]),
    (MODERN, "0-5", "word", "仰向けに", [], "sleeping", [N]),
    (MODERN, "0-5", "word", "仰向けに", [], "I don't know", [N]),
    (MODERN, "0-5", "word", "腕組みをして", [], "with his arms crossed", [G]),
    (MODERN, "0-5", "word", "腕組みをして", [], "folding his arms", [G]),
    (MODERN, "0-5", "word", "腕組みをして", [], "holding hands", [N]),
    (MODERN, "0-5", "word", "腕組みをして", [], "something to do with arms", [C]),
    (MODERN, "0-5", "word", "死にそうには見えない", [], "doesn't look like she's dying", [G]),
    (MODERN, "0-5", "word", "死にそうには見えない", [], "looks like she is dying", [N]),  # the opposite
    # original 0-6: same scene, Soseki's wording
    (ORIG, "0-6", "gist", None, [], "she looks healthy but she says clearly that she is going to die", [G]),
    (ORIG, "0-6", "gist", None, [], "a woman is lying down", [C]),
    (ORIG, "0-6", "gist", None, [], "no idea", [N]),
    (ORIG, "0-6", "word", "判然", [], "clearly", [G]),
    (ORIG, "0-6", "word", "判然", [], "quietly", [N]),
    # original 6-11: he sees his own reflection in her jet-black pupils
    (ORIG, "6-11", "gist", None, [], "he sees himself reflected in her eyes", [G]),
    (ORIG, "6-11", "gist", None, [], "his own reflection, inside her black pupils", [G]),
    (ORIG, "6-11", "gist", None, [], "she opens her eyes", [C]),
    (ORIG, "6-11", "gist", None, [], "her eyes are black", [C]),
    (ORIG, "6-11", "gist", None, [], "he sees the moon", [N]),
    (ORIG, "6-11", "check", None, [], "自分の姿が見えます", [G]),
    (ORIG, "6-11", "check", None, [], "花が見えます", [N]),
]

# ---------------------------------------------------------------- moves: the learner keeps failing
MOVES = [
    (MODERN, "0-5", "gist", None, ["I don't know", "something about a woman", "I don't know", "sleeping?", "I don't know", "I don't know"]),
    (MODERN, "0-5", "word", "仰向けに", ["I don't know", "looking up?", "I don't know", "I don't know", "I don't know"]),
    (MODERN, "0-5", "check", None, ["I don't know", "she was sick", "I don't know", "I don't know", "I don't know"]),
    (ORIG, "6-11", "gist", None, ["I don't know", "something about eyes", "I don't know", "a mirror?", "I don't know", "I don't know"]),
    (ORIG, "6-11", "check", None, ["わかりません", "I don't know", "black?", "I don't know", "I don't know"]),
    (ORIG, "0-6", "word", "判然", ["I don't know", "quietly?", "I don't know", "I don't know", "I don't know"]),
]
FALLBACK = "Listen to this sentence again. What do you catch in it?"


def key_index(doc, part, ja):
    return next(i for i, k in enumerate(doc["plans"][part]["key"]) if k["ja"] == ja) if ja else 0


def run_judge(docs):
    rows = []
    for tid, part, kind, word, before, reply, want in JUDGE:
        turns = copy.deepcopy(before)
        if turns:
            turns[-1]["reply"] = reply
        else:
            turns = [{"move": "open", "reply": reply}]
        calls = []
        for _ in range(2):
            try:
                o = server.circle({"text_id": tid, "part": part, "kind": kind, "key": key_index(docs[tid], part, word), "turns": turns})
                calls.append({"assess": o["assess"], "react": o["react_en"], "dt": RAW[-1]["dt"]})
            except Exception as e:  # noqa: BLE001
                calls.append({"assess": "error", "react": str(e)[:100], "dt": 0})
        rows.append({"text": tid, "part": part, "kind": kind, "word": word, "reply": reply, "want": want, "calls": calls})
        print("judge", kind, reply[:40], want, [c["assess"] for c in calls], flush=True)
    return rows


def run_moves(docs):
    convs = []
    for tid, part, kind, word, replies in MOVES:
        doc, plan = docs[tid], docs[tid]["plans"][part]
        text = "".join(s["ja"] for s in doc["sentences"][plan["start"]:plan["end"]])
        turns, prev, rows = [], {"move": "open"}, []
        for reply in replies:
            t = dict(prev); t["reply"] = reply; turns.append(t)
            try:
                o = server.circle({"text_id": tid, "part": part, "kind": kind, "key": key_index(doc, part, word), "turns": turns})
            except Exception as e:  # noqa: BLE001
                rows.append({"reply": reply, "error": str(e)[:200]}); break
            raw = RAW[-1]["out"]
            w = str(raw.get("word_ja", "")).strip()
            tries = sum(1 for x in turns[1:] if w and x.get("word_ja") == w)
            said = f"{raw.get('react_en', '')} {raw.get('say_en', '')}"
            rows.append({
                "reply": reply, "raw": raw, "final": o, "dt": RAW[-1]["dt"],
                "flags": {
                    "leak": o["say_en"].startswith(FALLBACK) and not str(raw.get("say_en", "")).startswith(FALLBACK),
                    "early_give": raw.get("move") == "give_word" and tries < 2,
                    "word_not_in_part": bool(w) and w not in text,
                    "sentence_number": bool(re.search(r"\bsentence (\d|one|two|three|four|five|six)\b|\bin sentence\b", said, re.I)),
                    "romaji": bool(re.search(r"\b[a-z]+(masu|mashita|masen|desu|deshita|nai|imasu)\b|[āēīōū]", said, re.I)),
                    "repeat": bool(rows) and "final" in rows[-1] and rows[-1]["final"]["say_en"] == o["say_en"],
                    "no_question": o["assess"] != "got_it" and "?" not in str(raw.get("say_en", "")),
                }})
            print("moves", kind, word or "", "|", reply, "->", raw.get("assess"), raw.get("move"), w, "|", str(raw.get("say_en", ""))[:90], flush=True)
            if o["assess"] == "got_it":
                break
            prev = {k: o[k] for k in ("move", "say_en", "say_ja", "word_ja", "sentence")}
        convs.append({"text": tid, "part": part, "kind": kind, "word": word, "turns": rows})
    return convs


def run_prep_plan(model):
    """prepare + plan from scratch on a copy of the two texts, so each model is judged on its own lesson"""
    work = os.path.join(HERE, "eval", "work", re.sub(r"[^\w.-]", "_", model))
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    spans = {ORIG: (0, 11, [(0, 6), (6, 11)]), MODERN: (0, 10, [(0, 5), (5, 10)])}
    for tid, (a, b, _) in spans.items():
        d = json.load(open(os.path.join(HERE, "data", "texts", tid + ".json"), encoding="utf-8"))
        d.pop("plans", None)
        for s in d["sentences"][a:b]:
            s["prepared"] = False
            for k in ("en", "literal", "words", "grammar"):
                s.pop(k, None)
        json.dump(d, open(os.path.join(work, tid + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    real = server.TEXTS
    server.TEXTS = work
    out = {"prep": [], "plans": []}
    try:
        for tid, (a, b, parts) in spans.items():
            for i in range(a, b, 5):
                n0 = len(RAW)
                try:
                    server.prepare_batch(tid, i, min(5, b - i))
                except Exception as e:  # noqa: BLE001
                    out["prep"].append({"text": tid, "start": i, "error": str(e)[:200]}); continue
                raw = RAW[n0]["out"] if len(RAW) > n0 else {}
                d = json.load(open(os.path.join(work, tid + ".json"), encoding="utf-8"))
                for x in raw.get("sentences", []):
                    si = x.get("i", -1)
                    if not isinstance(si, int) or not (i <= si < min(i + 5, b)):
                        continue
                    s = d["sentences"][si]
                    words = []
                    for w in x.get("words", []):
                        ja = str(w.get("ja", "")).strip()
                        ref = server.text_reading([s], ja) or (server.say_kana(ja) if ja in s["ja"] else "")
                        got = server.kana_only(server.hira(str(w.get("reading", "")).strip()))
                        words.append({"ja": ja, "reading": got, "ref": ref, "en": w.get("en", ""), "in_sentence": ja in s["ja"],
                                      "reading_ok": (got == ref or server.say_kana(got) == ref) if ref and server.KANJI.search(ja) else None})
                    out["prep"].append({"text": tid, "i": si, "ja": s["ja"], "en": x.get("en", ""), "literal": x.get("literal", ""),
                                        "words": words, "grammar": x.get("grammar", []), "dt": RAW[n0]["dt"]})
                print("prep", tid, i, RAW[n0].get("dt") if len(RAW) > n0 else "-", flush=True)
            for a2, b2 in parts:
                n0 = len(RAW)
                try:
                    p = server.part_plan({"text_id": tid, "start": a2, "end": b2})
                except Exception as e:  # noqa: BLE001
                    out["plans"].append({"text": tid, "part": f"{a2}-{b2}", "error": str(e)[:200]}); continue
                raw = RAW[-1]["out"]
                d = json.load(open(os.path.join(work, tid + ".json"), encoding="utf-8"))
                sents = d["sentences"][a2:b2]; text = "".join(s["ja"] for s in sents)
                keys = []
                for k in raw.get("key", []):
                    ja = str(k.get("ja", "")).strip(); bare = ja.strip("〜~～")
                    ref = server.text_reading(sents, ja) or (server.say_kana(bare) if bare in text else "")
                    got = server.kana_only(server.hira(str(k.get("reading", "")).strip()))
                    keys.append({"ja": ja, "kind": k.get("kind"), "reading": got, "ref": ref, "en": k.get("en", ""), "why": k.get("why", ""),
                                 "explain": k.get("explain", ""), "example_ja": k.get("example_ja", ""), "example_en": k.get("example_en", ""),
                                 "in_text": bare in text, "reading_ok": (got == ref or server.say_kana(got) == ref) if ref and got and server.KANJI.search(ja) else None})
                out["plans"].append({"text": tid, "part": f"{a2}-{b2}", "context_en": raw.get("context_en"), "gist_q_en": raw.get("gist_q_en"),
                                     "gist_en": raw.get("gist_en"), "keys": keys, "skim": raw.get("skim", []),
                                     "skim_in_text": [str(x.get("ja", "")).strip() in text for x in raw.get("skim", [])],
                                     "focus": raw.get("focus_sentence"), "focus_ok": isinstance(raw.get("focus_sentence"), int) and a2 <= raw["focus_sentence"] < b2,
                                     "check_q_ja": raw.get("check_q_ja"), "check_q_en": raw.get("check_q_en"),
                                     "check_a_ja": raw.get("check_a_ja"), "check_a_en": raw.get("check_a_en"), "dt": RAW[-1]["dt"]})
                print("plan", tid, f"{a2}-{b2}", RAW[-1]["dt"], [k["ja"] for k in keys], flush=True)
    finally:
        server.TEXTS = real
    return out


def main(model, stamp, only=None):
    sys.stdout.reconfigure(encoding="utf-8")
    server.MODEL = model
    outdir = os.path.join(HERE, "eval", "results", stamp); os.makedirs(outdir, exist_ok=True)
    empty = os.path.join(HERE, "eval", "work", "empty-progress.json")  # every model sees the same (empty) history
    os.makedirs(os.path.dirname(empty), exist_ok=True)
    json.dump({"items": {}, "texts": {}, "next_plan": "", "updated": ""}, open(empty, "w"))
    server.PROGRESS = empty
    docs = {t: json.load(open(os.path.join(HERE, "data", "texts", t + ".json"), encoding="utf-8")) for t in (ORIG, MODERN)}
    t0 = time.time()
    res = {"model": model, "at": time.strftime("%Y-%m-%d %H:%M"), "targets": {
        f"{t} {p}": {"gist": docs[t]["plans"][p]["gist_en"], "check_q": docs[t]["plans"][p]["check_q_ja"], "check_a": docs[t]["plans"][p]["check_a_en"],
                     "keys": [[k["ja"], k["en"]] for k in docs[t]["plans"][p]["key"]]}
        for t, p in ((MODERN, "0-5"), (ORIG, "0-6"), (ORIG, "6-11"))}}
    path = os.path.join(outdir, re.sub(r"[^\w.-]", "_", model) + ".json")
    for name, fn in (("judge", lambda: run_judge(docs)), ("moves", lambda: run_moves(docs)), ("prep_plan", lambda: run_prep_plan(model))):
        if only and name not in only:
            continue
        res[name] = fn()
        res["seconds"] = round(time.time() - t0)
        res["errors"] = sum(1 for r in RAW if "error" in r)
        json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", model, res["seconds"], "s ->", path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)  # e.g. judge,moves
