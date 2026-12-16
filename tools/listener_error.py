r"""How often does the listener get a KNOWN answer wrong? (PATCHES #158)

Known words and known story lines are spoken by VOICEVOX voices and sent through the same judges the learner's own
answers go through:
  words -> probe_say   (the judge of the maps, the recall tool and the net: match / close / other / silent)
  lines -> hear_answer + compare_speech   (the Story's say-back, the local ear only; Chrome's ear can't be run here)

The words come from the word bank by length (1, 2, 3, 4, 5+ morae), never from the files that hold words not yet asked
(net cues, the net pool, held probes). The misses are counted by length, kind and voice.

What it can and can't show: a miss here is the listener's, since the voice said the right word. It is a floor for a
learner's own voice, not a measure of it: clean synthetic speech is easier to hear than a person thinking aloud.

  & "..\manga-japanese\pc-helper\.venv\Scripts\python.exe" -I tools\listener_error.py            (uses the GPU: not while he studies)
  ... listener_error.py --per 60 --lines 30       words per length, lines per length band
  ... listener_error.py --report                  print the summary of the newest run again

It stops by itself if the learner starts a step. Run it again and it carries on where it stopped (rows are kept as it
goes in data/selfcheck/listener_error/<day>.jsonl; the summary beside it as <day>.summary.json)."""
import argparse, base64, collections, datetime as dt, glob, hashlib, json, logging, os, random, re, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import jaconv  # noqa: E402
import server as S  # noqa: E402

for h in list(logging.getLogger().handlers):  # keep this out of tutor.log
    logging.getLogger().removeHandler(h)
logging.getLogger().addHandler(logging.NullHandler())

OUT = os.path.join(S.DATA, "selfcheck", "listener_error")
CACHE = os.path.join(S.TTS_DIR, "listener_check")
# (label, VOICEVOX speaker, speed, what the voice is given). 11 is the tutor's own voice.
WORD_CONDS = [("tutor's voice", 11, 1.0, "word"), ("tutor's voice, slow", 11, 0.8, "word"),
              ("tutor's voice, from kana", 11, 1.0, "kana"),  # how the start-up check makes its sound
              ("second man", 13, 1.0, "word"), ("woman", 2, 1.0, "word"), ("second woman", 8, 1.0, "word")]
LINE_CONDS = [c for c in WORD_CONDS if c[3] == "word"]
SMALL = "ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ"
JA = re.compile(r"[぀-ヿ一-鿿々ー]+")


def morae(kana):
    return len([c for c in kana if c not in SMALL])


def loose(kana):
    """A reading as sounds, so きょう and キョオ and キョー count as the same."""
    r = jaconv.kana2alphabet(jaconv.kata2hira(re.sub(r"['/_、。\s？?！!]", "", kana or "")))
    r = re.sub(r"([aiueo])ー", r"\1\1", r)
    return r.replace("ou", "oo").replace("ei", "ee")


def held_words():
    """Every Japanese word in the files that hold what he hasn't been asked yet: none of these is used here."""
    out = set()
    L = os.path.join(S.LEARNERS, "*", "*")
    files = [os.path.join(HERE, "content", "ja", "net_cues.json")] + glob.glob(os.path.join(L, "net_pool*.md")) \
        + glob.glob(os.path.join(L, "probes", "held", "*")) + glob.glob(os.path.join(L, "plans", "*.plan.json"))
    for f in files:
        try:
            out.update(JA.findall(open(f, encoding="utf-8").read()))
        except OSError:
            pass
    return out


def pick_words(per, seed):
    held, by, seen = held_words(), collections.defaultdict(list), set()
    for line in open(os.path.join(S.DATA, "bank", "ja", "words.jsonl"), encoding="utf-8"):
        w = json.loads(line)
        kana, n = w.get("kana") or "", 0
        if not kana or not re.fullmatch(r"[぀-ヿー]+", kana) or kana in seen:
            continue
        if w["ja"] in held or w.get("show") in held or kana in held or w.get("pos") in ("other", "expr"):
            continue
        n = min(morae(kana), 5)
        if not w.get("rank") or w["rank"] > (3000 if n > 1 else 10000):
            continue
        seen.add(kana)
        by[n].append({"id": w["id"], "ja": w["ja"], "kana": kana, "rank": w["rank"], "morae": n,
                      "kind": "loanword" if re.fullmatch(r"[゠-ヿー]+", w["ja"]) else w["pos"]})
    rnd, out = random.Random(seed), []
    for n in sorted(by):
        rnd.shuffle(by[n])
        out += sorted(by[n][:per], key=lambda x: x["rank"])
    return out


def pick_lines(per, seed):
    bands, by = [(4, 8), (9, 16), (17, 28), (29, 40)], collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(S.DATA, "texts", "*.json"))):
        doc = json.load(open(f, encoding="utf-8"))
        for i, s in enumerate(doc.get("sentences") or []):
            ja = (s.get("ja") or "").strip()
            b = next((k for k, (lo, hi) in enumerate(bands) if lo <= len(ja) <= hi), None)
            if b is not None and s.get("tokens") and not re.search(r"[A-Za-z0-9０-９]", ja):
                by[b].append({"id": f"{doc['id']}:{i}", "ja": ja, "tokens": s["tokens"], "chars": len(ja),
                              "band": f"{bands[b][0]}-{bands[b][1]} characters"})
    rnd, out = random.Random(seed), []
    for b in sorted(by):
        rnd.shuffle(by[b])
        out += by[b][:per]
    return out


def synth(text, speaker, rate):
    """-> (wav bytes, the kana the engine read). The tutor's own way of making a voice (probe_wav), for any speaker."""
    os.makedirs(CACHE, exist_ok=True)
    key = os.path.join(CACHE, hashlib.sha1(f"lc1|{speaker}|{rate:.2f}|{text}".encode()).hexdigest()[:16])
    if os.path.isfile(key + ".wav") and os.path.isfile(key + ".kana"):
        return open(key + ".wav", "rb").read(), open(key + ".kana", encoding="utf-8").read()
    eq = json.loads(S._vv("/audio_query", {"text": text, "speaker": speaker}, {}))
    ekana = eq.get("kana") or ""
    eq.update({"speedScale": rate, "outputSamplingRate": 24000, "outputStereo": False})
    q = eq
    try:
        q2, kana = S.vv_query(text, speaker=speaker, rate=rate)
        if loose(kana) == loose(ekana):  # the dictionary's pitch, when our reading and the engine's agree
            q = q2
    except Exception:  # noqa: BLE001
        pass
    data = S._vv("/synthesis", {"speaker": speaker}, q, timeout=60)
    open(key + ".wav", "wb").write(data)
    open(key + ".kana", "w", encoding="utf-8").write(ekana)
    return data, ekana


def learner_busy(since):
    """He started a step after this run began: stop (the listener is the one GPU his answers need)."""
    for f in glob.glob(os.path.join(S.LEARNERS, "*", "*", "days.jsonl")):
        if "zz_" in f or os.path.getmtime(f) < since:
            continue
        try:
            last = json.loads([x for x in open(f, encoding="utf-8") if x.strip()][-1])
            if last.get("phase") == "start":
                return True
        except (OSError, ValueError, IndexError):
            pass
    return False


def run(per, nlines, seed):
    st = S.hear_state()
    if not st or not st.get("ready") or not S.vv_up():
        sys.exit("The listener or the voice isn't up: start the tutor first.")
    os.makedirs(OUT, exist_ok=True)
    day = dt.date.today().isoformat()
    path = os.path.join(OUT, day + ".jsonl")
    done = set()
    if os.path.isfile(path):
        done = {(r["test"], r["cond"], r["id"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    words, lines = pick_words(per, seed), pick_lines(nlines, seed)
    jobs = [("word", c, w) for c in WORD_CONDS for w in words] + [("line", c, s) for c in LINE_CONDS for s in lines]
    todo = [j for j in jobs if (j[0], j[1][0], j[2]["id"]) not in done]
    print(f"{len(words)} words x {len(WORD_CONDS)} voices + {len(lines)} lines x {len(LINE_CONDS)} voices = {len(jobs)} clips; "
          f"{len(todo)} to do", flush=True)
    t0, since = time.time(), time.time()
    with open(path, "a", encoding="utf-8") as out:
        for k, (test, (label, speaker, rate, given), it) in enumerate(todo):
            if k % 50 == 0:
                if learner_busy(since):
                    print("He started a step: stopped. Run it again later; it carries on.", flush=True)
                    return False
                if k:
                    print(f"  {k} of {len(todo)}  ({(time.time() - t0) / k:.2f} s a clip)", flush=True)
            row = {"test": test, "cond": label, "speaker": speaker, "rate": rate, "given": given, "id": it["id"], "ja": it["ja"]}
            try:
                if test == "word":
                    wav, ekana = synth(it["kana"] if given == "kana" else it["ja"], speaker, rate)
                    r = S.probe_say({"wav": base64.b64encode(wav).decode(), "show": it["ja"], "kana": it["kana"], "dry": 1,
                                     "item": "listener_error"})
                    row.update({"kana": it["kana"], "morae": it["morae"], "kind": it["kind"], "rank": it["rank"],
                                "voice_read": ekana, "read_ok": loose(ekana) == loose(it["kana"]),
                                "verdict": r.get("verdict") or "error", "heard": r.get("ja") or "", "heard_en": r.get("en") or "",
                                "p": r.get("p"), "ms": r.get("ms"), "error": r.get("error")})
                else:
                    wav, ekana = synth(it["ja"], speaker, rate)
                    h = S.hear_answer({"wav": base64.b64encode(wav).decode(), "lang": "ja", "text_id": "", "part": "", "dry": True})
                    c = S.compare_speech(it["ja"], h.get("ja") or "", it["tokens"]) if not h.get("error") else {}
                    sc = c.get("score")
                    row.update({"chars": it["chars"], "band": it["band"], "heard": h.get("ja") or "", "score": sc,
                                "verdict": "error" if sc is None else "got" if sc >= 85 else "partly" if sc >= 55 else "missed",
                                "ms": h.get("ms"), "error": h.get("error")})
            except Exception as e:  # noqa: BLE001
                row.update({"verdict": "error", "error": f"{type(e).__name__}: {e}"})
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return True


def rate_of(rows, ok):
    n = len(rows)
    k = sum(1 for r in rows if not ok(r))
    return {"n": n, "missed": k, "rate": round(k / n, 3) if n else None}


def summary(path):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    words = [r for r in rows if r["test"] == "word" and r["verdict"] != "error"]
    lines = [r for r in rows if r["test"] == "line" and r["verdict"] != "error"]
    fair = [r for r in words if r.get("read_ok")]  # the voice said the reading that was asked
    okw, okl = (lambda r: r["verdict"] == "match"), (lambda r: r["verdict"] == "got")
    conds = [c[0] for c in WORD_CONDS]
    s = {"at": dt.datetime.now().isoformat(timespec="seconds"), "rows": len(rows),
         "errors": sum(1 for r in rows if r["verdict"] == "error"),
         "voice_read_another_reading": len(words) - len(fair),
         "words": {"all": rate_of(fair, okw),
                   "by_voice": {c: rate_of([r for r in fair if r["cond"] == c], okw) for c in conds},
                   "by_morae": {str(n) + ("+" if n == 5 else ""): rate_of([r for r in fair if r["morae"] == n], okw) for n in range(1, 6)},
                   "by_morae_and_voice": {c: {str(n): rate_of([r for r in fair if r["morae"] == n and r["cond"] == c], okw)["rate"]
                                              for n in range(1, 6)} for c in conds},
                   "by_kind": {k: rate_of([r for r in fair if r["kind"] == k], okw) for k in sorted({r["kind"] for r in fair})},
                   "verdicts": dict(collections.Counter(r["verdict"] for r in fair))},
         "lines": {"all": rate_of(lines, okl),
                   "by_voice": {c[0]: rate_of([r for r in lines if r["cond"] == c[0]], okl) for c in LINE_CONDS},
                   "by_length": {b: rate_of([r for r in lines if r["band"] == b], okl) for b in sorted({r["band"] for r in lines}, key=lambda x: int(x.split("-")[0]))},
                   "mean_score": round(sum(r["score"] for r in lines) / len(lines), 1) if lines else None,
                   "verdicts": dict(collections.Counter(r["verdict"] for r in lines))}}
    # a word every voice missed is the listener's own blind spot; one voice only is that voice
    per = collections.defaultdict(dict)
    for r in fair:
        per[r["id"]][r["cond"]] = r["verdict"] == "match"
    full = {i: v for i, v in per.items() if len(v) == len(conds)}
    s["words"]["missed_by_every_voice"] = sorted(i for i, v in full.items() if not any(v.values()))
    s["words"]["missed_by_some_voice"] = sum(1 for v in full.values() if any(v.values()) and not all(v.values()))
    s["words"]["heard_by_every_voice"] = sum(1 for v in full.values() if all(v.values()))
    json.dump(s, open(path[:-6] + ".summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return s


def show(s):
    pc = lambda d: "   -" if not d["n"] else f"{100 * d['rate']:4.0f}%  ({d['missed']} of {d['n']})"
    w, ln = s["words"], s["lines"]
    print(f"\nWORDS, a known word not judged a match: {pc(w['all'])}"
          f"   [left out: {s['voice_read_another_reading']} where the voice read another reading; {s['errors']} errors]")
    for name, key in (("by length (morae)", "by_morae"), ("by voice", "by_voice"), ("by kind", "by_kind")):
        print(f"  {name}")
        for k, d in w[key].items():
            print(f"    {k:28s} {pc(d)}")
    print(f"  heard by every voice {w['heard_by_every_voice']}, by some {w['missed_by_some_voice']}, by none {len(w['missed_by_every_voice'])}")
    print(f"  what the misses were judged: {w['verdicts']}")
    print(f"\nLINES said back, a known line not judged 'got' (85+): {pc(ln['all'])}   mean score {ln['mean_score']}")
    for name, key in (("by length", "by_length"), ("by voice", "by_voice")):
        print(f"  {name}")
        for k, d in ln[key].items():
            print(f"    {k:28s} {pc(d)}")
    print(f"  verdicts: {ln['verdicts']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=60)
    ap.add_argument("--lines", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        run(a.per, a.lines, a.seed)
    newest = sorted(glob.glob(os.path.join(OUT, "*.jsonl")))
    if newest:
        show(summary(newest[-1]))
