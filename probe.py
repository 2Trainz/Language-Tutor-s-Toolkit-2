"""The probe runner (CORE.md, PICTURE.md): plays a probe brief the model wrote, picking each item itself as it goes.

The model sets the aim in a brief (data/learners/<l>/<lang>/probes/<id>.brief.json); the page (static/probe.html)
asks for one item at a time; every answer goes straight into the picture as evidence, tagged with the brief's id as
the session. General: nothing about any learner is in here; what to probe comes from the brief and the bank.

A brief:
  {"id": "2026-12-13a", "title": "...", "note": "shown before the start",
   "parts": [{"skill": "hear" | "read", "format": "word" | "sentence" | "pairs", "minutes": 6, "max_items": 60,
              "bands": [1, 6], "tags": {"travel": 0.25}, "expect": {"edge": 1500, "slope": 2.0},
              "follow_up": true, "rate": 1.0}]}
  format: word (one word's meaning) | spot (a sentence is played; which of four meanings was in it: catching a word
          in running speech) | sentence (the whole sentence's meaning; can be passed on one word, so weak) | pairs
  same_as: k        this part asks exactly the words part k asked in this session, in a new order (e.g. read what
                    was heard): each word compared with itself; the result has a "paired" table
  reveal: false     no answer screen: nothing is shown until the end, so a later part isn't primed by this one
  format say        recall, the other direction: the meaning is shown in English and the learner says the word (or
                    types it, T); the server's listener judges it, a hint (first sound, length) gives a second try,
                    then the word is shown and played and the learner confirms or overrules the judge. skill "say",
                    task "recall". Rows: the cold try, and the hinted try with cond.after "missed-cold"
  same_as: {"session": id, "part": k}   the words that part of an EARLIER session asked (e.g. say what was read)
  words: [ids]      exactly these words, each once, in a new order (the model picked them and read their cues)
  pinned_only: true only words whose English cue points to them alone (bank `pinned`): a form-recall part
  hint: false       no first-sound hint after a miss (it would prime a later part)
  THE FOUR STEPS (Laufer & Goldstein 2004), direction x task, easiest to hardest:
    meaning recognition  format word:          hear or read the word, pick its meaning        (dir meaning, recognize)
    meaning recall       format tell-meaning:  hear the word, say (or type) its meaning in English  (dir meaning, recall)
    form recognition     format pick-word:     the English cue, pick the word among four, in kana   (dir form, recognize)
    form recall          format say:           the English cue, say (or type) the word        (dir form, recall)
  With reveal false, a recall answer is never shown: the learner confirms what the listener heard (or types what he
  said) and the judge's call stands. A brief's "ladder" names the steps; end() then gives each word its level.
  unseen: true      only words never asked before in any skill or direction (nothing primed)
  pick: "even"      draw evenly across the part's bands instead of aiming at the edge: a share known per word list
                    (e.g. "which of the top 500 are holes"), not the curve's edge
  tags {"loan": s}  loanwords (katakana only) are kept out of the curve and the picker unless a part asks for them
  expect = what the model expects, written before the session, every key optional (PICTURE.md, "Expect everything"):
    edge, slope, edge_range   the curve; each item's predicted p comes from edge + slope, so `picture check` scores it
    bands {"1": 0.9}          share known per band
    tags {"travel": -0.15}    a tag's words against the curve at their ranks (negative = below it)
    script {"kana": 0.1}      kana-only vs kanji words against the curve (read parts)
    features {"voicing": .85} pairs: share right per sound feature, "all" for the whole part
    follow_known 0.4          share of words missed by ear then recognised in writing
    dk_rate, wrong_rate, replay_rate, median_ms
    why {"edge": "..."}       the reason for each, kept with the result
  end() checks each against what happened. Leave expect out and nothing is predicted or checked.
"""
import collections, datetime, hashlib, json, math, os, random, re

import bands
import picture


def _hash(path):
    try:
        return hashlib.sha1(open(path, "rb").read()).hexdigest()[:10]
    except OSError:
        return None


_HERE = os.path.dirname(os.path.abspath(__file__))
# The instrument, fixed when this module loads (the server loads it once per start): stamped on every answer
TOOL = {"probe": _hash(__file__), "page": _hash(os.path.join(_HERE, "static", "probe.html")),
        "server": _hash(os.path.join(_HERE, "server.py"))}

CHANCE = 0.1     # four choices and "don't know", and the learner asked not to guess: luck adds about this much
EXPLORE = 0.2    # share of items drawn from anywhere in the allowed bands: holes and islands off the curve
STOP = {"to", "a", "an", "the", "be", "of", "one's", "someone", "something", "(", ")", "etc.", "or", "in", "on", "for"}


def _dirs(d):
    learner_dir = os.path.dirname(d["_pdir"])
    pd = os.path.join(learner_dir, "probes")
    os.makedirs(pd, exist_ok=True)
    return pd


def ctx_of(part):
    return "sentence" if part.get("format") in ("sentence", "spot") else "isolated"


def fmt_of(part):
    """The evidence's cond.fmt for a part's format."""
    return {"pairs": "pair", "spot": "spot", "say": "free", "tell-meaning": "free"}.get(part.get("format", "word"), "choice")


def task_of(part):
    return "recall" if part.get("format") in ("say", "tell-meaning") else "recognize"


def dir_of(part):
    """What the learner supplies: the form (the Japanese) or the meaning."""
    return "form" if part.get("format") in ("say", "pick-word") else "meaning"


def skill_of(part):
    return part.get("skill") or {"say": "say", "pick-word": "read", "tell-meaning": "hear"}.get(part.get("format"), "hear")


def _source(d, b, part):
    """A same_as part's source: (that part, its session id). An int is a part of this brief; a dict names an earlier one."""
    sa = part["same_as"]
    if isinstance(sa, dict):
        sb = _brief(d, str(sa["session"]).removesuffix(".dry"))
        return sb["parts"][int(sa.get("part", 0))], str(sa["session"])
    return b["parts"][int(sa)], session_id(d, b["id"])


def open_(d):
    """Resolve learner, language and dry from a request; -> d with _pdir, _lang, _dry."""
    dry = bool(d.get("dry"))
    pd = picture.pdir(d.get("learner") or None, d.get("lang") or None, dry=dry)
    d["_pdir"], d["_lang"], d["_dry"] = pd, os.path.basename(os.path.dirname(pd)), dry
    return d


def session_id(d, bid):
    return bid + (".dry" if d["_dry"] else "")


def briefs(d):
    d = open_(d)
    pd = _dirs(d)
    out = []
    for fn in sorted(os.listdir(pd)):
        if not fn.endswith(".brief.json"):
            continue
        b = json.load(open(os.path.join(pd, fn), encoding="utf-8-sig"))
        b.setdefault("id", fn[:-len(".brief.json")])
        res = os.path.join(pd, f"{session_id(d, b['id'])}.result.json")
        b["done"] = os.path.isfile(res)
        out.append(b)
    return {"briefs": out, "pending": [b for b in out if not b["done"]]}


def _brief(d, bid):
    p = os.path.join(_dirs(d), f"{bid}.brief.json")
    b = json.load(open(p, encoding="utf-8-sig"))
    b.setdefault("id", bid)
    return b


def _tokens(g):
    return {t for t in re.findall(r"[a-z']+", g.lower()) if t not in STOP}


def gnorm(g):
    """A gloss compared with another (the bank's rule): lower case, no (notes), no leading "to "."""
    g = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", "", g.lower())).strip(" .;")
    return g[3:] if g.startswith("to ") else g


def _choices(target, pool, rnd, n=3):
    """Three wrong meanings: same part of speech, near in frequency, no shared meaning words, not sound-alikes."""
    tt, r0 = _tokens(target["gloss"]), target.get("rank") or 3000
    cands = [w for w in pool if w["id"] != target["id"] and w["pos"] == target["pos"] and w["kana"] != target["kana"]
             and not (_tokens(w["gloss"]) & tt) and w["gloss"] != target["gloss"]]
    near = [w for w in cands if w.get("rank") and r0 / 2.5 <= w["rank"] <= r0 * 2.5] or cands
    if len(near) < 12:  # the most common words have few neighbours of their kind: take the nearest by rank
        near = sorted(cands, key=lambda w: abs(math.log(w.get("rank") or 3000) - math.log(r0)))[:12]
    picks, seen = [], set()
    for w in rnd.sample(near, min(len(near), 40)):
        if _tokens(w["gloss"]) & seen:
            continue
        picks.append(w)
        seen |= _tokens(w["gloss"])
        if len(picks) == n:
            break
    return picks


def _seen(evidence, skill, ctx):
    return {e["item"] for e in evidence if e["skill"] == skill and (e.get("cond") or {}).get("ctx", "isolated") == ctx}


# ---------------------------------------------------------------- known-answer checks (2026-12-13)
# A brief's "checks": {"parts": [k, ...], "every": n, "planted": share}. In those spoken parts, after every n answers, one
# item whose answer is known: he reads a shown word aloud (Japanese parts) or says a shown English word (meaning
# parts). It measures the listener on his voice, and whether a wrong hearing gets caught: some checks show a planted
# wrong hearing on purpose, and he is told right after whether he caught it. Kept in probes/<session>.checks.jsonl,
# never in the picture: they test the instrument, not what he knows.
CHECK_EN = {"water": "waiter", "train": "rain", "teacher": "cheater", "door": "floor", "money": "honey", "friend": "fried",
            "window": "widow", "coffee": "toffee", "letter": "better", "morning": "warning", "doctor": "daughter", "chair": "share",
            "bread": "bed", "summer": "simmer", "garden": "pardon", "milk": "silk"}
_NEAR = {"か": "が", "が": "か", "た": "だ", "だ": "た", "さ": "ざ", "ざ": "さ", "し": "ち", "ち": "し", "は": "ば", "ば": "は", "ま": "な",
         "な": "ま", "み": "に", "に": "み", "す": "ず", "ず": "す", "こ": "ご", "ご": "こ", "と": "ど", "ど": "と", "き": "ぎ", "ぎ": "き",
         "く": "ぐ", "ぐ": "く", "つ": "す", "ほ": "ぼ", "え": "い", "い": "え", "う": "お", "お": "う", "る": "ろ", "ろ": "る", "り": "に",
         "て": "で", "で": "て", "せ": "ぜ", "そ": "ぞ", "け": "げ", "げ": "け", "も": "の", "の": "も", "や": "よ", "よ": "や", "わ": "は"}


def _checks_path(d, sess):
    return os.path.join(_dirs(d), f"{sess}.checks.jsonl")


def _check_rows(d, sess):
    try:
        with open(_checks_path(d, sess), encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []


def _plant_ja(kana, rnd):
    """One kana changed to a near sound: the kind of slip the listener makes (こえ -> ことえ, たつ -> たす)."""
    at = [i for i, c in enumerate(kana) if c in _NEAR]
    if not at:
        return kana + "ん"
    i = rnd.choice(at)
    return kana[:i] + _NEAR[kana[i]] + kana[i + 1:]


def _edge_for_rate(rate, ranks, slope):
    """A part that states only the share it expects (got_rate): the edge at which the curve's mean over its words is that
    share, so each word's prediction follows the brief (#126; maps 4-5 fell back to the default edge, p 0.8-1.0)."""
    if not ranks:
        return bands.PRIOR[0]
    lo, hi = 0.0, 14.0  # log edge
    for _ in range(50):
        mid = (lo + hi) / 2
        if sum(bands.p_known(r, math.exp(mid), slope) for r in ranks) / len(ranks) < rate:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2)


def check_item(d, b, k, part, sess, ev, words, rnd):
    """A known-answer item, when one is due in this part; else None."""
    spec = b.get("checks") or {}
    if k not in (spec.get("parts") or []):
        return None
    every = max(2, int(spec.get("every", 12)))
    mine = [c for c in _check_rows(d, sess) if c.get("part") == k]
    n_real = sum(1 for e in ev if e.get("session") == sess and e.get("part") == k and not e["cond"].get("after"))
    if n_real < (len(mine) + 1) * every:
        return None
    asked = {c["text"] for c in _check_rows(d, sess)}
    plant = rnd.random() < float(spec.get("planted", 0.3))
    if part.get("format") == "tell-meaning":
        word = rnd.choice([w for w in CHECK_EN if w not in asked] or list(CHECK_EN))
        return {"ok": True, "kind": "check", "mode": "en", "key": f"check:{k}:{len(mine)}", "item": "en:" + word, "text": word,
                "kana": "", "senses": [word], "plant": CHECK_EN[word] if plant else None, "n": len(mine) + 1, "part": part}
    brief_words = {i for p in b["parts"] for i in (p.get("words") or [])}
    pool = [w for w in words.values() if w.get("rank") and w["rank"] <= 600 and w.get("probe", True) and w["pos"] == "noun"
            and "loan" not in (w.get("tags") or []) and w["id"] not in brief_words and w["show"] not in asked and len(w["kana"]) >= 2
            and w.get("pinned") and w["show"] != w["kana"]]
    w = rnd.choice(pool)
    return {"ok": True, "kind": "check", "mode": "ja", "key": f"check:{k}:{len(mine)}", "item": w["id"], "text": w["show"],
            "kana": w["kana"], "plant": _plant_ja(w["kana"], rnd) if plant else None, "n": len(mine) + 1, "part": part}


def _answer_check(d, b, sess):
    """A known-answer item -> one line in probes/<session>.checks.jsonl (never the picture)."""
    q, c = d["q"], d.get("check") or {}
    corrected = c.get("corrected")
    right = c.get("verdict") == "match"
    skipped = c.get("verdict") == "skipped"
    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "session": sess, "part": int(d.get("part", 0)),
           "n": q.get("n"), "mode": q.get("mode"), "text": q.get("text"), "kana": q.get("kana"),
           "heard": c.get("heard", ""), "p": c.get("p"), "verdict": c.get("verdict"), "listener_right": None if skipped else right,
           "plant": q.get("plant"), "shown": c.get("shown", ""), "said_ok": not corrected, "corrected": corrected,
           "caught": None if skipped else (corrected is not None) if (q.get("plant") or not right) else None, "ms": c.get("ms"), "tool": TOOL}
    with open(_checks_path(d, sess), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True, "check": row}


def checks_summary(rows):
    """The listener on his voice (known answers), and what got caught: planted hearings and the listener's own slips."""
    if not rows:
        return None
    out = {"n": len(rows), "rows": rows}
    done = [x for x in rows if x["listener_right"] is not None]  # a skipped check says nothing
    for m in ("ja", "en"):
        r = [x for x in done if x["mode"] == m]
        out[m] = {"n": len(r), "listener_right": sum(x["listener_right"] for x in r)}
    pl = [x for x in done if x.get("plant")]
    real = [x for x in done if not x.get("plant") and not x["listener_right"]]
    out["planted"] = {"n": len(pl), "caught": sum(bool(x["caught"]) for x in pl)}
    out["real_slips"] = {"n": len(real), "caught": sum(bool(x["caught"]) for x in real)}
    return out


def next_item(d):
    """-> one item to put to the learner now, with its choices, and the curve as it stands."""
    d = open_(d)
    b = _brief(d, d["brief"])
    part = b["parts"][int(d.get("part", 0))]
    skill, fmt, ctx = skill_of(part), part.get("format", "word"), ctx_of(part)
    words, meta = bands.bank(d["_lang"])
    ev = picture._rows(d["_pdir"], "evidence.jsonl")
    chk = check_item(d, b, int(d.get("part", 0)), part, session_id(d, b["id"]), ev, words, random.Random())
    if chk:
        return chk
    used = set(d.get("used") or [])
    rnd = random.Random()
    lo_b, hi_b = (part.get("bands") or [1, len(meta["bands"])])
    rmin, rmax = meta["bands"][lo_b - 1]["from"], meta["bands"][hi_b - 1]["to"]
    exp = part.get("expect") or {}
    prior = (float(exp.get("edge", bands.PRIOR[0])), float(exp.get("slope", bands.PRIOR[1])))
    if "edge" not in exp and exp.get("got_rate") is not None and part.get("words"):
        prior = (_edge_for_rate(exp["got_rate"], [words[i]["rank"] for i in part["words"] if i in words and words[i].get("rank")], prior[1]), prior[1])
    rows = bands.rows_for(ev, words, skill, ctx, task=task_of(part), fmt=fmt_of(part), dir=dir_of(part))
    edge, slope, elo, ehi = bands.fit(rows, prior)
    fit = {"edge": round(edge), "range": [round(elo), round(ehi)], "slope": round(slope, 1), "probes": len(rows)}

    if fmt == "pairs":
        pairs = [json.loads(x) for x in open(os.path.join(bands.ROOT, "data", "bank", d["_lang"], "pairs.jsonl"), encoding="utf-8")]
        pairs = [p for p in pairs if rmin <= p["rank"] <= rmax and f"{p['a']['kana']}|{p['b']['kana']}" not in used] or pairs
        p = rnd.choice(pairs)
        side = rnd.choice("ab")
        opts = [p["a"], p["b"]]
        rnd.shuffle(opts)
        return {"ok": True, "kind": "pairs", "key": f"{p['a']['kana']}|{p['b']['kana']}", "item": p["id"], "feature": p["feature"],
                "play": p[side]["kana"], "choices": [{"text": o["kana"], "sub": o["show"]} for o in opts],
                "answer": opts.index(p[side]), "chance": 0.5, "skill": "hear", "ctx": "isolated", "fit": fit, "part": part}

    tags = part.get("tags") or {}
    pool = [w for w in words.values() if w["id"] not in used and w.get("probe", True) and (fmt not in ("spot", "sentence") or w["sents"])
            and ("loan" in tags or "loan" not in w["tags"])]
    ranked = [w for w in pool if w.get("rank") and rmin <= w["rank"] <= rmax and "loan" not in w["tags"]]
    seen = _seen(ev, skill, ctx)
    if part.get("unseen"):  # nothing asked before, in any skill or direction
        seen = seen | {e["item"] for e in ev}
    fresh = [w for w in ranked if w["id"] not in seen] or ranked
    roll, w = rnd.random(), None
    acc = 0.0
    if part.get("words"):  # exactly these words, each once: the model chose them (and read their cues)
        k, sess = int(d.get("part", 0)), session_id(d, b["id"])
        done = {e["item"] for e in ev if e.get("session") == sess and e.get("part") == k and not e["cond"].get("after")}
        # not the page's "used": it spans the whole session, and the parts ask the same words again
        left = [i for i in dict.fromkeys(part["words"]) if i in words and i not in done
                and (not part.get("pinned_only") or words[i].get("pinned"))]
        if not left:
            return {"ok": True, "done": True, "part": part}
        w, why, roll = words[rnd.choice(left)], "from the brief's word list", 2.0
    elif "same_as" in part:  # exactly the words an earlier part of this session asked, each once, in a new order
        (src, src_sess), sess = _source(d, b, part), session_id(d, b["id"])
        sa = part["same_as"]
        src_k = int(sa.get("part", 0)) if isinstance(sa, dict) else int(sa)
        mine = lambda pt, ss, k: [e["item"] for e in ev if e.get("session") == ss and e.get("part", k) == k and _skill_fits(pt, e)
                                  and e["cond"].get("ctx") == ctx_of(pt) and e["cond"].get("fmt") == fmt_of(pt) and not e["cond"].get("after")]
        done = set(mine(part, sess, int(d.get("part", 0))))
        left = [i for i in dict.fromkeys(mine(src, src_sess, src_k)) if i not in done and i in words]
        if not left:
            return {"ok": True, "done": True, "part": part}
        w, why = words[rnd.choice(left)], (f"same word as {src_sess}" if src_sess != sess else f"same word as part {int(part['same_as']) + 1}")
        roll = 2.0  # skip the tag draw
    for tag, share in tags.items():
        acc += float(share)
        if roll < acc:
            tw = [x for x in pool if tag in x["tags"] and x["id"] not in seen] or [x for x in pool if tag in x["tags"]]
            if tw:
                w = rnd.choice(tw)
            why = f"tag {tag}"
            break
    if w is None and roll <= 1.0 and part.get("pick") == "even":
        w, why = rnd.choice(fresh), "even spread"
    if w is None and roll <= 1.0 and rnd.random() < EXPLORE:
        w, why = rnd.choice(fresh), "explore"
    if w is None:  # aim near the edge, where an answer says most
        target = math.exp(math.log(edge) + rnd.gauss(0, 0.7))
        target = min(rmax, max(rmin, target))
        near = sorted(fresh, key=lambda x: abs(math.log(x["rank"]) - math.log(target)))[:6]
        w, why = rnd.choice(near), f"edge (aimed at rank {round(target)})"

    item = {k: w[k] for k in ("id", "show", "kana", "gloss", "rank", "band", "pos", "tags")}
    out = {"ok": True, "kind": fmt, "key": w["id"], "item": w["id"], "word": item, "skill": skill, "ctx": ctx,
           "why": why, "chance": CHANCE, "fit": fit, "part": part}
    cue = w.get("cue") or w["gloss"]
    if fmt == "say":  # form recall: the meaning in English; he says the word. No choices, no luck
        k = re.sub(r"[ゃゅょぁぃぅぇぉゎャュョァィゥェォ]", "", w["kana"])
        out.update({"cue": cue, "pos": w.get("pos"), "play": w["kana"], "choices": [], "answer": None, "chance": 0.0,
                    "hint": w["kana"][0] + " ・" * (len(k) - 1), "morae": len(k), "rivals": w.get("rivals") or [],
                    "pinned": w.get("pinned", True)})
    elif fmt == "tell-meaning":  # meaning recall: he hears the word and says what it means. The senses go to the judge only
        out.update({"play": w["kana"], "choices": [], "answer": None, "chance": 0.0, "senses": w.get("senses") or [w["en"]]})
    elif fmt == "pick-word":  # form recognition: the English cue, four words in kana. Wrong ones share no meaning with it
        riv = {r["id"] for r in w.get("rivals") or []}
        sense = {gnorm(g) for g in w.get("sense1") or []}
        clean_pool = [x for x in pool if x["id"] not in riv and not (sense & {gnorm(g) for g in x.get("sense1") or []})
                      and "loan" not in x["tags"]]
        opts = [w] + _choices(w, clean_pool, rnd)
        rnd.shuffle(opts)
        out.update({"cue": cue, "pos": w.get("pos"), "show_text": cue, "play": None,
                    "choices": [{"text": o["kana"]} for o in opts], "answer": opts.index(w)})
    elif fmt == "spot":  # the sentence is played; which of four meanings was in it? Wrong ones are in neither language
        s = w["sents"][0]
        en = _tokens(s["en"])
        clean_pool = [x for x in pool if not (_tokens(x["gloss"]) & en) and x["ja"] not in s["ja"] and x["show"] not in s["ja"]]
        opts = [w] + _choices(w, clean_pool, rnd)
        rnd.shuffle(opts)
        out.update({"play": s["ja"], "show_text": s["ja"], "sentence": s,
                    "choices": [{"text": o["gloss"]} for o in opts], "answer": opts.index(w)})
    elif fmt == "sentence":
        s = w["sents"][0]
        others = [x for x in words.values() if x["sents"] and x["id"] != w["id"] and x.get("probe", True)
                  and abs(x["sents"][0]["n"] - s["n"]) <= 4 and (x.get("rank") or 9999) <= max(s["hardest"], w["rank"] or 0) * 3]
        opts = [s["en"]] + [x["sents"][0]["en"] for x in rnd.sample(others, min(3, len(others)))]
        rnd.shuffle(opts)
        out.update({"play": s["ja"], "show_text": s["ja"], "sentence": s,
                    "choices": [{"text": o} for o in opts], "answer": opts.index(s["en"])})
    else:
        wrong = _choices(w, pool, rnd)
        opts = [w] + wrong
        rnd.shuffle(opts)
        out.update({"play": w["kana"] if skill == "hear" else None, "show_text": w["show"],
                    "choices": [{"text": o["gloss"]} for o in opts], "answer": opts.index(w)})
    if exp and w.get("rank"):  # the model's prediction, fixed in the brief before the session
        p = bands.p_known(w["rank"], *prior)
        out["pred_p"] = round(p + (1 - p) * out["chance"], 3)
        out["pred"] = picture.predict(d["_pdir"], [{"item": w["id"], "skill": skill, "p": out["pred_p"],
                                                     "cond": {"task": task_of(part), "dir": dir_of(part), "ctx": ctx},
                                                     "why": f"brief curve: edge {prior[0]:.0f}, slope {prior[1]}"}],
                                      session_id(d, b["id"]))[0]
    return out


def _cold(d, sess, item):
    """Cold: the first time this session asks the word (a word met minutes ago, in any part, is not)."""
    return not any(e["item"] == item and e.get("session") == sess for e in picture._rows(d["_pdir"], "evidence.jsonl"))


def answer(d):
    """One answered item -> evidence rows (and a follow-up row when there was one). Evidence is never edited."""
    d = open_(d)
    b = _brief(d, d["brief"])
    sess = session_id(d, b["id"])
    q = d["q"]  # the item as next_item gave it
    if q.get("kind") == "check":
        return _answer_check(d, b, sess)
    if q.get("kind") == "say":
        return _answer_say(d, b, sess, q)
    if q.get("kind") == "tell-meaning":
        return _answer_tell(d, b, sess, q)
    dk, right = bool(d.get("dk")), (not d.get("dk")) and int(d.get("choice", -1)) == int(q["answer"])
    part = b["parts"][int(d.get("part", 0))]
    cond = {"cold": _cold(d, sess, q["item"]), "task": "recognize", "dir": dir_of(part), "ctx": q["ctx"],
            "speed": "natural" if float(q["part"].get("rate", 1.0)) >= 0.95 else "slow",
            "fmt": fmt_of({"format": q["kind"]}), "voice": "browser" if d.get("voice") == "browser" else "voicevox"}
    if q["skill"] == "read":
        del cond["speed"], cond["voice"]
    replays = int(d.get("replays", 0) or 0)
    clean = {"ms": int(d["ms"]) if d.get("ms") is not None else None, "replays": replays, "chance": float(q["chance"]),
             "guessed": bool(d.get("guessed")), "dk": dk}
    meta = {}
    if q.get("word"):
        meta = {"gloss": q["word"]["gloss"], "reading": q["word"]["kana"], "rank": q["word"]["rank"], "band": q["word"]["band"]}
    note = q.get("why", "")
    if q["kind"] == "pairs":
        note = f"played {q['play']}, pair {q['key'].replace('|', ' / ')}" + (f", picked {q['choices'][int(d.get('choice'))]['text']}" if not dk and d.get("choice") is not None else "")
    rows = [{"item": q["item"], "skill": q["skill"], "result": "got" if right and not d.get("guessed") else "partial" if right else "missed",
             "cond": cond, "clean": clean, "trust": "high" if replays <= 1 else "medium", "source": "tool:probe",
             "session": sess, "note": note, "pred": q.get("pred"), "meta": meta, "part": int(d.get("part", 0))}]
    f = d.get("follow")
    if isinstance(f, dict) and q.get("word"):  # missed by ear; then shown written (with kana) and the same four meanings
        fdk = bool(f.get("dk"))
        fright = not fdk and f.get("text") == q["choices"][int(q["answer"])]["text"]
        rows.append({"item": q["item"], "skill": "read", "result": "got" if fright else "missed",
                     "cond": {"task": "recognize", "ctx": q["ctx"], "after": "missed-by-ear", "fmt": fmt_of({"format": q["kind"]})},
                     "clean": {"ms": int(f["ms"]) if f.get("ms") is not None else None, "chance": CHANCE, "dk": fdk},
                     "trust": "medium", "source": "tool:probe", "session": sess, "part": int(d.get("part", 0)),
                     "note": "after missing it by ear: written with kana, the same four meanings reshuffled", "meta": meta})
    tool = {**TOOL, "bank": bands.bank(d["_lang"])[1].get("built")}
    for r in rows:
        r["tool"] = tool
    ids = picture.add_evidence(d["_pdir"], rows)
    return {"ok": True, "ids": ids, "right": right}


MARKS = ("cold", "hint", "other", "close", "no")  # said it / said it after the hint / a different right word / part of it / not


def _answer_say(d, b, sess, q):
    """One recall item -> the cold try's row, and the hinted try's row when there was one. The page sends what the
    listener heard on each try, the judge's call (auto) and the learner's own (self), which wins: he heard himself."""
    part = b["parts"][int(d.get("part", 0))]
    s = d.get("say") or {}
    tries = [t for t in (s.get("tries") or []) if isinstance(t, dict)][:2]
    if "hinted" in s and not s["hinted"]:
        tries = tries[:1]  # no hint was given: only one try can count (a stray second one is the page's fault, not his)
    if "self" not in s and "auto" not in s:  # a blind part: the judge's call on what he confirmed he said
        v = tries[-1].get("verdict") if tries else None
        s = {**s, "auto": {"match": "hint" if len(tries) > 1 else "cold", "rival": "other", "close": "close"}.get(v, "no")}
        s["self"] = s["auto"]
    auto = s.get("auto") if s.get("auto") in MARKS else "no"
    mark = s.get("self") if s.get("self") in MARKS else auto
    fixed = any(t.get("fixed") for t in tries)
    hinted = len(tries) > 1 or bool(s.get("hinted"))
    typed = bool(tries and tries[0].get("typed"))
    skill = "write" if typed else "say"
    w = q["word"]
    meta = {"gloss": w["gloss"], "reading": w["kana"], "rank": w["rank"], "band": w["band"]}
    heard = lambda t: (t.get("ja") or t.get("en") or "(nothing)")[:60] if t else "(no try)"
    last_other = mark in ("other", "close")
    cold_res = "got" if mark == "cold" else ("partial" if last_other and not hinted else "missed")
    tool = {**TOOL, "bank": bands.bank(d["_lang"])[1].get("built")}
    base = {"item": q["item"], "skill": skill, "source": "tool:probe", "session": sess, "meta": meta, "tool": tool, "part": int(d.get("part", 0)),
            "trust": "high" if mark == auto and not fixed else "medium"}
    rows = [{**base, "result": cold_res, "pred": q.get("pred"),
             "cond": {"cold": _cold(d, sess, q["item"]), "task": "recall", "dir": "form", "ctx": "isolated", "fmt": "free"},
             "clean": {"ms": int(tries[0]["ms"]) if tries and tries[0].get("ms") is not None else None, "chance": 0.0,
                       "dk": bool(s.get("dk")) and not tries, "self_report": mark != auto or fixed, "x_auto": auto, "x_self": mark, "x_typed": typed,
                       "x_heard": heard(tries[0] if tries else None), "x_verdict": tries[0].get("verdict") if tries else ("dk" if s.get("dk") else None),
                       "x_rival": (tries[0].get("rival") or {}).get("show") if tries else None, "x_fixed": fixed},
             "note": f"cue: {w['gloss']} | heard: {heard(tries[0] if tries else None)} | judge {auto}, learner {mark}"}]
    if hinted:
        t = tries[1] if len(tries) > 1 else None
        rows.append({**base, "result": "got" if mark == "hint" else "partial" if last_other else "missed",
                     "cond": {"cold": False, "task": "recall", "dir": "form", "ctx": "isolated", "fmt": "free", "after": "missed-cold"},
                     "clean": {"ms": int(t["ms"]) if t and t.get("ms") is not None else None, "chance": 0.0, "dk": t is None,
                               "self_report": mark != auto, "x_auto": auto, "x_heard": heard(t)},
                     "note": f"after the hint {q.get('hint', '')} | heard: {heard(t)}"})
    ids = picture.add_evidence(d["_pdir"], rows)
    return {"ok": True, "ids": ids, "right": mark == "cold"}


def _answer_tell(d, b, sess, q):
    """Meaning recall: he heard the word and said (or typed) its meaning in English. One row; the judge's call on what he
    confirmed he said (he can type it when the listener got his English wrong)."""
    s = d.get("tell") or {}
    t = s.get("try") if isinstance(s.get("try"), dict) else None
    v = (t or {}).get("verdict") or ("dk" if s.get("dk") else "silent")
    w = q["word"]
    replays = int(d.get("replays", 0) or 0)
    row = {"item": q["item"], "skill": "hear", "source": "tool:probe", "session": sess, "part": int(d.get("part", 0)),
           "meta": {"gloss": w["gloss"], "reading": w["kana"], "rank": w["rank"], "band": w["band"]},
           "tool": {**TOOL, "bank": bands.bank(d["_lang"])[1].get("built")}, "pred": q.get("pred"),
           "result": "got" if v == "match" else "missed",
           "cond": {"cold": _cold(d, sess, q["item"]), "task": "recall", "dir": "meaning", "ctx": "isolated", "fmt": "free",
                    "speed": "natural" if float(q["part"].get("rate", 1.0)) >= 0.95 else "slow",
                    "voice": "browser" if d.get("voice") == "browser" else "voicevox"},
           "clean": {"ms": int(t["ms"]) if t and t.get("ms") is not None else None, "replays": replays, "chance": 0.0,
                     "dk": v == "dk", "self_report": bool(t and t.get("fixed")), "x_verdict": v,
                     "x_said": ((t or {}).get("en") or "")[:120], "x_typed": bool(t and t.get("typed")), "x_fixed": bool(t and t.get("fixed"))},
           # the English judge is generous and coarse: medium trust until a model reads the answers
           "trust": "medium", "note": f"heard {w['kana']} | said: {((t or {}).get('en') or '(nothing)')[:80]} | judge {v}"}
    ids = picture.add_evidence(d["_pdir"], [row])
    return {"ok": True, "ids": ids, "right": v == "match"}


def _say_summary(part, mine):
    """A recall part in plain counts: said at once, after the hint, another right word, part of it, not; the judge.
    A meaning-recall part: caught, not, didn't know; how often he fixed what the listener heard."""
    cold = [e for e in mine if e["cond"].get("task") == "recall" and not e["cond"].get("after")]
    if not cold:
        return None
    if part.get("format") == "tell-meaning":
        ms = sorted(e["clean"]["ms"] for e in cold if e["clean"].get("ms") is not None)
        return {"n": len(cold), "got": sum(e["result"] == "got" for e in cold), "dk": sum(1 for e in cold if e["clean"].get("dk")),
                "fixed": sum(1 for e in cold if e["clean"].get("x_fixed")), "typed": sum(1 for e in cold if e["clean"].get("x_typed")),
                "median_ms": ms[len(ms) // 2] if ms else None}
    marks = {}
    for e in cold:
        m = e["clean"].get("x_self", "no")
        marks[m] = marks.get(m, 0) + 1
    ms = sorted(e["clean"]["ms"] for e in cold if e["clean"].get("ms") is not None)
    return {"n": len(cold), **{k: marks.get(k, 0) for k in MARKS}, "dk": sum(1 for e in cold if e["clean"].get("dk")),
            "judge_agreed": sum(1 for e in cold if not e["clean"].get("self_report")), "median_ms": ms[len(ms) // 2] if ms else None,
            "typed": sum(1 for e in cold if e["clean"].get("x_typed"))}


def end(d):
    """The brief is done (or stopped): a result file, the curve per part, and the check against the brief's curve."""
    d = open_(d)
    b = _brief(d, d["brief"])
    sess = session_id(d, b["id"])
    ev = picture._rows(d["_pdir"], "evidence.jsonl")
    mine = [e for e in ev if e.get("session") == sess]
    words, _ = bands.bank(d["_lang"])
    parts = []
    for k, part in enumerate(b["parts"]):
        if part.get("format") == "pairs":
            ps = [e for e in mine if e["item"].startswith("s:")]
            by = {}
            for e in ps:
                by.setdefault(e["item"], []).append(e["score"])
            parts.append({"part": k, "format": "pairs", "n": len(ps),
                          "by_feature": {i[2:]: f"{sum(v):.0f}/{len(v)}" for i, v in by.items()}})
            continue
        mine_k = [e for e in mine if e.get("part", k) == k]  # this part's answers (rows from before 2026-12-13 carry no part)
        if part.get("format") == "say":  # a typed answer (skill write) is still recall of the word: count it in this part's curve
            mine_k = [{**e, "skill": "say", "cond": {**e["cond"], "dir": "form"}} if e["skill"] == "write" else e for e in mine_k]
        est = bands.estimate(mine_k, d["_lang"], skill_of(part), ctx_of(part), fmt=fmt_of(part), session=sess, task=task_of(part), dir=dir_of(part))
        allx = bands.estimate(ev, d["_lang"], skill_of(part), ctx_of(part), fmt=fmt_of(part), task=task_of(part), dir=dir_of(part))
        n = len(_main_rows(part, mine_k))
        parts.append({"part": k, "format": part.get("format", "word"), "skill": part.get("skill"), "n": n,
                      "edge": est["edge"], "edge_range": est["edge_range"], "slope": est["slope"],
                      "bands": [{"band": x["band"], "n": x["n"], "known": None if x["known"] is None else round(x["known"], 2)} for x in est["bands"]],
                      "off_curve": est["off_curve"],
                      "all": {"probes": allx["probes"], "edge": allx["edge"], "edge_range": allx["edge_range"]},
                      "loans": _loans(part, mine_k, words),
                      "paired": paired(d, b, k, mine, ev) if "same_as" in part else None,
                      "say": _say_summary(part, mine_k) if part.get("format") in ("say", "tell-meaning") else None})
    for k, part in enumerate(b["parts"]):
        parts[k]["expect"] = expect_check(part, parts[k], [e for e in mine if e.get("part", k) == k], words)
    chk = picture.check(d["_pdir"], sess)
    res = {"brief": b["id"], "session": sess, "finished": datetime.datetime.now().isoformat(timespec="seconds"),
           "stopped": bool(d.get("stopped")), "minutes": d.get("minutes"), "items": len(mine), "parts": parts,
           "review": review(mine, words), "compare": compare(b, parts), "ladder": ladder(b, mine, ev, words),
           "check": {"tested": chk["tested"], "brier": chk["brier"], "surprises": len(chk["surprises"])},
           "checks": checks_summary(_check_rows(d, sess)),
           "remark": str(d.get("remark") or "")[:2000]}
    json.dump(res, open(os.path.join(_dirs(d), f"{sess}.result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return {"ok": True, **res}


# ---------------------------------------------------------------- after the session

KANJI = re.compile(r"[\u4e00-\u9fff\u3005]")


def _skill_fits(part, e):
    """A row belongs to the part's skill; a recall part's typed answers are skill write (T on the page)."""
    skill = skill_of(part)
    return e["skill"] == skill or (skill == "say" and e["skill"] == "write")


def _main_rows(part, mine):
    skill, ctx, fmt = skill_of(part), ctx_of(part), fmt_of(part)
    return [e for e in mine if _skill_fits(part, e) and e["cond"].get("ctx") == ctx and e["cond"].get("fmt") == fmt
            and e["cond"].get("task", "recognize") == task_of(part) and picture.dir_of(e) == dir_of(part)
            and not e["cond"].get("after") and not e["item"].startswith("s:")]


def _loans(part, mine, words):
    rs = [e for e in _main_rows(part, mine) if "loan" in (words.get(e["item"]) or {}).get("tags", [])]
    return {"n": len(rs), "right": sum(1 for e in rs if e["score"] >= 0.75)} if rs else None


STEP_LABEL = {"say": "said from the English", "pick-word": "picked from the English", "tell-meaning": "meaning told from the sound"}


def _label(part):
    return STEP_LABEL.get(part.get("format")) or f"{part.get('format', 'word')} {skill_of(part)}"


def paired(d, b, k, mine, ev):
    """Part k asked the same words as its same_as source: each word against itself. -> counts and the words that differ."""
    part = b["parts"][k]
    src, src_sess = _source(d, b, part)
    sa = part["same_as"]
    src_k = int(sa.get("part", 0)) if isinstance(sa, dict) else int(sa)
    src_rows = [e for e in (mine if src_sess == session_id(d, b["id"]) else [e for e in ev if e.get("session") == src_sess]) if e.get("part", src_k) == src_k]
    right = lambda pt, rows: {e["item"]: e["score"] >= 0.75 for e in _main_rows(pt, rows)}
    a, z = right(src, src_rows), right(part, [e for e in mine if e.get("part", k) == k])
    both = [i for i in a if i in z]
    out = {"n": len(both), "both": sum(a[i] and z[i] for i in both), "neither": sum(not a[i] and not z[i] for i in both),
           "first_only": sum(a[i] and not z[i] for i in both), "second_only": sum(z[i] and not a[i] for i in both),
           "first": _label(src) + (f" ({src_sess})" if src_sess != session_id(d, b["id"]) else ""),
           "second": _label(part),
           "first_only_items": [i for i in both if a[i] and not z[i]], "second_only_items": [i for i in both if z[i] and not a[i]]}
    return out


def _verdict(exp, got, n, tol, min_n=5):
    if got is None or n < min_n:
        return "too few to say"
    if abs(got - exp) <= tol:
        return "as expected"
    return "higher than expected" if got > exp else "lower than expected"


def expect_check(part, measured, mine, words):
    """Every expectation in the part's brief against what happened: [{what, expected, got, n, verdict, why}]."""
    exp, why, out = part.get("expect") or {}, (part.get("expect") or {}).get("why") or {}, []
    if not exp:
        return out
    UNIT = {"edge": "rank", "slope": "slope", "median_ms": "ms", "tags": "delta", "script": "delta"}
    add = lambda what, key, e, g, n, v: out.append({"what": what, "key": key, "expected": e, "got": g, "n": n, "verdict": v,
                                                    "unit": UNIT.get(key.split(".")[0], "share"), "why": why.get(key) or why.get(key.split(".")[0], "")})
    if part.get("format") == "pairs":
        ps = [e for e in mine if e["item"].startswith("s:")]
        for f, e_p in (exp.get("features") or {}).items():
            rs = ps if f == "all" else [e for e in ps if e["item"] == "s:" + f]
            g = round(sum(e["score"] for e in rs) / len(rs), 2) if rs else None
            add(f"{f}: share right", "features." + f, e_p, g, len(rs), _verdict(e_p, g, len(rs), 0.15, 4))
        return out
    rows = _main_rows(part, mine)
    n = len(rows)
    if "edge" in exp and measured.get("edge") is not None:
        lo, hi = exp.get("edge_range") or (exp["edge"] / 1.6, exp["edge"] * 1.6)
        m, (mlo, mhi) = measured["edge"], measured["edge_range"]
        v = "too few to say" if n < 15 else "as expected" if lo <= m <= hi else "higher than expected" if m > hi else "lower than expected"
        add("edge: the rank where half the words are known", "edge", [exp["edge"], [round(lo), round(hi)]], [m, [mlo, mhi]], n, v)
    if "slope" in exp and measured.get("slope") is not None:
        add("slope: how sharply knowing falls off with rarity", "slope", exp["slope"], measured["slope"], n, _verdict(exp["slope"], measured["slope"], n, 0.8, 25))
    for bnd, e_p in (exp.get("bands") or {}).items():
        mb = next((x for x in measured.get("bands", []) if str(x["band"]) == str(bnd)), None)
        add(f"band {bnd}: share known", "bands." + str(bnd), e_p, mb and mb["known"], mb["n"] if mb else 0,
            _verdict(e_p, mb and mb["known"], mb["n"] if mb else 0, 0.2, 4))
    curve = lambda w: bands.p_known(w["rank"], measured["edge"], measured["slope"]) if w.get("rank") and measured.get("edge") else None

    def delta(sel):  # the words' scores minus what the measured curve says at their ranks (luck included)
        ds = []
        for e in rows:
            w = words.get(e["item"])
            if w and sel(w) and curve(w) is not None:
                p = curve(w)
                ds.append(e["score"] - (p + (1 - p) * CHANCE))
        return (round(sum(ds) / len(ds), 2) if ds else None), len(ds)
    for tag, e_d in (exp.get("tags") or {}).items():
        g, k = delta(lambda w: tag in w["tags"])
        add(f"'{tag}' words against the curve", "tags." + tag, e_d, g, k, _verdict(e_d, g, k, 0.15, 4))
    for scr, e_d in (exp.get("script") or {}).items():
        g, k = delta(lambda w: bool(KANJI.search(w["show"])) == (scr == "kanji"))
        add(f"{scr} words against the curve", "script." + scr, e_d, g, k, _verdict(e_d, g, k, 0.15, 6))
    pr = measured.get("paired")
    for key, e_p in (exp.get("paired") or {}).items():
        g = round(pr[key] / pr["n"], 2) if pr and pr["n"] else None
        sa = part["same_as"]
        label = {"first_only": f"right in {sa['session'] if isinstance(sa, dict) else 'part ' + str(int(sa) + 1)} only", "second_only": "right in this part only",
                 "both": "right both times", "neither": "missed both times"}.get(key, key)
        add(f"same words: {label}", "paired." + key, e_p, g, pr["n"] if pr else 0, _verdict(e_p, g, pr["n"] if pr else 0, 0.12, 10))
    if "follow_known" in exp:
        fs = [e for e in mine if e["cond"].get("after") == "missed-by-ear" and e["skill"] == "read" and e["cond"].get("ctx") == ctx_of(part)]
        g = round(sum(e["score"] for e in fs) / len(fs), 2) if fs else None
        add("missed by ear, then recognised in writing", "follow_known", exp["follow_known"], g, len(fs), _verdict(exp["follow_known"], g, len(fs), 0.15))
    rate = lambda f: (round(sum(1 for e in rows if f(e)) / n, 2) if n else None)
    if "got_rate" in exp:
        add("share right at the first try", "got_rate", exp["got_rate"], rate(lambda e: e["score"] >= 0.75), n, _verdict(exp["got_rate"], rate(lambda e: e["score"] >= 0.75), n, 0.12, 10))
    if "hint_gain" in exp:
        hs = [e for e in mine if e["cond"].get("after") == "missed-cold" and _skill_fits(part, e)]
        g = round(sum(1 for e in hs if e["score"] >= 0.75) / len(hs), 2) if hs else None
        add("missed at first, then said after the hint", "hint_gain", exp["hint_gain"], g, len(hs), _verdict(exp["hint_gain"], g, len(hs), 0.15, 8))
    for key, what, f in (("dk_rate", "share answered 'don't know'", lambda e: e["clean"].get("dk")),
                         ("wrong_rate", "share answered wrong (not 'don't know')", lambda e: e["result"] == "missed" and not e["clean"].get("dk")),
                         ("replay_rate", "share heard more than once", lambda e: (e["clean"].get("replays") or 0) > 0)):
        if key in exp:
            add(what, key, exp[key], rate(f), n, _verdict(exp[key], rate(f), n, 0.1, 10))
    if "median_ms" in exp:
        ms = sorted(e["clean"]["ms"] for e in rows if e["clean"].get("ms") is not None)
        g = ms[len(ms) // 2] if ms else None
        v = "too few to say" if len(ms) < 10 else "as expected" if abs(g - exp["median_ms"]) <= 0.4 * exp["median_ms"] else \
            "slower than expected" if g > exp["median_ms"] else "faster than expected"
        add("median time to answer (ms, from when the choices showed)" if part.get("format") != "say" else "median time to start saying it (ms, from when the meaning showed)",
            "median_ms", exp["median_ms"], g, len(ms), v)
    return out


def compare(b, parts):
    """The brief's cross-part expectations: {"what", "parts": [a, b], "ratio": edge a / edge b, "why"}. As expected when
    the measured ratio is within x1.5 of it either way; each edge needs 15 answers."""
    out = []
    for c in b.get("compare") or []:
        a, z = (parts[i] if i < len(parts) else {} for i in c["parts"])
        ok = all(p.get("edge") and p.get("n", 0) >= 15 for p in (a, z))
        got = round(a["edge"] / z["edge"], 2) if ok else None
        v = "too few to say" if not ok else "as expected" if 1 / 1.5 <= got / c["ratio"] <= 1.5 else \
            "higher than expected" if got > c["ratio"] else "lower than expected"
        out.append({"what": c["what"], "expected": c["ratio"], "got": got, "verdict": v, "why": c.get("why", "")})
    return out


def ladder(b, mine, ev, words):
    """The brief's "ladder": steps easiest to hardest, each {name, skill, task, dir, fmt}. For every word this session
    asked, each step's latest answer from ANY session (meaning recognition may come from an earlier map), then its
    level: the hardest step passed. Consistent: every easier step passed too (the order the steps are known to
    follow). A rival said at form recall (another word with that meaning) is kept apart: it is not a miss."""
    spec = b.get("ladder")
    if not spec:
        return None
    steps = spec["steps"]
    asked = list(dict.fromkeys(e["item"] for e in mine if e["item"].startswith("w:")))
    fits = lambda st, e: ((e["skill"] == st["skill"] or (st["skill"] == "say" and e["skill"] == "write"))
                          and e["cond"].get("task", "recognize") == st["task"] and picture.dir_of(e) == st["dir"]
                          and (not st.get("fmt") or e["cond"].get("fmt") == st["fmt"]) and e["cond"].get("ctx", "isolated") == "isolated"
                          and not e["cond"].get("after"))
    latest = {}
    for e in ev:  # evidence is in time order: the last one wins
        if e["item"] in asked:
            for i, st in enumerate(steps):
                if fits(st, e):
                    latest[(e["item"], i)] = e
    out_words, levels, consistent, rivals = [], collections.Counter(), 0, []
    for it in asked:
        res = []
        for i in range(len(steps)):
            e = latest.get((it, i))
            r = None if not e else "rival" if e["clean"].get("x_verdict") == "rival" else ("pass" if e["score"] >= 0.75 else "fail")
            res.append(r)
            if r == "rival":
                rivals.append({"item": it, "said": e["clean"].get("x_rival") or e["clean"].get("x_heard")})
        if any(r is None for r in res):
            out_words.append({"item": it, "steps": res, "level": None})
            continue
        passed = [i for i, r in enumerate(res) if r == "pass"]
        lvl = max(passed) + 1 if passed else 0
        ok = all(r == "pass" for r in res[:lvl]) and all(r != "pass" for r in res[lvl:])
        consistent += ok
        levels[lvl] += 1
        out_words.append({"item": it, "steps": res, "level": lvl, "consistent": ok})
    full = [w for w in out_words if w["level"] is not None]
    rate = lambda i: (round(sum(w["steps"][i] == "pass" for w in full) / len(full), 2) if full else None)
    show = lambda i: (words.get(i) or {}).get("show", i)
    res = {"steps": [st["name"] for st in steps], "n": len(full), "missing_a_step": len(out_words) - len(full),
           "levels": {str(k): levels.get(k, 0) for k in range(len(steps) + 1)},
           "pass_rate": [rate(i) for i in range(len(steps))], "consistent": round(consistent / len(full), 2) if full else None,
           "words": out_words,
           # the step just above where a word stands is the one to train next: these lists name the words per step
           "next": {steps[i]["name"]: [show(w["item"]) for w in full if w["level"] == i] for i in range(len(steps))},
           "out_of_order": [show(w["item"]) for w in full if not w["consistent"]],
           "rivals": [{"word": show(r["item"]), "said": r["said"]} for r in rivals]}
    exp, why = spec.get("expect") or {}, (spec.get("expect") or {}).get("why") or {}
    chk = []
    for i, e_p in enumerate(exp.get("pass_rate") or []):
        if i < len(steps) and e_p is not None:
            chk.append({"what": f"{steps[i]['name']}: share passed", "key": f"pass_rate.{i}", "expected": e_p, "got": res["pass_rate"][i],
                        "n": len(full), "verdict": _verdict(e_p, res["pass_rate"][i], len(full), 0.12, 10), "unit": "share",
                        "why": why.get(steps[i]["name"], "")})
    if "consistent" in exp:
        chk.append({"what": "words whose steps fall in the known order", "key": "consistent", "expected": exp["consistent"],
                    "got": res["consistent"], "n": len(full), "verdict": _verdict(exp["consistent"], res["consistent"], len(full), 0.1, 10),
                    "unit": "share", "why": why.get("consistent", "")})
    # groups (map 5: verbs / compounds / other nouns, rank-matched): each step's pass rate within a group, over every
    # word of it that has that step answered (a word missing a step still counts for the steps it has)
    if spec.get("groups"):
        by = {w["item"]: w for w in out_words}
        res["groups"] = {}
        for g, ids in spec["groups"].items():
            ws = [by[i] for i in ids if i in by]
            pr = []
            for i in range(len(steps)):
                r = [w["steps"][i] for w in ws if w["steps"][i] is not None]
                pr.append(round(sum(x == "pass" for x in r) / len(r), 2) if r else None)
            res["groups"][g] = {"n": len(ws), "pass_rate": pr,
                                "levels": dict(collections.Counter(str(w["level"]) for w in ws if w["level"] is not None))}
            for i, e_p in enumerate((exp.get("groups") or {}).get(g) or []):
                if i < len(steps) and e_p is not None:
                    n_i = sum(1 for w in ws if w["steps"][i] is not None)
                    chk.append({"what": f"{g}: {steps[i]['name']}", "key": f"groups.{g}.{i}", "expected": e_p, "got": pr[i], "n": n_i,
                                "verdict": _verdict(e_p, pr[i], n_i, 0.15, 8), "unit": "share", "why": why.get(g, "")})
    res["expect"] = chk
    return res


def review(mine, words):
    """What the learner missed, called a guess or didn't know, to look through afterwards: each with the step it was
    asked at ("where") and, for a recall, what he said."""
    out, seen = [], set()
    hinted = {(e["item"], e.get("part")) for e in mine if e["cond"].get("after") == "missed-cold" and e["result"] == "got"}
    for e in mine:
        c, cl = e["cond"], e["clean"]
        task, dr = c.get("task", "recognize"), picture.dir_of(e)
        key = (e["item"], task, dr, e["skill"] if task == "recognize" and dr == "meaning" else "")
        if e["result"] == "got" or c.get("after") or key in seen:
            continue
        seen.add(key)
        if e["item"].startswith("s:"):
            out.append({"kind": "pair", "feature": e["item"][2:], "note": e.get("note", "")})
            continue
        w = words.get(e["item"])
        if not w:
            continue
        s = w["sents"][0] if c.get("ctx") == "sentence" and w["sents"] else None
        v = cl.get("x_verdict")
        if dr == "form" and task == "recall":
            where = "said from the English"
            how = ("said after the hint" if (e["item"], e.get("part")) in hinted else
                   "didn't know" if cl.get("dk") or v == "dk" else
                   f"another word with that meaning: {cl.get('x_rival') or cl.get('x_heard')}" if v == "rival" or cl.get("x_self") == "other" else
                   f"close: {cl.get('x_heard')}" if v == "close" or cl.get("x_self") == "close" else
                   "nothing heard" if v == "silent" else f"said: {cl.get('x_heard')}" if v == "other" else "not said")
        elif dr == "form":
            where, how = "picked from the English", "don't know" if cl.get("dk") else "missed"
        elif task == "recall":
            where, how = "meaning from the sound", ("didn't know" if cl.get("dk") or v == "dk" else f"you said: {cl.get('x_said') or '(nothing)'}")
        else:
            where = "read" if e["skill"] == "read" else "by ear"
            how = "don't know" if cl.get("dk") else "a guess" if e["result"] == "partial" else "missed"
        out.append({"kind": "sentence" if s else "word", "skill": "say" if (dr == "form" and task == "recall") else e["skill"],
                    "where": where, "show": w["show"], "kana": w["kana"], "gloss": w.get("cue") or w["gloss"] if dr == "form" else w["gloss"],
                    "play": s["ja"] if s else w["kana"], "sentence": s and {"ja": s["ja"], "en": s["en"]}, "how": how})
    return out
