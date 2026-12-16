"""The picture: what the model knows about what a learner knows (CORE.md).

Evidence comes in, from a chat or a tool. The model keeps estimates and patterns, predicts before a session, and checks
the predictions against what happened. General: nothing about any learner or language is in here. The how-to for the
model is PICTURE.md.

Files, per learner and language, in data/learners/<learner>/<lang>/picture/:
  evidence.jsonl     every observation, appended, never edited
  predictions.jsonl  what the model expected, before it happened
  estimates.jsonl    every estimate the model set, appended (the history: progress is read from it)
  items.json         the current estimate per item and skill (rebuilt from the same writes)
  patterns.json      the model's guesses above single items, each with its test
"""
import argparse, collections, datetime, json, os, random, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCHEMA = 1   # on every row; a row is read for what this number meant when it was written (PICTURE.md, "Rows")
SKILLS = ("read", "hear", "say", "write")
TASKS = ("recognize", "recall")   # pick from choices / produce it unaided
# DIRECTION, the other axis: what the learner supplies. "meaning": the language is given, the meaning is asked (heard
# or read, what does it mean?). "form": the meaning is given, the language is asked (what's the word?). Crossed with
# the task, four steps (Laufer & Goldstein 2004), easiest to hardest: meaning recognition, meaning recall, form
# recognition, form recall. Conversation runs on the last. A row without cond.dir is "meaning", except skill say /
# write with task recall (the learner produced the language): "form".
DIRS = ("meaning", "form")
RESULTS = {"got": 1.0, "partial": 0.5, "missed": 0.0}
TRUST = ("high", "medium", "low")
STATUS = ("open", "holds", "fails", "retired")
# The fixed vocabulary of conditions and cleanliness. Anything else is refused, so two tools can't name one thing two
# ways. A key starting x_ is an experiment: allowed, never counted by the core's own reports.
COND = {"cold": (True, False), "task": TASKS, "dir": DIRS, "ctx": ("isolated", "sentence", "story", "talk", "chat"),
        "speed": ("slow", "natural"), "fmt": ("choice", "spot", "pair", "self-check", "self-rating", "free", "say-back", "dictation"),
        "voice": ("voicevox", "browser", "recording", "human"), "after": ("missed-by-ear", "missed-cold")}
CLEAN = {"ms": int, "replays": int, "chance": float, "guessed": bool, "dk": bool, "self_report": bool}


def facet(skill, task, dir="meaning"):
    """skill.task (hear.recognize), and .form for the form direction (read.recognize.form, say.recall.form)."""
    return f"{skill}.{task}" + ("" if dir == "meaning" else "." + dir)


def dir_of(row):
    c = row.get("cond") or {}
    if c.get("dir"):
        return c["dir"]
    return "form" if row.get("skill") in ("say", "write") and c.get("task") == "recall" else "meaning"


def _check_item(iid):
    if ":" not in iid:
        raise ValueError(f"item id must be kind:form, got {iid!r}")
    if iid.startswith("w:") and not iid.endswith("]"):
        raise ValueError(f"a word's id carries its reading, w:form[kana]: got {iid!r}")


def _check(cond, clean, need_task=True):
    for k, v in (cond or {}).items():
        if k.startswith("x_"):
            continue
        if k not in COND:
            raise ValueError(f"unknown condition {k!r}: one of {list(COND)}, or x_ for an experiment")
        if v not in COND[k]:
            raise ValueError(f"condition {k}={v!r}: one of {list(COND[k])}")
    if need_task and "task" not in (cond or {}):
        raise ValueError("every row says its task: cond.task = recognize or recall")
    for k, v in (clean or {}).items():
        if k.startswith("x_") or v is None:
            continue
        if k not in CLEAN:
            raise ValueError(f"unknown clean field {k!r}: one of {list(CLEAN)}")
        if CLEAN[k] is float and not (isinstance(v, (int, float)) and 0 <= v <= 1):
            raise ValueError(f"clean.{k} must be 0-1")
        if CLEAN[k] is int and not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
            raise ValueError(f"clean.{k} must be a whole number")
        if CLEAN[k] is bool and not isinstance(v, bool):
            raise ValueError(f"clean.{k} must be true or false")


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def new_id(prefix, k=0):
    return f"{prefix}{datetime.datetime.now():%y%m%d%H%M%S}{k:02d}{random.randrange(256):02x}"


def pdir(learner=None, lang=None, dry=False):
    """dry: a separate picture.dry folder, for trying things without touching the learner's picture."""
    if not (learner and lang):
        try:
            cfg = json.load(open(os.path.join(ROOT, "data", "learner.json"), encoding="utf-8-sig"))
        except (OSError, ValueError):
            cfg = {}
        learner, lang = learner or cfg.get("user"), lang or cfg.get("lang")
    if not (learner and lang):
        raise SystemExit("no learner: pass --learner and --lang")
    d = os.path.join(ROOT, "data", "learners", learner, lang, "picture.dry" if dry else "picture")
    os.makedirs(d, exist_ok=True)
    return d


def _rows(d, name, raw=False):
    """A file's rows. Evidence: a row another row `corrects` is left out, and the correction stands in its place
    (correct_evidence); raw=True gives every line as written."""
    try:
        with open(os.path.join(d, name), encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
    except FileNotFoundError:
        return []
    if raw or name != "evidence.jsonl":
        return rows
    gone = {r["corrects"] for r in rows if r.get("corrects")}
    return [r for r in rows if r.get("id") not in gone and not r.get("void")]


def _append(d, name, rows):
    with open(os.path.join(d, name), "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load(d, name, default):
    try:
        return json.load(open(os.path.join(d, name), encoding="utf-8"))
    except FileNotFoundError:
        return default


def _save(d, name, data):
    p = os.path.join(d, name)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


def _item(items, iid, meta=None):
    _check_item(iid)
    it = items.setdefault(iid, {"v": SCHEMA, "kind": iid.split(":", 1)[0], "form": iid.split(":", 1)[-1],
                                "meta": {}, "weight": None, "skills": {}, "notes": []})
    for k, v in (meta or {}).items():
        if v not in (None, ""):
            it["meta"][k] = v
    return it


def _p(x, name):
    x = float(x)
    if not 0 <= x <= 1:
        raise ValueError(f"{name} must be 0-1, got {x}")
    return x


# ---------------------------------------------------------------- writing

def add_evidence(d, rows, source=None):
    """One row per item and skill observed. Needs item, skill, and result (got / partial / missed) or score (0-1)."""
    items, out, ids = _load(d, "items.json", {}), [], []
    for k, r in enumerate(rows):
        if not r.get("item") or not r.get("skill"):
            raise ValueError(f"row {k}: needs item and skill: {r}")
        if r.get("score") is None and r.get("result") not in RESULTS:
            raise ValueError(f"row {k}: result must be one of {list(RESULTS)}, or give a score 0-1: {r}")
        if r.get("trust", "medium") not in TRUST:
            raise ValueError(f"row {k}: trust must be one of {TRUST}")
        if r["skill"] not in SKILLS:
            raise ValueError(f"row {k}: skill must be one of {SKILLS}")
        _check_item(r["item"])
        _check(r.get("cond"), r.get("clean"))
        e = {"id": new_id("e", k), "v": SCHEMA, "at": r.get("at") or now(), "source": r.get("source") or source or "chat",
             "session": r.get("session"), "item": r["item"], "skill": r["skill"],
             "result": r.get("result"), "score": _p(r["score"] if r.get("score") is not None else RESULTS[r["result"]], "score"),
             "cond": r.get("cond") or {}, "clean": r.get("clean") or {}, "trust": r.get("trust", "medium"),
             "note": r.get("note", ""), "pred": r.get("pred")}
        if r.get("part") is not None:  # which part of a probe session asked it (two parts can share skill and format)
            e["part"] = int(r["part"])
        if r.get("tool"):  # which version of the tool asked it (PICTURE.md, "Rows"): a change in the ruler, not the learner
            e["tool"] = r["tool"]
        if e["result"] is None:
            e["result"] = "got" if e["score"] >= 0.75 else "missed" if e["score"] <= 0.25 else "partial"
        _item(items, r["item"], r.get("meta"))
        out.append(e)
        ids.append(e["id"])
    _append(d, "evidence.jsonl", out)
    _save(d, "items.json", items)
    return ids


BASES = ("words", "data", "undo")


def _check_basis(basis):
    """What settles a correction. words: the learner's own words, quoted. data: rows, recordings or checks that show it
    (refs). undo: an earlier correction was wrong (refs = its id). A guess about what the learner meant, felt or did
    settles nothing, so there is no kind for it: ask them, or leave the row as it is."""
    if not isinstance(basis, dict) or basis.get("kind") not in BASES:
        raise ValueError(f"a correction needs a basis: kind one of {BASES} (an inference is not a basis)")
    if basis["kind"] == "words" and not str(basis.get("quote") or "").strip():
        raise ValueError("basis words: quote the learner's words that settle it")
    if basis["kind"] in ("data", "undo") and not basis.get("refs"):
        raise ValueError(f"basis {basis['kind']}: refs to what shows it")
    return {k: basis[k] for k in ("kind", "quote", "refs") if basis.get(k)}


def correct_evidence(d, eid, why, by, basis=None, **changes):
    """Evidence is never edited: a wrong row (a judge's mistake, a bad item) gets a new row that names it in `corrects`,
    says why, and stands in its place when the picture is read. basis: what settles it (see _check_basis). changes:
    result, score, trust, and clean keys (merged); void=True drops the row with nothing in its place. Returns the new
    row's id."""
    old = next((r for r in _rows(d, "evidence.jsonl", raw=True) if r.get("id") == eid), None)
    if old is None:
        raise ValueError(f"no evidence row {eid}")
    if not why or not by:
        raise ValueError("a correction needs why and by")
    basis = _check_basis(basis)
    new = {**old, "id": new_id("e"), "corrects": eid, "corrected": {"at": now(), "why": why, "by": by, "basis": basis}}
    if changes.pop("void", False):
        new["void"] = True
    if "clean" in changes:
        new["clean"] = {**old.get("clean", {}), **changes.pop("clean")}
    for k, v in changes.items():
        if k not in ("result", "score", "trust", "note"):
            raise ValueError(f"a correction can't change {k}")
        new[k] = v
    if "result" in changes and "score" not in changes:
        new["score"] = RESULTS[new["result"]]
    if new.get("trust") not in TRUST or new.get("result") not in RESULTS:
        raise ValueError("bad trust or result")
    _check(new.get("cond"), new.get("clean"))
    _append(d, "evidence.jsonl", [new])
    return new["id"]


def predict(d, rows, session=None):
    """Before a session: for each item and skill it will touch, p = the chance the learner gets it, as it will be asked."""
    out = []
    for k, r in enumerate(rows):
        if r["skill"] not in SKILLS:
            raise ValueError(f"prediction {k}: skill must be one of {SKILLS}")
        _check_item(r["item"])
        _check(r.get("cond"), None)
        out.append({"id": new_id("p", k), "v": SCHEMA, "at": now(), "session": r.get("session") or session, "item": r["item"],
                     "skill": r["skill"], "p": _p(r["p"], "p"), "cond": r.get("cond") or {}, "why": r.get("why", "")})
        if not out[-1]["session"]:
            raise ValueError("a prediction needs a session, so it can be checked")
    _append(d, "predictions.jsonl", out)
    return [o["id"] for o in out]


def set_estimate(d, item, skill, task, p, sure, why, evidence=(), meta=None, dir="meaning"):
    """The model's judgment for one facet (skill.task, e.g. hear.recognize): p = the chance the learner gets it cold,
    in context; sure = how much the model trusts that p."""
    if skill not in SKILLS or task not in TASKS or dir not in DIRS:
        raise ValueError(f"skill one of {SKILLS}, task one of {TASKS}, dir one of {DIRS}")
    items = _load(d, "items.json", {})
    it = _item(items, item, meta)
    row = {"v": SCHEMA, "at": now(), "item": item, "skill": skill, "task": task, "dir": dir, "facet": facet(skill, task, dir),
           "p": _p(p, "p"), "sure": _p(sure, "sure"), "why": why, "evidence": list(evidence)}
    it["skills"][row["facet"]] = {k: row[k] for k in ("p", "sure", "why", "at", "evidence")}
    _append(d, "estimates.jsonl", [row])
    _save(d, "items.json", items)
    return row


def set_item(d, item, weight=None, note=None, meta=None):
    items = _load(d, "items.json", {})
    it = _item(items, item, meta)
    if weight is not None:
        it["weight"] = _p(weight, "weight")
    if note:
        it["notes"].append({"at": now(), "text": note})
    _save(d, "items.json", items)
    return it


def pattern_add(d, text, test, evidence=()):
    pats = _load(d, "patterns.json", [])
    p = {"id": f"P{len(pats) + 1}", "v": SCHEMA, "at": now(), "text": text, "test": test, "status": "open",
         "evidence": list(evidence), "log": []}
    pats.append(p)
    _save(d, "patterns.json", pats)
    return p


def pattern_set(d, pid, status=None, note=None, evidence=(), test=None):
    pats = _load(d, "patterns.json", [])
    p = next((x for x in pats if x["id"] == pid), None)
    if not p:
        raise ValueError(f"no pattern {pid}")
    if status:
        if status not in STATUS:
            raise ValueError(f"status must be one of {STATUS}")
        p["status"] = status
    if test:
        p["test"] = test
    p["evidence"] += [e for e in evidence if e not in p["evidence"]]
    p["log"].append({"at": now(), "status": p["status"], "note": note or ""})
    _save(d, "patterns.json", pats)
    return p


# ---------------------------------------------------------------- reading

def facet_of(row):
    """An evidence or prediction row's facet: its skill and its task (hear.recognize, read.recall)."""
    return facet(row["skill"], (row.get("cond") or {}).get("task", "recognize"), dir_of(row))


def last_seen(d):
    seen = {}
    for e in _rows(d, "evidence.jsonl"):
        k = (e["item"], facet_of(e))
        seen[k] = max(seen.get(k, ""), e["at"])
    return seen


def check(d, session):
    """Predictions against what happened, matched on item and facet. Brier: 0 = perfect, 0.25 = no better than
    saying 0.5 every time."""
    preds = [p for p in _rows(d, "predictions.jsonl") if p["session"] == session]
    ev = [e for e in _rows(d, "evidence.jsonl") if e.get("session") == session]
    got = {}
    for e in ev:
        got.setdefault((e["item"], facet_of(e)), []).append(e)
    rows, untested = [], []
    for p in preds:
        es = got.get((p["item"], facet_of(p)))
        if not es:
            untested.append(p)
            continue
        o = sum(e["score"] for e in es) / len(es)
        rows.append({"item": p["item"], "facet": facet_of(p), "p": p["p"], "outcome": round(o, 2),
                     "err": round(o - p["p"], 2), "why": p["why"], "evidence": [e["id"] for e in es]})
    keys = {(p["item"], facet_of(p)) for p in preds}
    unpredicted = [e for e in ev if (e["item"], facet_of(e)) not in keys]
    brier = round(sum((r["p"] - r["outcome"]) ** 2 for r in rows) / len(rows), 3) if rows else None
    return {"session": session, "predicted": len(preds), "tested": len(rows), "brier": brier,
            "surprises": sorted([r for r in rows if abs(r["err"]) >= 0.5], key=lambda r: -abs(r["err"])),
            "rows": rows, "untested": untested, "unpredicted": unpredicted}


def calibration(d):
    """Brier per session, oldest first: is the picture getting sharper?"""
    sessions = []
    for p in _rows(d, "predictions.jsonl"):
        if p["session"] not in sessions:
            sessions.append(p["session"])
    return [(s, c["brier"], c["tested"], len(c["surprises"])) for s in sessions for c in [check(d, s)] if c["tested"]]


def nxt(d, n=12, stale_days=14):
    """Where to probe (the picture is unsure) and where to work (the edge: the learner gets it some of the time)."""
    items, seen = _load(d, "items.json", {}), last_seen(d)
    cut = (datetime.datetime.now() - datetime.timedelta(days=stale_days)).isoformat()
    probe, work = [], []
    for iid, it in items.items():
        w = it.get("weight") if it.get("weight") is not None else 0.5
        for fc, est in it["skills"].items():
            last = seen.get((iid, fc), "")
            if est["sure"] < 0.5 or last < cut:
                probe.append((w * (1 - est["sure"]) + (0.2 if last < cut else 0), iid, fc, est, last))
            elif 0.25 <= est["p"] <= 0.8:
                work.append((w * (1 - abs(est["p"] - 0.55)), iid, fc, est, last))
        for fc in {f for (i, f) in seen if i == iid} - set(it["skills"]):
            probe.append((w + 0.3, iid, fc, None, seen[(iid, fc)]))  # evidence, but no estimate yet
        if not it["skills"] and not any(i == iid for (i, f) in seen):
            probe.append((w, iid, "?", None, ""))
    probe.sort(key=lambda x: -x[0])
    work.sort(key=lambda x: -x[0])
    pats = [p for p in _load(d, "patterns.json", []) if p["status"] == "open"]
    return probe[:n], work[:n], pats


def progress(d, since):
    """Each item and facet whose estimate moved since a date: the estimate then, and now."""
    first, last = {}, {}
    for r in _rows(d, "estimates.jsonl"):
        k = (r["item"], r["facet"])
        if r["at"] < since:
            first[k] = r
        last[k] = r
    out = []
    for k, r in last.items():
        a = first.get(k)
        if r["at"] >= since and (a is None or abs(a["p"] - r["p"]) >= 0.1):
            out.append({"item": k[0], "facet": k[1], "was": a["p"] if a else None, "now": r["p"], "why": r["why"]})
    return sorted(out, key=lambda x: -((x["now"] - (x["was"] if x["was"] is not None else 0))))


def summary(d):
    items, ev = _load(d, "items.json", {}), _rows(d, "evidence.jsonl")
    by = {}
    for it in items.values():
        for fc, est in it["skills"].items():
            b = by.setdefault(fc, {"n": 0, "solid": 0, "edge": 0, "far": 0, "unsure": 0})
            b["n"] += 1
            b["unsure"] += est["sure"] < 0.5
            b["solid" if est["p"] > 0.8 else "edge" if est["p"] >= 0.25 else "far"] += 1
    return {"items": len(items), "evidence": len(ev), "estimates_by_facet": by,
            "evidence_by_facet": dict(collections.Counter(facet_of(e) for e in ev)),
            "no_estimate": sum(1 for it in items.values() if not it["skills"]),
            "patterns_open": sum(1 for p in _load(d, "patterns.json", []) if p["status"] == "open")}


# ---------------------------------------------------------------- command line

def _f(x):
    return f"{x:.2f}" if isinstance(x, float) else "-" if x is None else str(x)


def _file_rows(path):
    data = json.load(open(path, encoding="utf-8-sig"))
    return data if isinstance(data, list) else [data]


def main(argv=None):
    ap = argparse.ArgumentParser(description="The picture (see PICTURE.md)")
    ap.add_argument("--learner"), ap.add_argument("--lang"), ap.add_argument("--json", action="store_true")
    ap.add_argument("--dry", action="store_true", help="the dry picture (picture.dry), for trying things")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="record evidence")
    a.add_argument("item", nargs="?"), a.add_argument("skill", nargs="?"), a.add_argument("result", nargs="?")
    a.add_argument("--file"), a.add_argument("--source"), a.add_argument("--session"), a.add_argument("--score", type=float)
    a.add_argument("--cold", action="store_true"), a.add_argument("--hinted", action="store_true")
    a.add_argument("--task", choices=TASKS, help="required: recognize (pick / confirm the meaning) or recall (produce it)")
    a.add_argument("--ctx", choices=COND["ctx"]), a.add_argument("--speed", choices=COND["speed"])
    a.add_argument("--fmt", choices=COND["fmt"]), a.add_argument("--voice", choices=COND["voice"])
    a.add_argument("--guessed", action="store_true"), a.add_argument("--ms", type=int)
    a.add_argument("--self-report", action="store_true", help="the learner's own say-so: trust low unless --trust says otherwise")
    a.add_argument("--trust", default="medium"), a.add_argument("--note", default=""), a.add_argument("--pred")
    a.add_argument("--gloss"), a.add_argument("--reading")
    p = sub.add_parser("predict", help="before a session")
    p.add_argument("item", nargs="?"), p.add_argument("skill", nargs="?"), p.add_argument("p", nargs="?", type=float)
    p.add_argument("--task", choices=TASKS), p.add_argument("--ctx", choices=COND["ctx"])
    p.add_argument("--session"), p.add_argument("--why", default=""), p.add_argument("--file")
    s = sub.add_parser("set", help="set an estimate")
    s.add_argument("item"), s.add_argument("skill", choices=SKILLS), s.add_argument("task", choices=TASKS), s.add_argument("p", type=float)
    s.add_argument("--sure", type=float, required=True), s.add_argument("--why", required=True), s.add_argument("--ev", default="")
    s.add_argument("--gloss"), s.add_argument("--reading")
    i = sub.add_parser("item", help="weight, note, gloss, reading")
    i.add_argument("item"), i.add_argument("--weight", type=float), i.add_argument("--note")
    i.add_argument("--gloss"), i.add_argument("--reading")
    pa = sub.add_parser("pattern", help="add / set / list")
    pa.add_argument("op", choices=["add", "set", "list"]), pa.add_argument("arg", nargs="?")
    pa.add_argument("--test"), pa.add_argument("--status"), pa.add_argument("--note"), pa.add_argument("--ev", default="")
    c = sub.add_parser("check", help="predictions against what happened"); c.add_argument("session", nargs="?")
    sh = sub.add_parser("show", help="an item, or the whole picture in short"); sh.add_argument("item", nargs="?")
    nx = sub.add_parser("next", help="where to probe, where to work"); nx.add_argument("--n", type=int, default=12)
    pr = sub.add_parser("progress", help="what moved since a date"); pr.add_argument("since")
    A = ap.parse_args(argv)
    d = pdir(A.learner, A.lang, A.dry)
    ev = lambda s: [x for x in s.split(",") if x]
    meta = lambda: {"gloss": getattr(A, "gloss", None), "reading": getattr(A, "reading", None)}
    out = None

    if A.cmd == "add":
        if A.file:
            rows = _file_rows(A.file)
        else:
            if not (A.item and A.skill and (A.result or A.score is not None)):
                raise SystemExit("add ITEM SKILL RESULT (got / partial / missed), or --score, or --file")
            cond = {k: v for k, v in (("cold", True if A.cold else False if A.hinted else None), ("task", A.task),
                                       ("ctx", A.ctx), ("speed", A.speed), ("fmt", A.fmt), ("voice", A.voice)) if v is not None}
            clean = {k: v for k, v in (("guessed", A.guessed or None), ("ms", A.ms), ("self_report", A.self_report or None)) if v is not None}
            trust = "low" if A.self_report and A.trust == "medium" else A.trust
            rows = [{"item": A.item, "skill": A.skill, "result": A.result, "score": A.score, "cond": cond, "clean": clean,
                     "trust": trust, "note": A.note, "pred": A.pred, "session": A.session, "meta": meta()}]
        out = add_evidence(d, rows, A.source)
    elif A.cmd == "predict":
        rows = _file_rows(A.file) if A.file else [{"item": A.item, "skill": A.skill, "p": A.p, "why": A.why,
                                                   "cond": {k: v for k, v in (("task", A.task), ("ctx", A.ctx)) if v}}]
        out = predict(d, rows, A.session)
    elif A.cmd == "set":
        out = set_estimate(d, A.item, A.skill, A.task, A.p, A.sure, A.why, ev(A.ev), meta())
    elif A.cmd == "item":
        out = set_item(d, A.item, A.weight, A.note, meta())
    elif A.cmd == "pattern":
        if A.op == "add":
            if not (A.arg and A.test):
                raise SystemExit('pattern add "what I think is true" --test "what would show it"')
            out = pattern_add(d, A.arg, A.test, ev(A.ev))
        elif A.op == "set":
            out = pattern_set(d, A.arg, A.status, A.note, ev(A.ev), A.test)
        else:
            out = _load(d, "patterns.json", [])
            if not A.json:
                for x in out:
                    print(f"{x['id']} [{x['status']}] {x['text']}\n    test: {x['test']}  ({len(x['evidence'])} evidence)")
                return
    elif A.cmd == "check":
        if not A.session:
            out = calibration(d)
            if not A.json:
                print("session  brier  tested  surprises   (brier: 0 = perfect, 0.25 = a coin)")
                for s_, b, t, n in out:
                    print(f"{s_}  {b}  {t}  {n}")
                return
        else:
            out = check(d, A.session)
            if not A.json:
                print(f"{out['session']}: {out['tested']} of {out['predicted']} predictions tested · brier {_f(out['brier'])}")
                print("surprises:" if out["surprises"] else "surprises: none")
                for r in out["surprises"]:
                    print(f"  {r['item']} {r['facet']}: expected {r['p']:.2f}, got {r['outcome']:.2f}  ({r['why']})")
                if out["untested"]:
                    print("not tested: " + ", ".join(f"{p['item']} {facet_of(p)}" for p in out["untested"]))
                if out["unpredicted"]:
                    print("happened, not predicted: " + ", ".join(f"{e['item']} {facet_of(e)} {e['result']}" for e in out["unpredicted"]))
                return
    elif A.cmd == "show":
        if A.item:
            it = _load(d, "items.json", {}).get(A.item)
            out = {"item": it, "evidence": [e for e in _rows(d, "evidence.jsonl") if e["item"] == A.item],
                   "estimates": [r for r in _rows(d, "estimates.jsonl") if r["item"] == A.item]}
            if not A.json:
                if not it:
                    print(f"no item {A.item}")
                    return
                print(f"{A.item}  weight {_f(it['weight'])}  {json.dumps(it['meta'], ensure_ascii=False)}")
                for sk, e in it["skills"].items():
                    print(f"  {sk}: p {e['p']:.2f} · sure {e['sure']:.2f} · {e['why']}")
                for e in out["evidence"]:
                    print(f"  {e['at'][:16]} {facet_of(e)} {e['result']} ({e['trust']}, {e['source']}) "
                          f"{json.dumps(e['cond'], ensure_ascii=False) if e['cond'] else ''} {e['note']}")
                for nt in it["notes"]:
                    print(f"  note {nt['at'][:10]}: {nt['text']}")
                return
        else:
            out = summary(d)
    elif A.cmd == "next":
        probe, work, pats = nxt(d, A.n)
        if A.json:
            out = {"probe": [x[1:4] for x in probe], "work": [x[1:4] for x in work], "patterns": pats}
        else:
            print("PROBE (the picture is unsure, stale, or has no estimate):")
            for _, iid, sk, est, last in probe:
                print(f"  {iid} {sk}: " + (f"p {est['p']:.2f} sure {est['sure']:.2f}" if est else "no estimate")
                      + (f" · last seen {last[:10]}" if last else " · never seen"))
            print("WORK (the edge: the learner gets it some of the time):")
            for _, iid, sk, est, last in work:
                print(f"  {iid} {sk}: p {est['p']:.2f} sure {est['sure']:.2f} · {est['why'][:60]}")
            print("PATTERNS to test:")
            for x in pats:
                print(f"  {x['id']} {x['text']}  · test: {x['test']}")
            return
    elif A.cmd == "progress":
        out = progress(d, A.since)
        if not A.json:
            for r in out:
                print(f"{r['item']} {r['facet']}: {_f(r['was'])} -> {r['now']:.2f}  ({r['why']})")
            if not out:
                print("nothing moved")
            return
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:  # a bad row or value: one plain line, nothing written
        raise SystemExit(f"refused: {e}")
