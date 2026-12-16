r"""Scores the files tools\model_eval.py wrote and prints them side by side.

  & "C:\Python314\python.exe" -I tools\model_eval_report.py 2026-12-07            numbers
  & "C:\Python314\python.exe"…"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pct(a, b):
    return f"{a}/{b} ({round(100 * a / b) if b else 0}%)"


def same_reading(got, ref):
    """The text's reading can be the SPOKEN form (とーてー for とうてい): a long mark there matches a written vowel.
    (Before 2026-12-07 these counted as wrong, so key readings were understated.)"""
    if not got or not ref:
        return False
    return got == ref or _spoken(got) == _spoken(ref)


_O_ROW, _E_ROW = set("おこそとのほもよろごぞどぼぽょ"), set("えけせてねへめれげぜでべぺ")


def _spoken(k):
    """よう/よお/よー -> よー, てい/てえ/てー -> てー, を -> お: the written and the spoken form compare equal."""
    out = []
    for c in k.replace("を", "お"):
        p = out[-1] if out else ""
        if (c in "うおー" and p in _O_ROW) or (c in "いえー" and p in _E_ROW):
            c = "ー"
        out.append(c)
    return "".join(out)


def ok_reading(w):
    if w.get("reading_ok") is None:
        return None
    return bool(w["reading_ok"]) or same_reading(w.get("reading", ""), w.get("ref", ""))


def score(r):
    s = {"model": r["model"], "seconds": r.get("seconds"), "errors": r.get("errors", 0)}
    calls = [(row, c) for row in r.get("judge", []) for c in row["calls"]]
    ok = [c["assess"] in row["want"] for row, c in calls]
    s["judge_right"] = (sum(ok), len(ok))
    # the three ways to be wrong, by how much they hurt
    s["false_got"] = (sum(1 for row, c in calls if "got_it" not in row["want"] and c["assess"] == "got_it"), sum(1 for row, c in calls if "got_it" not in row["want"]))
    s["missed_right"] = (sum(1 for row, c in calls if row["want"] == ["got_it"] and c["assess"] != "got_it"), sum(1 for row, c in calls if row["want"] == ["got_it"]))
    s["missed_piece"] = (sum(1 for row, c in calls if row["want"] == ["closer"] and c["assess"] == "not_yet"), sum(1 for row, c in calls if row["want"] == ["closer"]))
    s["unstable"] = (sum(1 for row in r.get("judge", []) if len({c["assess"] for c in row["calls"]}) > 1), len(r.get("judge", [])))
    dts = sorted(c["dt"] for _, c in calls if c["dt"])
    s["turn_seconds"] = dts[len(dts) // 2] if dts else None
    turns = [t for c in r.get("moves", []) for t in c["turns"] if "flags" in t]
    s["turns"] = len(turns)
    for f in ("leak", "early_give", "word_not_in_part", "sentence_number", "romaji", "repeat", "no_question"):
        s[f] = sum(1 for t in turns if t["flags"][f])
    s["moves_used"] = {}
    for t in turns:
        m = t["raw"].get("move"); s["moves_used"][m] = s["moves_used"].get(m, 0) + 1
    pp = r.get("prep_plan", {})
    words = [w for x in pp.get("prep", []) for w in x.get("words", [])]
    rd = [ok_reading(w) for w in words if ok_reading(w) is not None]
    s["prep_sentences"] = sum(1 for x in pp.get("prep", []) if "en" in x)
    s["prep_readings"] = (sum(rd), len(rd))
    keys = [k for p in pp.get("plans", []) for k in p.get("keys", [])]
    s["keys_in_text"] = (sum(1 for k in keys if k["in_text"]), len(keys))
    kr = [ok_reading(k) for k in keys if ok_reading(k) is not None]
    s["key_readings"] = (sum(kr), len(kr))
    s["plans"] = sum(1 for p in pp.get("plans", []) if "keys" in p)
    return s


def main(stamp, read=False):
    sys.stdout.reconfigure(encoding="utf-8")
    rs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(HERE, "eval", "results", stamp, "*.json"))) if not f.endswith("scores.json")]
    ss = [score(r) for r in rs]
    for s in ss:
        print(f"\n== {s['model']}  ({s['seconds']} s in all, {s['errors']} failed calls, {s['turn_seconds']} s a turn)")
        print(f"  judging right            {pct(*s['judge_right'])}")
        print(f"    said 'got it' wrongly  {pct(*s['false_got'])}")
        print(f"    refused a right answer {pct(*s['missed_right'])}")
        print(f"    no credit for a piece  {pct(*s['missed_piece'])}")
        print(f"    two tries disagreed    {pct(*s['unstable'])}")
        print(f"  conversation turns {s['turns']}: gave the answer away {s['leak']}, meaning too early {s['early_give']}, word not in the part "
              f"{s['word_not_in_part']}, said a sentence number {s['sentence_number']}, romaji {s['romaji']}, repeated itself {s['repeat']}, "
              f"no question {s['no_question']}")
        print(f"    moves: {s['moves_used']}")
        print(f"  prepare: {s['prep_sentences']} sentences, word readings right {pct(*s['prep_readings'])}")
        print(f"  plans: {s['plans']}, key items in the text {pct(*s['keys_in_text'])}, key readings right {pct(*s['key_readings'])}")
    json.dump(ss, open(os.path.join(HERE, "eval", "results", stamp, "scores.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if not read:
        return
    print("\n\n######## JUDGING MISSES")
    for r in rs:
        print(f"\n-- {r['model']}")
        for row in r.get("judge", []):
            got = [c["assess"] for c in row["calls"]]
            if any(g not in row["want"] for g in got):
                print(f"  [{row['kind']} {row['word'] or ''}] \"{row['reply']}\" want {row['want']} got {got} | {row['calls'][0]['react']}")
    print("\n\n######## CONVERSATIONS (the model's own lines, before the app's checks)")
    for ci in range(max(len(r.get("moves", [])) for r in rs)):
        for r in rs:
            if ci >= len(r.get("moves", [])):
                continue
            c = r["moves"][ci]
            print(f"\n-- {r['model']} | {c['kind']} {c['word'] or ''} ({c['text'][:4]} {c['part']})")
            for t in c["turns"]:
                if "raw" not in t:
                    print("   ERROR", t.get("error")); continue
                x = t["raw"]; fl = [k for k, v in t["flags"].items() if v]
                print(f"   L: {t['reply']}\n   T [{x.get('assess')}/{x.get('move')}{' ' + x['word_ja'] if x.get('word_ja') else ''}"
                      f"{' = ' + x['word_en'] if x.get('word_en') else ''}] {x.get('react_en', '')} | {x.get('say_ja', '')} | {x.get('say_en', '')}"
                      f"{'   <<' + ','.join(fl) + '>>' if fl else ''}")
    print("\n\n######## PLANS")
    for pi in range(4):
        for r in rs:
            ps = r.get("prep_plan", {}).get("plans", [])
            if pi >= len(ps) or "keys" not in ps[pi]:
                continue
            p = ps[pi]
            print(f"\n-- {r['model']} | {p['text'][:4]} {p['part']}  ({p['dt']} s)")
            print(f"   gist Q: {p['gist_q_en']}\n   gist  : {p['gist_en']}\n   check : {p['check_q_ja']} -> {p['check_a_ja']} ({p['check_a_en']})")
            for k in p["keys"]:
                print(f"   key {k['ja']} [{k['kind']}] {k['reading']}{'' if ok_reading(k) is not False else ' (ref ' + k['ref'] + ')'} = {k['en']}"
                      f"{'' if k['in_text'] else '  <<not in text>>'}\n       {k['explain']}\n       e.g. {k['example_ja']} / {k['example_en']}")
            print("   skim: " + "; ".join(f"{x.get('ja')}={x.get('en')}" for x in p["skim"]))
    print("\n\n######## TRANSLATIONS")
    idx = sorted({(x["text"], x["i"]) for r in rs for x in r.get("prep_plan", {}).get("prep", []) if "i" in x})
    for tid, i in idx:
        first = True
        for r in rs:
            x = next((x for x in r["prep_plan"]["prep"] if x.get("text") == tid and x.get("i") == i), None)
            if not x:
                continue
            if first:
                print(f"\n{tid[:4]} {i}. {x['ja']}"); first = False
            bad = [f"{w['ja']}:{w['reading']}≠{w['ref']}" for w in x["words"] if ok_reading(w) is False]
            print(f"   {r['model']:11s} {x['en']}\n               words: " + "; ".join(f"{w['ja']}={w['en']}" for w in x["words"]) + (f"   <<readings {bad}>>" if bad else ""))


if __name__ == "__main__":
    main(sys.argv[1], len(sys.argv) > 2)
