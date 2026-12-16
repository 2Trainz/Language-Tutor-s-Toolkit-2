"""Voice -> listening round trip for content/ja/questions.json: each question not yet voice_checked is rendered by the
Windows voice the page uses (/api/voice_wav, Ayumi, rate 0.9 as the page first plays it), read back by the tutor's
local listening in Japanese (hear.py), and both are compared as pronounced kana (say_kana). A low match usually means
the voice misread a kanji (家 as か, 体 as たい): write that word in kana in tools/make_questions.py.

  ..\\manga-japanese\\pc-helper\\.venv\\Scripts\\python.exe -I -X utf8 tools\\voice_check_questions.py [--all] [--force]

--all checks every question, --force skips the "is he in a lesson" check. Uses the GPU (listening): it refuses to start
if tutor.log shows lesson traffic in the last 2 minutes. Writes data/voice_check_questions.json and prints the
questions under 0.95. Passing ones go into VOICE_HEARD in make_questions.py by hand, after a look: a low score is
often only spelling (1人 for 一人, 家 for うち). Its own /api/voice_wav calls show in tutor.log too, so a second run
straight after a first needs --force (check the log by eye first).
"""
import base64, datetime, difflib, json, os, re, sys, time, urllib.request
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARGS = sys.argv[1:]
sys.argv = ["x"]; sys.path.insert(0, HERE); os.chdir(HERE)
import server as S

TUTOR, HEAR = "http://127.0.0.1:7220", "http://127.0.0.1:7221"


def busy():
    """Lesson traffic (anything but health pings) in tutor.log in the last 2 minutes."""
    try:
        tail = open(os.path.join(HERE, "tutor.log"), encoding="utf-8", errors="replace").readlines()[-300:]
    except OSError:
        return False
    now = datetime.datetime.now()
    for line in reversed(tail):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
        if m and "api/health" not in line:
            return (now - datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")).total_seconds() < 120
    return False


def post(url, body, raw=False):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    b = urllib.request.urlopen(req, timeout=60).read()
    return b if raw else json.loads(b)


def main():
    if busy() and "--force" not in ARGS:
        sys.exit("tutor.log shows a lesson in the last 2 minutes: not loading the GPU now (--force to run anyway)")
    d = json.load(open(os.path.join(HERE, "content", "ja", "questions.json"), encoding="utf-8"))
    qs = [q for q in d["questions"] + d.get("beyond", []) if "--all" in ARGS or not q.get("voice_checked")]
    out, t0 = [], time.time()
    for i, q in enumerate(qs):
        wav = post(TUTOR + "/api/voice_wav", {"text": q["q"], "rate": 0.9}, raw=True)
        r = post(HEAR + "/", {"wav": base64.b64encode(wav).decode(), "lang": "ja"})
        heard = ((r.get("ja") or {}).get("text") or "").strip()
        a, b = S.say_kana(q["q"]), S.say_kana(heard)
        score = round(difflib.SequenceMatcher(None, a, b).ratio(), 3)
        out.append({"id": q["id"], "target": q["target"], "q": q["q"], "heard": heard, "kana": a, "heard_kana": b,
                    "score": score, "error": r.get("error", "")})
        if score < 0.95:
            print(f"{q['id']} {q['target']} {score}  {q['q']}  ->  {heard}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(qs)} in {time.time() - t0:.0f} s", flush=True)
    fn = os.path.join(HERE, "data", "voice_check_questions.json")
    json.dump({"when": datetime.datetime.now().isoformat(timespec="seconds"), "rate": 0.9, "results": out},
              open(fn, "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
    sc = [x["score"] for x in out]
    print(f"{len(out)} questions, mean match {sum(sc) / max(1, len(sc)):.3f}, {sum(s < 0.95 for s in sc)} under 0.95,"
          f" {time.time() - t0:.0f} s -> {fn}")


if __name__ == "__main__":
    main()
