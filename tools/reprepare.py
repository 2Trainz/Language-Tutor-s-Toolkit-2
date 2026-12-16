"""Re-prepare texts after a splitter or dictionary change (#109, 2026-12-12: the splitter now joins words the dictionary
has whole, and the old translations were made with the broken lookup that taught 怪しからん as "suspicious").

For each text: a backup in data/texts/before109/, then each sentence's stored tokens (furigana, the speech scorer's
pieces) are rebuilt with the new splitter, the book's own furigana placed again and earlier reading fixes carried
over, and the sentence is marked unprepared; then the RUNNING tutor re-translates it 5 sentences at a time
(/api/prepare: its lock, its model). Hand fixes (s["hand"]) survive. Parts, plans and progress are not touched.
Resumable: a text already done is listed in data/texts/before109/done.txt.

Run with the venv python: tools/reprepare.py [text_id ...]   (no ids: the current story first, then all)."""
import json, os, sys, time, shutil, urllib.request
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); os.chdir(HERE)
import server as S

BK = os.path.join(S.DATA, "backups", "texts_before109")  # outside data/texts: everything there is read as a text
DONE = os.path.join(BK, "done.txt")
LOG = os.path.join(BK, "reprepare.log")
os.makedirs(BK, exist_ok=True)


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:7220" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def rebuild(doc):
    rubies = S.strip_ruby(doc["ruby_source"])[1] if doc.get("ruby_source") else []
    plain, cursor = doc.get("text", ""), 0
    for s in doc["sentences"]:
        old_fixed = [{"ja": t["s"], "reading": t["r"]} for t in s.get("tokens", []) if t.get("fixed") and not t.get("ruby") and t.get("r")]
        toks = S.tokens(s["ja"])
        at = plain.find(s["ja"], cursor)
        if at >= 0 and rubies:
            cursor = at + len(s["ja"])
            spans = [(a - at, b - at, r) for a, b, r in rubies if at <= a and b <= at + len(s["ja"])]
            S.apply_ruby(toks, spans)
        s["tokens"] = toks
        S.apply_fixes(s, old_fixed)
        s["prepared"] = False


def order(ids):
    if ids:
        return ids
    prog = S.load_json(os.path.join(S.DATA, "progress.json"), {})
    studied = list((prog.get("texts") or {}).keys())
    allids = [f[:-5] for f in sorted(os.listdir(S.TEXTS)) if f.endswith(".json") and "." not in f[:-5]]
    first = ["efe72a3dba9a"] + [t for t in studied if t != "efe72a3dba9a"]
    return [t for t in first if t in allids] + [t for t in allids if t not in first]


def main():
    done = set(open(DONE, encoding="utf-8").read().split()) if os.path.exists(DONE) else set()
    todo = [t for t in order(sys.argv[1:]) if t not in done]
    log(f"start: {len(todo)} texts")
    for tid in todo:
        path = S.text_path(tid)
        doc = S.load_json(path, None)
        if not doc:
            continue
        if not os.path.exists(os.path.join(BK, tid + ".json")):
            shutil.copy(path, os.path.join(BK, tid + ".json"))
        if not doc.get("reprep109"):
            rebuild(doc)
            doc["reprep109"] = "tokens"
            S.save_json(path, doc)
        n = len(doc["sentences"])
        log(f"{tid} {doc.get('title', '')}: {n} sentences")
        t0 = time.time()
        for start in range(0, n, 5):
            for attempt in range(3):
                try:
                    post("/api/prepare", {"text_id": tid, "start": start})
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"  {start}: {e} (try {attempt + 1})")
                    time.sleep(20)
            if start % 25 == 0:
                log(f"  {min(start + 5, n)}/{n}  {time.time() - t0:.0f}s")
        doc = S.load_json(path, {})
        left = sum(1 for s in doc.get("sentences", []) if not s.get("prepared"))
        doc["reprep109"] = "done" if not left else "partial"
        S.save_json(path, doc)
        log(f"  done, {left} left unprepared, {time.time() - t0:.0f}s")
        if not left:
            with open(DONE, "a", encoding="utf-8") as f:
                f.write(tid + "\n")
    log("all done")


if __name__ == "__main__":
    main()
