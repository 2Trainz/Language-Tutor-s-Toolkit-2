r"""Line up a book's recording with a tutor text: one [start, end] (seconds) per sentence.

Usage (from japanese-tutor/):
  1. transcribe with word times (faster-whisper, CPU):   see tools/transcribe.py
  2. & "C:\\Python314\\python.exe" -I tools\\align_audio.py <text id> <audio name in data\\audio> <transcript.json> <16 kHz mono wav>

How: the transcript's characters are matched to the text's characters (difflib), which gives each sentence a rough
start and end. Each cut between two sentences is then moved to the quietest 0.2 s of audio near it, so clips start and
end in a pause. The result goes into the text file as doc["audio"] = {"file": ..., "times": [...]}."""
import difflib, json, os, re, sys, wave, array

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DROP = re.compile(r"[\s、。，．,.!?！？「」『』（）()…・―—\-:：;；\"'“”‘’【】\[\]]")
# old spellings in the text vs what a transcriber writes today
VARIANT = str.maketrans({"云": "言", "逢": "会", "坐": "座", "眼": "目", "眸": "瞳", "写": "映", "徹": "通"})


def norm(s):
    s = DROP.sub("", s).translate(VARIANT)
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)  # katakana -> hiragana


def envelope(wav_path, hop=0.01):
    w = wave.open(wav_path)
    rate, n = w.getframerate(), w.getnframes()
    pcm = array.array("h", w.readframes(n))
    step = int(rate * hop)
    return [sum(abs(x) for x in pcm[i:i + step]) / step for i in range(0, len(pcm) - step, step)], hop


def quietest(env, hop, a, b, win=0.2):
    """centre of the quietest win-second stretch between a and b (seconds)"""
    i0, i1, k = max(0, int(a / hop)), min(len(env), int(b / hop)), max(1, int(win / hop))
    if i1 - i0 <= k:
        return (a + b) / 2
    run = sum(env[i0:i0 + k]); best, at = run, i0
    for i in range(i0 + 1, i1 - k):
        run += env[i + k - 1] - env[i - 1]
        if run < best:
            best, at = run, i
    return (at + k / 2) * hop


def main(tid, audio_name, transcript, wav):
    tpath = os.path.join(HERE, "data", "texts", tid + ".json")
    doc = json.load(open(tpath, encoding="utf-8"))
    tr = json.load(open(transcript, encoding="utf-8"))
    # reference: the text's characters, with the sentence each belongs to
    ref, owner = "", []
    # in kana (the token readings, with the book's ruby): a transcriber may write kana where the text has kanji
    rlen, sent0, tokpos = [], [], []  # per sentence: its length, where it starts in ref, where each token starts in it
    for k, s in enumerate(doc["sentences"]):
        sent0.append(len(ref)); pos, x = [], ""
        for t in s["tokens"]:
            pos.append(len(x)); x += norm(t.get("r") or t["s"])
        ref += x; owner += [k] * len(x); rlen.append(len(x)); tokpos.append(pos)
    # hypothesis: the transcript's characters, each with a time
    hyp, times, wtimes = "", [], []
    for seg in tr["segments"]:
        for a, b, word in seg["words"]:
            x = norm(word)
            # the transcriber stretches the first word after a pause back over the silence (こ: 9.0-12.6 s). For word
            # times, a word longer than ~0.35 s a character starts ~0.2 s a character before its end instead.
            a2 = b - 0.2 * len(x) if x and (b - a) / len(x) > 0.35 else a
            for j, c in enumerate(x):
                hyp += c; times.append((a + (b - a) * j / len(x), a + (b - a) * (j + 1) / len(x)))
                wtimes.append(a2 + (b - a2) * j / len(x))
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    n = len(doc["sentences"])
    first, last, hits = [None] * n, [None] * n, [0] * n
    for a, b, size in sm.get_matching_blocks():
        for j in range(size):
            k = owner[a + j]; t0, t1 = times[b + j]
            first[k] = t0 if first[k] is None else min(first[k], t0)
            last[k] = t1 if last[k] is None else max(last[k], t1)
            hits[k] += 1
    total = sum(1 for _ in ref)
    env, hop = envelope(wav)
    dur = len(env) * hop
    # sentences with too few matches get times from their neighbours (spread by length)
    lens = rlen
    ok = [hits[k] >= max(2, 0.3 * lens[k]) for k in range(n)]
    for k in range(n):
        if not ok[k]:
            p = max((i for i in range(k) if ok[i]), default=None); q = min((i for i in range(k + 1, n) if ok[i]), default=None)
            a = last[p] if p is not None else 0.0; b = first[q] if q is not None else dur
            span = lens[(p + 1 if p is not None else 0):(q if q is not None else n)]
            before = sum(lens[(p + 1 if p is not None else 0):k])
            first[k] = a + (b - a) * before / max(1, sum(span)); last[k] = a + (b - a) * (before + lens[k]) / max(1, sum(span))
    cuts = [quietest(env, hop, max(0, first[0] - 1.2), first[0] + 0.05)]
    for k in range(n - 1):
        lo, hi = min(last[k], first[k + 1]), max(last[k], first[k + 1])
        cuts.append(quietest(env, hop, lo - 0.4, hi + 0.4))
    cuts.append(min(dur, quietest(env, hop, last[-1] - 0.05, last[-1] + 1.5) + 0.1))
    out = [[round(cuts[k], 2), round(cuts[k + 1], 2)] for k in range(n)]
    # no long silence before a clip's first word (the first sentence had 3.4 s: the reader's pause after the title).
    # Speech starts where the level first stays above a tenth of the clip's loud level; keep 0.25 s before it.
    for k in range(n):
        i0, i1 = int(out[k][0] / hop), min(len(env), int(out[k][1] / hop))
        if i1 - i0 < 20:
            continue
        loud = sorted(env[i0:i1])[int(0.9 * (i1 - i0))]
        on = next((i for i in range(i0, i1 - 5) if min(env[i:i + 5]) > 0.1 * loud), i0)
        if (on - i0) * hop > 0.4:
            out[k][0] = round(on * hop - 0.25, 2)
    # word times: when each token starts, in seconds from the start of its sentence's clip. Every matched character is
    # an anchor (position in the sentence -> time); a token's start is read off the anchors by straight-line
    # interpolation, so a word the transcriber missed still gets a time between its neighbours.
    anchors = [[] for _ in range(n)]
    for a, b, size in sm.get_matching_blocks():
        if size < 2:
            continue  # single-character matches are often a stray kana from somewhere else
        for j in range(size):
            k = owner[a + j]; anchors[k].append((a + j - sent0[k], wtimes[b + j]))
    tok = []
    for k in range(n):
        lo, hi = out[k]
        pts, last_t = [], -1.0
        for p, t in sorted(anchors[k]):
            if lo - 0.3 <= t <= hi + 0.3 and t >= last_t:  # keep them in order and inside the clip
                pts.append((p, t)); last_t = t
        if not pts or k in [i for i in range(n) if not ok[i]]:
            pts = [(0, first[k]), (rlen[k], last[k])]  # guessed sentence: spread evenly over its speech
        if pts[0][0] > 0:
            pts.insert(0, (0, max(lo, pts[0][1] - (pts[0][0]) * 0.12)))  # ~0.12 s per kana before the first anchor
        if pts[-1][0] < rlen[k]:
            pts.append((rlen[k], min(hi, pts[-1][1] + (rlen[k] - pts[-1][0]) * 0.12)))

        def at(p):
            for (p0, t0), (p1, t1) in zip(pts, pts[1:]):
                if p0 <= p <= p1:
                    return t0 if p1 == p0 else t0 + (t1 - t0) * (p - p0) / (p1 - p0)
            return pts[-1][1] if p > pts[-1][0] else pts[0][1]
        row, prev = [], 0.0
        for p in tokpos[k]:
            prev = max(prev, at(p) - lo); row.append(round(prev, 2))
        tok.append(row)
    keep = {k: v for k, v in (doc.get("audio") or {}).items() if k not in ("file", "times", "matched", "guessed", "tok")}
    doc["audio"] = {"file": audio_name, "times": out, "matched": round(sum(hits) / max(1, total), 3),
                    "guessed": [k for k in range(n) if not ok[k]], "tok": tok, **keep}
    json.dump(doc, open(tpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"matched {sum(hits)}/{total} characters; guessed sentences: {doc['audio']['guessed']}")
    for k, (a, b) in enumerate(out):
        print(f"{k:2d} {a:7.2f}-{b:7.2f} {hits[k]:3d}/{lens[k]:3d} {doc['sentences'][k]['ja'][:28]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:5])
