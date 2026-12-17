r"""Line up a book's recording with a tutor text by SOUND: both sides are turned into kana before they are matched.

  & "..\manga-japanese\pc-helper\.venv\Scripts\python.exe" -I -X utf8 tools\align_audio_kana.py <text id> <audio name in data\audio> <transcript.json>

The transcript comes from tools/transcribe.py (word times). tools/align_audio.py matches written characters, so a
transcriber that writes 汚い where the book writes きたない, or 2匹 for ２匹, loses its anchors, and with long page
pauses a clip can slide a sentence (found 2026-12-16 on 2匹のカエル: 黄色が一番 got the start of the next line). Here
both are kana (the text's own token readings; the transcript's through the tagger), so spelling no longer matters.
Each clip runs from the start of the first heard word to the end of the last, padded a little; per-token times as align_audio.py writes them.
A sentence the transcriber did not write down (a shout, 「オオカミだ！」; a sound word, カサカサ; counting over sound
effects) is placed by the VOICE in the gap between its heard neighbours: the recording's loud stretches there are shared
out among the unheard sentences by their length in kana, and each clip is trimmed to its share (first found
2026-12-16: 「１つ…」 had taken a 21 s gap and 「２つ…３つ…」 0.2 s; two 「オオカミだ！」 lines one clip between them).
Cuts fall in the pauses between loud stretches where there are enough of them.
Writes doc["audio"] = {file, times, matched, guessed, tok, how: "kana"} and prints each clip for a read-back."""
import difflib, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import server as S  # noqa: E402

KANA = re.compile(r"[ぁ-ゖー]")
PAD_IN, PAD_OUT = 0.3, 0.45


# Digits get no reading from the text's tokens (１, ２ come back with r = ""), so 「１つ…」 had no kana to match the
# recording's ひとつ. Here a digit is read as a number, and with つ after it as the native count (ひとつ, ふたつ, ...).
NATIVE = {1: "ひとつ", 2: "ふたつ", 3: "みっつ", 4: "よっつ", 5: "いつつ", 6: "むっつ", 7: "ななつ", 8: "やっつ", 9: "ここのつ"}


def kana(s):
    return "".join(KANA.findall(S.hira(s)))


def token_kana(toks, j):
    """The kana of token j, digits read aloud; (kana, how many tokens it used)."""
    t = toks[j]
    d = __import__("unicodedata").normalize("NFKC", t["s"])
    if d.isdigit():
        n = int(d)
        if j + 1 < len(toks) and toks[j + 1]["s"] == "つ" and n in NATIVE:
            return NATIVE[n], 2
        return S.num_kana(n), 1
    return kana(t.get("r") or t["s"]), 1


def voiced(audio_path, rate=16000, hop=0.02, merge=0.3, shortest=0.12):
    """-> [(start, end)] of the loud stretches in the recording (frame loudness over 15% of the file's 95th percentile)."""
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", audio_path, "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    n = int(rate * hop)
    rms = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    on = rms > 0.15 * np.percentile(rms, 95)
    regs = []
    for i, v in enumerate(on):
        t = i * hop
        if v and regs and t - regs[-1][1] <= merge:
            regs[-1][1] = t + hop
        elif v:
            regs.append([t, t + hop])
    return [(a, b) for a, b in regs if b - a >= shortest]


def share_gap(lo, hi, lens, regs):
    """The unheard sentences between two heard ones: the voice in [lo, hi] shared out by kana length -> [[start, end]]."""
    v = [(max(a, lo), min(b, hi)) for a, b in regs if b > lo and a < hi]
    total = sum(b - a for a, b in v)
    if not v or total < 0.2:  # no voice found: the gap shared out by length
        out, t = [], lo
        for L in lens:
            d = (hi - lo) * L / max(1, sum(lens))
            out.append([t, t + d]); t += d
        return out
    if len(v) >= len(lens):  # enough stretches: cut only in the pauses between them, nearest each sentence's share
        ends = [sum(b - a for a, b in v[:i + 1]) for i in range(len(v))]
        cuts, last = [], -1
        for k in range(len(lens) - 1):
            target = sum(lens[:k + 1]) / sum(lens) * total
            lo_i, hi_i = last + 1, len(v) - (len(lens) - 1 - k) - 1  # leave each later sentence a stretch
            i = min(range(lo_i, hi_i + 1), key=lambda i: abs(ends[i] - target))
            cuts.append(i); last = i
        bounds = [-1] + cuts + [len(v) - 1]
        return [[v[bounds[k] + 1][0] - 0.15, v[bounds[k + 1]][1] + 0.25] for k in range(len(lens))]
    out, done, i = [], 0.0, 0
    cum = [sum(lens[:k + 1]) / max(1, sum(lens)) * total for k in range(len(lens))]
    pieces = []  # the voiced stretches, cut where a share ends
    for a, b in v:
        while a < b:
            need = cum[i] - done if i < len(cum) else b - a
            if i < len(cum) - 1 and b - a > need + 1e-6:
                # a share ends inside this stretch: cut at the quietest-looking point we know, the share's end
                pieces.append((i, a, a + need)); done += need; a += need; i += 1
            else:
                pieces.append((min(i, len(lens) - 1), a, b)); done += b - a; a = b
    for k in range(len(lens)):
        mine = [(a, b) for j, a, b in pieces if j == k]
        out.append([mine[0][0] - 0.15, mine[-1][1] + 0.25] if mine else [lo, lo])
    return out


def main(tid, audio_name, transcript):
    path = S.text_path(tid)
    doc = json.load(open(path, encoding="utf-8"))
    sents = doc["sentences"]
    # the text, as kana, with each kana's sentence and the kana offset where each token starts
    tx, owner, tokpos, slen = [], [], [], []
    for k, s in enumerate(sents):
        pos, starts, j, toks = 0, [], 0, s["tokens"]
        while j < len(toks):
            r, used = token_kana(toks, j)
            for _ in range(used):
                starts.append(pos)
            tx.append(r); owner += [k] * len(r); pos += len(r); j += used
        tokpos.append(starts); slen.append(pos)
    tx = "".join(tx)
    # the recording, as kana, each kana with the time span of the word it came from
    hx, ht = [], []
    for seg in json.load(open(transcript, encoding="utf-8"))["segments"]:
        # the segment is read as a whole (a transcriber may split 喧嘩 into 喧 + 嘩, and 喧 alone has no reading);
        # each kana takes the time span of the written character it came from
        chars = []
        for w0, w1, w in seg["words"]:
            w = w.strip()
            for i, _ in enumerate(w):
                chars.append((w0 + (w1 - w0) * i / max(1, len(w)), w0 + (w1 - w0) * (i + 1) / max(1, len(w))))
        text, off = "".join(w.strip() for _, _, w in seg["words"]), 0
        for t in (S.tokens(text) if S.TAGGER else [{"s": text}]):
            at = text.find(t["s"], off)
            if at < 0:
                continue
            off = at + len(t["s"])
            r = kana(t.get("r") or t["s"])
            for i, c in enumerate(r):
                ci = min(len(chars) - 1, at + i * len(t["s"]) // max(1, len(r)))
                first, last = chars[at], chars[min(len(chars) - 1, off - 1)]
                hx.append(c); ht.append((chars[ci][0], chars[ci][1], first[0], last[1]))
    sm = difflib.SequenceMatcher(None, tx, "".join(hx), autojunk=False)
    anchors = [[] for _ in sents]
    for a, b, size in sm.get_matching_blocks():
        if size < 2:
            continue
        for j in range(size):
            k = owner[a + j]
            anchors[k].append((a + j - sum(slen[:k]), ht[b + j]))
    n, times, guessed, tok, hit = len(sents), [], [], [], 0
    for k in range(n):
        if len(anchors[k]) >= max(2, slen[k] // 3):
            hit += len(anchors[k])
            times.append([anchors[k][0][1][2] - PAD_IN, anchors[k][-1][1][3] + PAD_OUT])  # whole words: no clipped first sound
        else:
            times.append(None); guessed.append(k)
    regs = voiced(os.path.join(S.DATA, "audio", audio_name)) if guessed else []
    k = 0
    while k < n:  # a run of unheard sentences: the voice in the gap between their heard neighbours
        if times[k] is not None:
            k += 1
            continue
        m = k
        while m + 1 < n and times[m + 1] is None:
            m += 1
        lo = times[k - 1][1] if k and times[k - 1] else 0.0
        hi = times[m + 1][0] if m + 1 < n else (regs[-1][1] + 0.3 if regs else lo + 2.0)
        for j, t in zip(range(k, m + 1), share_gap(lo, max(hi, lo + 0.5), [max(1, slen[j]) for j in range(k, m + 1)], regs)):
            times[j] = t
        k = m + 1
    for k in range(1, n):  # no overlaps: meet halfway
        if times[k][0] < times[k - 1][1]:
            mid = (times[k][0] + times[k - 1][1]) / 2
            times[k - 1][1], times[k][0] = mid, mid
    for k in range(n):
        lo, hi = times[k]
        pts = [(p, t[0]) for p, t in anchors[k]] or [(0, lo + PAD_IN), (slen[k], hi - PAD_OUT)]
        row, prev = [], 0.0
        for p in tokpos[k]:
            t = next((t for q, t in pts if q >= p), pts[-1][1])
            prev = max(prev, min(hi, t) - lo)
            row.append(round(prev, 2))
        tok.append(row)
        times[k] = [round(max(0.0, lo), 2), round(hi, 2)]
    doc["audio"] = {"file": audio_name, "times": times, "matched": round(hit / max(1, len(tx)), 3),
                    "guessed": guessed, "tok": tok, "how": "kana"}
    json.dump(doc, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k in range(n):
        print(f"{k:3d} {times[k][0]:7.2f}-{times[k][1]:7.2f} {'guessed ' if k in guessed else ''}{sents[k]['ja']}")
    print("matched", doc["audio"]["matched"], "guessed", guessed)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*sys.argv[1:4])
