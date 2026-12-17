r"""Local listening for the tutor: one spoken answer in, two readings out (as English, as Japanese).

Why: Chrome's speech recognition listens for ONE language. A Japanese word said inside an English answer came back as
"moshinemas", "udaygumi". Here the same audio is transcribed with Whisper on this PC, as English and (when needed) as
Japanese. server.py then matches the readings against the part's own words. Nothing leaves the PC.

Runs as its own small process, on its own Python environment (.venv-hear: faster-whisper + NVIDIA's cuBLAS/cuDNN, so
it can use the GPU). The tutor server runs on the manga helper's Python, which is not ours to change. server.py starts
it when it is first needed:

  & .venv-hear\Scripts\python.exe -I hear.py
  (fallback, CPU only: C:\Python314\python.exe hear.py, with faster-whisper reachable on its path)

Model: large-v3-turbo on the GPU when it loads there, else "small" on the CPU (both already on this PC; never downloads).

It listens on 127.0.0.1:7221 only, keeps one model in memory, handles one answer at a time, and stops by itself when
the tutor server has been gone for 5 minutes."""
import base64, io, json, os, re, sys, threading, time, urllib.request, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 7221
MODEL = os.environ.get("JT_HEAR_MODEL", "")             # "" = best that loads: large-v3-turbo on the GPU, else small on the CPU
DEVICE = os.environ.get("JT_HEAR_DEVICE", "")
MAX_SECONDS = 40                                        # an answer longer than this is cut (the page stops at 30 s)
LONG_SECONDS = 150                                      # a ramble (#172, "long"): 30-120 s of talk
JA_CHARS = re.compile("[\u3040-\u30ff\u3400-\u9fff]")
LOCK = threading.Lock()
STATE = {"model": MODEL, "device": DEVICE, "ready": False, "error": "", "answers": 0, "last_ms": 0, "started": time.time()}
_model = None


def nvidia_dlls():
    """The pip packages nvidia-cublas-cu12 / nvidia-cudnn-cu12 put their DLLs in site-packages/nvidia/*/bin, where Windows
    doesn't look. Make them findable before CTranslate2 loads."""
    import site
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        root = os.path.join(sp, "nvidia")
        if not os.path.isdir(root):
            continue
        for lib in os.listdir(root):
            b = os.path.join(root, lib, "bin")
            if os.path.isdir(b):
                os.add_dll_directory(b)
                os.environ["PATH"] = b + os.pathsep + os.environ.get("PATH", "")


def load():
    global _model
    try:
        import numpy as np
        nvidia_dlls()
        from faster_whisper import WhisperModel
        tries = [(MODEL, DEVICE)] if MODEL and DEVICE else [("large-v3-turbo", "cuda"), ("small", "cpu")]
        errs = []
        for m, dev in tries:
            try:
                w = WhisperModel(m, device=dev, compute_type="int8" if dev == "cpu" else "float16",
                                 cpu_threads=6, local_files_only=True)   # never downloads: a missing model is an error
                w.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)  # a GPU fault shows here, not later
                _model = w
                STATE.update(model=m, device=dev, ready=True, fallback="; ".join(errs))
                return
            except Exception as e:  # noqa: BLE001
                errs.append(f"{m}/{dev}: {type(e).__name__}: {str(e)[:160]}")
        raise RuntimeError(" | ".join(errs))
    except Exception as e:  # fail loudly: the tutor shows this text
        STATE["error"] = f"{type(e).__name__}: {e}"
        STATE["python"] = {"exe": sys.executable, "prefix": sys.prefix, "path": sys.path, "flags": str(sys.flags)}
        print("hear: could not load", MODEL, STATE["error"], file=sys.stderr, flush=True)


def read_wav(raw: bytes, max_s: int = MAX_SECONDS):
    import numpy as np
    with wave.open(io.BytesIO(raw)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("need 16-bit audio")
        rate, ch = w.getframerate(), w.getnchannels()
        a = np.frombuffer(w.readframes(min(w.getnframes(), rate * max_s)), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if rate != 16000:  # the page sends 16 kHz; anything else gets a plain linear resample
        n = int(len(a) * 16000 / rate)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    return a


# A reading stuck in a loop (12-15 net: "あそびあそべあそべ…" ×60, "…わけではないわけではない…" ×25) fills the said line
# with noise. A piece of 1-12 characters said 4 or more times in a row is kept once; the reading says how much was cut.
LOOP = re.compile(r"(.{1,12}?)(?:[\s、。,.?？!！ー…]*\1){3,}", re.S)


def unloop(text: str):
    out, cut = text, 0
    for _ in range(3):  # a loop inside a loop
        new = LOOP.sub(lambda m: m.group(1), out)
        if new == out:
            break
        cut += len(out) - len(new)
        out = new
    return out.strip(), cut


def one_pass(a, lang):
    # No priming with the lesson text: tested 2026-12-07, it made the Japanese reading recite the lesson for plain
    # English speech. Beam: 1 on the CPU (same words as 5 there, faster); 5 on the GPU (large-v3-turbo looped on
    # "おうおでごみ、おうおでごみ…" with beam 1, and 5 costs nothing noticeable there: ~0.45 s a reading).
    segs, info = _model.transcribe(a, language=lang, beam_size=5 if STATE["device"] == "cuda" else 1, word_timestamps=True, vad_filter=False,
                                   condition_on_previous_text=False, temperature=0.0)
    segs = list(segs)
    words = [{"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2), "p": round(w.probability, 2)}
             for s in segs for w in (s.words or [])]
    n = len(segs) or 1
    text, cut = unloop("".join(s.text for s in segs).strip())
    return {"text": text, "words": words, **({"looped": cut} if cut else {}),
            "logprob": round(sum(s.avg_logprob for s in segs) / n, 2),
            "no_speech": round(sum(s.no_speech_prob for s in segs) / n, 2)}


def hear(d: dict) -> dict:
    if not STATE["ready"]:
        return {"error": STATE["error"] or "still loading"}
    a = read_wav(base64.b64decode(d["wav"]), LONG_SECONDS if d.get("long") else MAX_SECONDS)
    secs = len(a) / 16000
    if secs < 0.3:
        return {"error": "too short", "seconds": round(secs, 2)}
    t0 = time.time()
    with LOCK:  # one answer at a time: bounded memory and CPU
        out = {"seconds": round(secs, 2), "peak": round(float(abs(a).max()), 3)}
        first, second = ("ja", "en") if d.get("lang") == "ja" else ("en", "ja")
        out[first] = one_pass(a, first)
        # The second reading costs about a second. It is skipped when an English answer was read with confidence
        # all the way through and holds no Japanese writing: then it is plain English.
        ws = out[first]["words"]
        plain = (first == "en" and ws and min(w["p"] for w in ws) >= 0.6 and sum(w["p"] for w in ws) / len(ws) >= 0.92
                 and not JA_CHARS.search(out[first]["text"]))
        out[second] = None if (plain and not d.get("both")) or d.get("only") == first else one_pass(a, second)
    out["ms"] = STATE["last_ms"] = int((time.time() - t0) * 1000)
    STATE["answers"] += 1
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self._send({**STATE, "uptime_s": int(time.time() - STATE["started"])})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 8_000_000:
                return self._send({"error": "too big"}, 413)
            self._send(hear(json.loads(self.rfile.read(n))))
        except Exception as e:
            self._send({"error": f"{type(e).__name__}: {e}"}, 500)


def watchdog():
    """Stop when the tutor server has been gone for 5 minutes, so nothing is left running behind a closed tutor."""
    miss = 0
    while True:
        time.sleep(60)
        try:
            urllib.request.urlopen("http://127.0.0.1:7220/api/health", timeout=3).read(); miss = 0
        except Exception:
            miss += 1
            if miss >= 5:
                os._exit(0)


if __name__ == "__main__":
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    except OSError:
        sys.exit(0)  # already running
    threading.Thread(target=load, daemon=True).start()
    if "--no-watchdog" not in sys.argv:
        threading.Thread(target=watchdog, daemon=True).start()
    srv.serve_forever()
