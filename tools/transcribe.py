r"""Transcribe a recording with word times (faster-whisper "small", CPU, already installed in C:\Python314 user site).
Usage: & "C:\Python314\python.exe" tools\transcribe.py <16 kHz mono wav> <out.json>
(Not -I: faster_whisper lives in the user site-packages. Make the wav with ffmpeg: -ac 1 -ar 16000.)"""
import sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
from faster_whisper import WhisperModel
t = time.time()
m = WhisperModel("small", device="cpu", compute_type="int8")
import wave, numpy as np
w = wave.open(sys.argv[1]); pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
segs, info = m.transcribe(pcm, word_timestamps=True, vad_filter=False, beam_size=5)
out = {"lang": info.language, "prob": info.language_probability, "segments": []}
for s in segs:
    out["segments"].append({"start": s.start, "end": s.end, "text": s.text,
                            "words": [[w.start, w.end, w.word] for w in (s.words or [])]})
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print("done", round(time.time() - t), "s", info.language, round(info.language_probability, 2), len(out["segments"]), "segments")
