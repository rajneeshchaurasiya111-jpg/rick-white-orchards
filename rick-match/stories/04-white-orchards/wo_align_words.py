"""Align pre-paced audio/vo_master.wav onto script.txt -> audio/vo_words.json using faster-whisper.
Does NOT alter vo_master.wav.
"""
import difflib
import json
import os
import re
import subprocess
import numpy as np
from faster_whisper import WhisperModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROJ = os.path.abspath(os.path.join(ROOT, ".."))

vo_wav = os.path.join(PROJ, "audio", "vo_master.wav")
script_p = os.path.join(HERE, "script.txt")
out_json = os.path.join(PROJ, "audio", "vo_words.json")

words_script = open(script_p, encoding="utf-8").read().split()
m = WhisperModel("small", device="cpu", compute_type="int8")
pcm = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", vo_wav, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
    capture_output=True,
    check=True,
).stdout
audio16 = np.frombuffer(pcm, np.float32).copy()
segs, _ = m.transcribe(audio16, language="en", word_timestamps=True, vad_filter=False)
hyp = [{"w": w.word.strip(), "s": w.start, "e": w.end} for s in segs for w in s.words]

norm = lambda s: re.sub(r"[^a-z0-9']", "", s.lower())
A, B = [norm(w) for w in words_script], [norm(h["w"]) for h in hyp]
sm = difflib.SequenceMatcher(a=A, b=B, autojunk=False)
times = [None] * len(A)
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal":
        for k in range(i2 - i1):
            times[i1 + k] = (hyp[j1 + k]["s"], hyp[j1 + k]["e"])
    elif tag == "replace" and j2 > j1:
        s0, e0 = hyp[j1]["s"], hyp[j2 - 1]["e"]
        for k in range(i2 - i1):
            times[i1 + k] = (s0 + (e0 - s0) * k / (i2 - i1), s0 + (e0 - s0) * (k + 1) / (i2 - i1))

for k in range(len(times)):
    if times[k] is None:
        prv = next((times[j][1] for j in range(k - 1, -1, -1) if times[j]), 0.0)
        nxt = next((times[j][0] for j in range(k + 1, len(times)) if times[j]), prv + 0.25)
        times[k] = (prv, max(prv + 0.05, nxt))

words = [{"w": w, "s": round(float(t[0]), 3), "e": round(float(t[1]), 3)} for w, t in zip(words_script, times)]
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(words, fh, indent=2)
print(f"Aligned {len(words)} words -> {out_json} (end={words[-1]['e']}s)", flush=True)
