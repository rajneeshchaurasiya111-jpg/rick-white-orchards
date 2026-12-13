"""Lip sync for the toon rig (2026-12-02, user: "the mouths aren't synced with the words... clip arty, not really animated").
Pure python (numpy + ffmpeg), no models. From the VO's word timings (audio/vo_words.json: [{w, s, e}] seconds) and the VO's
own loudness, a speaking character gets a mouth shape on every frame of its line:
  - each word is split into syllables (vowel groups); each syllable opens to its vowel's shape (a wide-open, o round, u small
    round, e/i wide with teeth), with the onset consonant first (m/b/p shut, f/v teeth on the lip) and a part-close at its end,
    so the mouth chatters open-shut every 2-3 frames like Rick's (measured 2026-12-02: shape change every 2-3 frames while talking)
  - how far it opens follows the VO's loudness (a shout opens wide, a mutter barely)
  - an accent pulse on each word's first syllable drives a small head nod (the rig adds it)
mouth_track(...) -> {frame: dict(o=mo_open, w=mo_wide, t=mo_teeth, acc=0..1)} only for frames inside the character's lines."""
import json, math, subprocess
import numpy as np

VOW = "aeiouy"
SHAPE = {"a": (0.88, 1.05, 0.7), "o": (0.7, 0.6, 0.35), "u": (0.46, 0.48, 0.2), "e": (0.56, 1.25, 1.0), "i": (0.44, 1.2, 1.0),
         "y": (0.44, 1.15, 1.0)}


def syllables(word):
    """'crazy' -> [('cr', 'a'), ('z', 'y')]; a silent final e is dropped ('drive' -> [('dr', 'i')])"""
    w = "".join(c for c in word.lower() if c.isalpha())
    groups, on, i = [], "", 0
    while i < len(w):
        if w[i] in VOW and not (w[i] == "y" and i == 0):
            j = i
            while j < len(w) and w[j] in VOW: j += 1
            groups.append((on, w[i:j])); on = ""; i = j
        else:
            on += w[i]; i += 1
    if len(groups) > 1 and groups[-1][1] == "e" and w.endswith("e"): groups.pop()
    return groups or [(on, "a")]


def loudness(audio, fps, t_offset, nf):
    """RMS of the VO around each frame's time (a 2-frame window), frames 1..nf"""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", audio, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    out = np.zeros(nf + 2, np.float32)
    for f in range(1, nf + 2):
        t = t_offset + (f - 1) / fps; a = int(max(0, (t - 1.0 / fps) * 8000)); b = int(max(a + 1, (t + 1.0 / fps) * 8000))
        seg = x[a:b]; out[f] = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
    return out


def mouth_track(words, spans, t_offset, fps=24, audio=None, nf=400, gain=1.0):
    """words: [{w, s, e}] (seconds on the VO); spans: [(t0, t1)] the character's lines on the VO; t_offset: VO time of frame 1"""
    mine = [w for w in words if any(a - 0.05 <= w["s"] < b for a, b in spans)]
    if not mine: return {}
    keys = []; peaks = []
    for wd in mine:
        sy = syllables(wd["w"]); dur = max(0.05, (wd["e"] - wd["s"])) / len(sy)
        for k, (on, v) in enumerate(sy):
            ts = wd["s"] + k * dur; o, wi, te = SHAPE[v[0]]
            if any(c in on for c in "mbp"): keys.append((ts, 0.0, 0.85, 0.0))         # lips pressed
            elif any(c in on for c in "fv"): keys.append((ts, 0.1, 1.0, 1.0))         # teeth on the lip
            else: keys.append((ts, 0.22 * o, wi, te))
            keys.append((ts + 0.42 * dur, o, wi, te))
            keys.append((ts + 0.9 * dur, 0.28 * o, wi * 0.95, te))
            if k == 0: peaks.append(ts + 0.42 * dur)
        keys.append((wd["e"] + 0.03, 0.06, 0.95, 0.4))
    keys.sort()
    env = loudness(audio, fps, t_offset, nf) if audio else None
    if env is not None:
        fr_in = [f for f in range(1, nf + 1) if any(w["s"] <= t_offset + (f - 1) / fps <= w["e"] for w in mine)]
        ref = float(np.percentile(env[fr_in], 85)) if fr_in else 1.0
    t_lo = mine[0]["s"] - 0.06; t_hi = mine[-1]["e"] + 0.1
    ts_ = np.array([k[0] for k in keys]); cols = np.array([k[1:] for k in keys])
    out = {}
    for f in range(1, nf + 1):
        t = t_offset + (f - 1) / fps
        if t < t_lo or t > t_hi: continue
        # inside one of the lines, or a short breath (< 0.35 s) between two of its words
        near = min(min(abs(t - w["s"]), abs(t - w["e"])) if not (w["s"] <= t <= w["e"]) else 0.0 for w in mine)
        if near > 0.35: continue
        # the shape at this frame's shutter (mean over the frame: no 1-frame pops)
        ss = np.linspace(t - 0.3 / fps, t + 0.3 / fps, 3)
        o, wi, te = [float(np.mean(np.interp(ss, ts_, cols[:, j]))) for j in range(3)]
        if env is not None:   # each word reaches its full shape at its own loudest instant; its quieter parts close more
            wd_ = min(mine, key=lambda w: 0 if w["s"] <= t <= w["e"] else min(abs(t - w["s"]), abs(t - w["e"])))
            wf = [g for g in range(max(1, int((wd_["s"] - t_offset) * fps)), min(nf, int((wd_["e"] - t_offset) * fps) + 2) + 1)]
            pk = max(float(env[g]) for g in wf) if wf else ref
            o *= 0.45 + 0.75 * min(1.0, env[f] / max(1e-6, pk))
        o = max(0.0, min(1.0, o * gain))
        acc = sum(math.exp(-((t - p) / 0.07) ** 2) for p in peaks)
        out[f] = dict(o=float(o), w=float(wi), t=float(te), acc=float(min(1.0, acc)))
    return out


if __name__ == "__main__":   # quick look: python -I rig/lipsync.py audio/vo_words.json audio/vo.mp3 5.4 7.3 [t_offset]
    import sys
    W = json.load(open(sys.argv[1])); t0, t1 = float(sys.argv[3]), float(sys.argv[4]); off = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    tr = mouth_track(W, [(t0, t1)], off, audio=sys.argv[2], nf=int((t1 - off) * 24) + 30)
    for f in sorted(tr): print(f, "%.2fs" % (off + (f - 1) / 24), " ".join("%s=%.2f" % kv for kv in tr[f].items()), "#" * int(tr[f]["o"] * 30))
