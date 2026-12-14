"""Assemble 04-white-orchards 8 rendered slots + burned 1-2 word captions + Freesound CC0/CC-BY SFX & music -> final MP4.
Usage:
    python -I wo_assemble.py --frames-root DIR --out OUT.mp4 [--no-fetch]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROJ = os.path.abspath(os.path.join(ROOT, ".."))
LIB = os.path.join(PROJ, "sfx_library")
FPS = 24
W, H = 1080, 1920


def _norm(w):
    return "".join(c for c in w.lower() if c.isalnum())


def find_word_t(words, phrase, default_t):
    tgt = [_norm(x) for x in phrase.split()]
    for i in range(len(words) - len(tgt) + 1):
        if [_norm(words[i + k]["w"]) for k in range(len(tgt))] == tgt:
            return float(words[i]["s"])
    return default_t


def build_ass_captions(words, out_ass):
    """1-2 word bold white captions with black outline centered at 70% height (Research PDF §7.5)."""
    groups = []
    i = 0
    while i < len(words):
        w1 = words[i]["w"]
        s = words[i]["s"]
        e = words[i]["e"]
        if i + 1 < len(words) and len(_norm(w1)) <= 3 and len(_norm(words[i + 1]["w"])) <= 6 and (words[i + 1]["s"] - e) < 0.15:
            txt = f"{w1} {words[i + 1]['w']}"
            e = words[i + 1]["e"]
            i += 2
        else:
            txt = w1
            i += 1
        groups.append((s, max(s + 0.08, e), txt))

    def fmt_t(t):
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        sec = t % 60.0
        return f"{h}:{m:02d}:{sec:05.2f}"

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,DejaVu Sans,108,&H00FFFFFF,&H00FFFFFF,&H00121018,&H00000000,-1,0,0,0,100,100,0,0,1,11,0,2,60,60,540,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for k, (s, e, txt) in enumerate(groups):
        if k + 1 < len(groups) and e > groups[k + 1][0]:
            e = groups[k + 1][0]
        clean = txt.replace("{", "").replace("}", "")
        lines.append(f"Dialogue: 0,{fmt_t(s)},{fmt_t(e)},Cap,,0,0,0,,{clean}\n")
    with open(out_ass, "w", encoding="utf-8") as fh:
        fh.writelines(lines)


def fetch_sfx_library():
    fetch_py = os.path.join(LIB, "fetch_freesound.py")
    queries = [
        ("foley", "1", "spray mist", "crowd laugh", "insect swarm", "apple crunch", "wind gust", "gentle rain", "birds singing"),
        ("music", "2", "cheerful ukulele", "happy acoustic", "light folk guitar"),
    ]
    for cat, n, *qs in queries:
        try:
            subprocess.run([sys.executable, "-I", fetch_py, cat, n] + qs, check=False)
        except Exception as e:
            print("fetch_freesound warning:", e, flush=True)


def load_manifest():
    man = os.path.join(LIB, "manifest.jsonl")
    if not os.path.exists(man):
        return []
    out = []
    for line in open(man, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


BAD_MUSIC_WORDS = ("ominous", "horror", "dark", "scary", "creepy", "sad", "suspense", "eerie", "tense", "doom", "sinister")


def pick_audio(entries, cat_prefix, keyword, exclude_bad=False):
    def _ok(r):
        txt = (r.get("query", "") + " " + r.get("title", "")).lower()
        return not (exclude_bad and any(b in txt for b in BAD_MUSIC_WORDS))
    for r in entries:
        if r["file"].startswith(cat_prefix) and _ok(r) and keyword in (r.get("query", "") + " " + r.get("title", "")).lower():
            fp = os.path.join(LIB, r["file"])
            if os.path.exists(fp):
                return fp, r
    for r in entries:
        if r["file"].startswith(cat_prefix) and _ok(r):
            fp = os.path.join(LIB, r["file"])
            if os.path.exists(fp):
                return fp, r
    return None, None


def loudest(path, win=0.25):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32)
    if len(x) < 100:
        return 0.0
    n = max(1, int(win * 8000))
    e = np.convolve(x * x, np.ones(n), "valid")
    return max(0.0, float(e.argmax()) / 8000.0 - 0.12)


def _dur(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=noprint_wrappers=1:nokey=1", path], capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except Exception:
        return 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()

    frames_root = os.path.abspath(args.frames_root)
    out_mp4 = os.path.abspath(args.out)
    slots_meta = json.load(open(os.path.join(HERE, "shots", "slots.json"), encoding="utf-8"))
    words = json.load(open(os.path.join(PROJ, "audio", "vo_words.json"), encoding="utf-8"))
    vo_path = os.path.join(PROJ, "audio", "vo_master.wav")

    work = os.path.join(HERE, "work_assemble")
    os.makedirs(work, exist_ok=True)

    lst = os.path.join(work, "_frames.txt")
    n_all = 0
    last_f = None
    with open(lst, "w", encoding="utf-8") as fh:
        for sl in slots_meta["slots"]:
            sdir = os.path.join(frames_root, sl["slot"])
            for f in range(1, sl["nf"] + 1):
                fp = os.path.join(sdir, f"f{f:04d}.png")
                if not os.path.exists(fp):
                    raise FileNotFoundError(f"Missing frame {fp}")
                fh.write(f"file '{fp.replace(chr(92), '/')}'\nduration {1.0 / FPS:.6f}\n")
                last_f = fp
                n_all += 1
        fh.write(f"file '{last_f.replace(chr(92), '/')}'\n")
    T = n_all / FPS

    ass_path = os.path.join(work, "captions.ass")
    build_ass_captions(words, ass_path)
    vid_cap = os.path.join(work, "_video_cap.mp4")
    ass_esc = ass_path.replace("\\", "/").replace(":", "\\:")
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
        "-vf", f"scale={W}:{H}:flags=lanczos,fps={FPS},ass={ass_esc},format=yuv420p",
        "-frames:v", str(n_all), "-c:v", "libx264", "-crf", "16", "-preset", "slow",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        vid_cap,
    ], check=True)

    if not args.no_fetch:
        fetch_sfx_library()
    entries = load_manifest()
    music_fp, music_rec = None, None
    for kw in ("cheerful", "happy", "ukulele", "folk", "acoustic"):
        music_fp, music_rec = pick_audio(entries, "music", kw, exclude_bad=True)
        if music_fp:
            break

    cues_spec = [
        (find_word_t(words, "loaded a sprayer", 0.2), "spray mist", 2.0, -35, "auto", "kaolin sprayer hiss"),
        (find_word_t(words, "laughed", 3.6), "crowd laugh", 1.5, -36, "auto", "neighbors laughing"),
        (find_word_t(words, "hungry moths", 5.5), "insect swarm", 2.6, -37, "auto", "moths buzzing"),
        (find_word_t(words, "tore through", 12.0), "apple crunch", 1.6, -35, "auto", "pests chewing branches"),
        (find_word_t(words, "slammed on", 23.0), "wind gust", 1.2, -35, "auto", "midair moth skid"),
        (find_word_t(words, "panicked and fled", 28.0), "insect swarm", 1.8, -36, "auto", "bug swarm retreating"),
        (find_word_t(words, "gentle rain", 34.0), "gentle rain", 2.8, -35, "auto", "summer rain rinse"),
        (find_word_t(words, "crisp red apples", 36.2), "birds singing", 1.6, -36, "auto", "sunny harvest birds"),
    ]

    foley_used = []
    credits = ["# Audio Credits (CC0 / CC BY Freesound)\n"]
    for t_s, kw, dur, lufs, off, why in cues_spec:
        fp, rec = pick_audio(entries, "foley", kw)
        if fp:
            foley_used.append((t_s, fp, dur, lufs, off, why))
            credits.append(f"- **{why}**: {rec['title']} by {rec['user']} ({rec['licence']}) — {rec['page']}\n")
    if music_rec:
        credits.append(f"- **Music Bed**: {music_rec['title']} by {music_rec['user']} ({music_rec['licence']}) — {music_rec['page']}\n")
    open(os.path.join(HERE, "CREDITS_SFX.md"), "w", encoding="utf-8").writelines(credits)

    ins = ["-i", vo_path]
    fc = ["[0:a]aresample=48000,loudnorm=I=-14.1:TP=-2.0:LRA=2.3,aresample=48000,apad[vo]"]
    mix_labels = "[vo]"
    idx = 1

    if music_fp:
        ins += ["-i", music_fp]
        fc.append(f"[{idx}:a]aresample=48000,aloop=loop=-1:size=2e9,atrim=0:{T:.3f},"
                  f"loudnorm=I=-31:TP=-9:LRA=7,aresample=48000,afade=t=in:d=1.2,"
                  f"afade=t=out:st={max(0.5, T - 2.0):.3f}:d=2.0[mu]")
        mix_labels += "[mu]"
        idx += 1

    for t_s, fp, dur, lufs, off, why in foley_used:
        ins += ["-i", fp]
        cdur = _dur(fp)
        st = loudest(fp) if off == "auto" else float(off)
        st = min(st, max(0.0, cdur - 0.35))
        use_d = min(dur, max(0.25, cdur - st))
        fo = min(0.35, use_d * 0.4)
        fc.append(
            f"[{idx}:a]aresample=48000,atrim={st:.3f}:{st + use_d:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d=0.02,afade=t=out:st={max(0.02, use_d - fo):.3f}:d={fo:.3f},"
            f"loudnorm=I={lufs}:TP=-9,aresample=48000,adelay={int(t_s * 1000)}:all=1[f{idx}]"
        )
        mix_labels += f"[f{idx}]"
        idx += 1

    n_mix = 1 + (1 if music_fp else 0) + len(foley_used)
    fc.append(f"{mix_labels}amix=inputs={n_mix}:normalize=0:duration=first,atrim=0:{T:.3f}[pre]")
    pre_wav = os.path.join(work, "_mix_pre.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y"] + ins + ["-filter_complex", ";".join(fc), "-map", "[pre]", "-ar", "48000", pre_wav], check=True)

    # Two-pass post-mix loudnorm so final MP4 hits exact YouTube Shorts -14.1 LUFS / <= -2.0 dBTP!
    p1 = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", pre_wav, "-af", "loudnorm=I=-14.1:TP=-2.0:LRA=2.3:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    m_json = re.search(r"\{[\s\S]*\}", p1)
    mixed = os.path.join(work, "_mix.wav")
    if m_json:
        js = json.loads(m_json.group(0))
        ln_f = (
            f"loudnorm=I=-14.1:TP=-2.0:LRA=2.3:linear=true:"
            f"measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
            f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:"
            f"offset={js['target_offset']},alimiter=limit=0.794:level=0"
        )
    else:
        ln_f = "loudnorm=I=-14.1:TP=-2.0:LRA=2.3,alimiter=limit=0.794:level=0"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", pre_wav, "-af", ln_f, "-ar", "48000", mixed], check=True)

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", vid_cap, "-i", mixed,
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-shortest", "-movflags", "+faststart", out_mp4,
    ], check=True)

    fz = subprocess.run(["ffmpeg", "-v", "info", "-i", out_mp4, "-vf", "freezedetect=n=0.001:d=0.2", "-map", "0:v", "-f", "null", "-"],
                        capture_output=True, text=True).stderr
    starts = re.findall(r"freeze_start: ([\d.]+)", fz)
    lu = subprocess.run(["ffmpeg", "-v", "info", "-i", out_mp4, "-af", "ebur128", "-f", "null", "-"],
                        capture_output=True, text=True).stderr
    lufs_v = re.findall(r"I:\s+(-?[\d.]+) LUFS", lu)
    print(f"ASSEMBLE DONE: {out_mp4} | frames={n_all} ({T:.2f}s) | freezes={len(starts)} | LUFS={lufs_v[-1] if lufs_v else '?'}", flush=True)


if __name__ == "__main__":
    main()
