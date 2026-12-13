"""Rig parts painter (runs outside Blender: python -I rig/toonparts.py ...).
Every character is ONE rig (rig/toonrig.py). This paints what hangs on its bones, in the passed hand-drawn style (chars/cast.py):
  body.png  the clothes/torso (+ coat tails), pivot at the hips          -> rides the spine bone (lean, squash/stretch)
  head.png  head + hair, centred on the head centre                     -> rides the head bone
  hat.png   the hat, same centre                                        -> rides the hat bone (lags and pops)
  faces     eyes/brows/mouth/moustache painted per frame from the face controls, same canvas as head.png
Arms and legs are NOT painted: the rig draws them as live ink strokes that follow its bones.
  python -I rig/toonparts.py parts he hand1 ...        -> rig/parts/<role>/...
  python -I rig/toonparts.py faces jobs.json [-j 8]   -> rig/faces/<role>/<key>.png (skips ones already painted)"""
import os, sys, json, math, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); STORY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(STORY, "chars")); sys.path.insert(0, STORY); sys.path.insert(0, os.path.abspath(os.path.join(STORY, "..", "..", "kit2")))
import vec
vec.SS = 2
from vec import Canvas
import cast
from rick10 import Pen, head as head_shape
from flat_paint import normal_map

R_DEF = 160
PARTS = os.path.join(HERE, "parts"); FACES = os.path.join(HERE, "faces")
HEAD_C = 4.0      # head/face canvas: HEAD_C*R square, centred on the head centre
HAT_W, HAT_H, HAT_CY = 4.6, 5.4, 3.7   # hat canvas (top hats are tall); head centre at (W/2, HAT_CY) in R


def spec_of(role):
    if role in cast.ROLES: return cast.ROLES[role]
    return cast.trader(int(role[1:])) if role[0] == "t" else cast.extra(int(role[1:]))


def geom(sp):
    """the rig's rest skeleton in painter head units (head centre 0,0; y down) for this outfit"""
    bw = sp.get("bodyw", 0.62); bh = sp.get("bodyh", 2.05); bx = sp.get("bodyx", 0.08); y0 = 0.78; y1 = y0 + bh
    x0, x1 = bx - bw, bx + bw
    return dict(bw=bw, bh=bh, bx=bx, y0=y0, y1=y1, x0=x0, x1=x1, feet=y1 + 2.05, hips=(bx, y1 - 0.2), neck=(bx * 0.5, y0),
                shL=(x0 + 0.15, y0 + 0.4), shR=(x1 - 0.15, y0 + 0.4), hipL=(bx - 0.28, y1 - 0.2), hipR=(bx + 0.3, y1 - 0.2),
                headk=sp.get("headk", 1.0))


def _save(cv, path, R, nrm=True):
    im = cv.out(); im.save(path)
    if nrm: normal_map(np.asarray(im, float)[..., 3] / 255.0, path[:-4] + "_n.png", rad=0.08 * R)


def head_pen(cv, sp, R, cx, cy): return Pen(cv, cx, cy, R * sp.get("headk", 1.0))


def paint_head(sp, R, path):
    S = HEAD_C * R; cv = Canvas(S, S); hp = head_pen(cv, sp, R, S / 2, S / 2)
    if (sp.get("hat") in ("top", "bowler", "cowboy", "straw", "flat", "cap") or sp.get("big_hair")) and sp.get("hair_back"):
        hp.blob(sp["hair_back"], sp.get("hair", "#2a2024"))
    m = head_shape(hp)
    if sp.get("hair_front"): hp.blob(sp["hair_front"], sp.get("hair", "#2a2024"), clip=m, n=10)
    _save(cv, path, R)


def paint_face(sp, R, fp, path):
    S = HEAD_C * R; cv = Canvas(S, S); hp = head_pen(cv, sp, R, S / 2, S / 2)
    cv.on = False; m = head_shape(hp); cv.on = True          # the head's mask only (to clip the cheeks / stubble)
    cast.face(hp, m, sp, fp)
    if sp.get("beard"):
        c = sp.get("hair", "#2a2024")
        hp.shape([(-0.95, 0.2), (-0.7, 0.55), (-0.3, 0.62), (0.3, 0.6), (0.7, 0.52), (0.95, 0.2), (0.88, 0.6), (0.6, 0.92), (0.0, 1.05), (-0.6, 0.92), (-0.88, 0.6)], c, lw=0.035, n=10)
    cv.out().save(path)


def paint_hat(sp, R, path):
    if not sp.get("hat"): return False
    cv = Canvas(HAT_W * R, HAT_H * R); hp = head_pen(cv, sp, R, HAT_W * R / 2, HAT_CY * R)
    cast.hat(hp, sp, 0.0); _save(cv, path, R); return True


BODY_W, BODY_H, BODY_OY = 6.0, 5.0, -0.35   # body canvas (R units); head centre sits at (W/2, BODY_OY) - above the canvas


def paint_body(sp, R, path):
    cv = Canvas(BODY_W * R, BODY_H * R); cv.want = {"body"}
    cast.person(cv, BODY_W * R / 2, BODY_OY * R, R, sp, dict(face=cast.EXPR["smirk"]))
    _save(cv, path, R)


def paint_tails(sp, R, path):
    """r3d: the coat tails alone (same canvas as body.png) - hung BEHIND the legs on their own swinging part"""
    if sp.get("coat_kind") not in ("duster", "frock"): return False
    cv = Canvas(BODY_W * R, BODY_H * R); cv.want = {"tails"}
    cast.person(cv, BODY_W * R / 2, BODY_OY * R, R, sp, dict(face=cast.EXPR["smirk"]))
    _save(cv, path, R); return True


def parts(role, R=R_DEF):
    sp = spec_of(role); d = os.path.join(PARTS, role); os.makedirs(d, exist_ok=True)
    paint_body(sp, R, os.path.join(d, "body.png")); paint_head(sp, R, os.path.join(d, "head.png"))
    has_hat = paint_hat(sp, R, os.path.join(d, "hat.png")); has_tails = paint_tails(sp, R, os.path.join(d, "tails.png"))
    g = geom(sp)
    meta = dict(role=role, R=R, geom=g, has_hat=has_hat, has_tails=has_tails, colors=dict(sleeve=sp.get("coat") or sp.get("shirt", "#c8b89a"), legs=sp.get("base", "#3a3240")), head_c=HEAD_C, hat=dict(w=HAT_W, h=HAT_H, cy=HAT_CY),
                body=dict(w=BODY_W, h=BODY_H, oy=BODY_OY), coat_kind=sp.get("coat_kind"))
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print("parts", role, flush=True); return meta


def face_key(fp):
    """quantised face controls -> a stable file key (same face = same file, painted once)"""
    q = {k: (round(v / 0.02) * 0.02 if isinstance(v, float) else v) for k, v in sorted(fp.items())}
    return hashlib.md5(json.dumps(q, sort_keys=True).encode()).hexdigest()[:14], q


def _face_job(job):
    role, key, fp, R = job
    p = os.path.join(FACES, role, key + ".png")
    if os.path.exists(p): return 0
    os.makedirs(os.path.dirname(p), exist_ok=True); paint_face(spec_of(role), R, fp, p + ".tmp.png"); os.replace(p + ".tmp.png", p); return 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "parts":
        for r in a[1:]: parts(r)
    elif a[0] == "faces":
        jobs = json.load(open(a[1])); nj = int(a[a.index("-j") + 1]) if "-j" in a else 8
        todo = []; seen = set()
        for j in jobs:
            k = (j["role"], j["key"])
            if k in seen or os.path.exists(os.path.join(FACES, j["role"], j["key"] + ".png")): continue
            seen.add(k); todo.append((j["role"], j["key"], j["fp"], j.get("R", R_DEF)))
        print("faces to paint", len(todo), flush=True)
        from multiprocessing import Pool
        with Pool(nj) as pool:
            n = 0
            for i, r in enumerate(pool.imap_unordered(_face_job, todo)):
                n += r
                if i % 25 == 0: print("  faces", i, "/", len(todo), flush=True)
        print("faces done", n, flush=True)
