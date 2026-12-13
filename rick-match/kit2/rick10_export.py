"""w10: export the hand-drawn cast (rick10.py soldier + rick10_cast.py roles) into the puppet card set kit2/flat3, the same
contract cast8.export writes (v8 schema, one yaw '0' for now): <name>_body/head/face_<ex>/hat_yp0.png + _n normals + <name>.json,
then merged into flat3/parts.json (a backup is kept). Limbs are not exported: puppet2d paints them per frame.
python kit2/rick10_export.py [name ...]"""
import os, sys, json, shutil, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import vec; vec.SS = 2
from vec import Canvas
from rick10 import soldier_s09
from rick10_cast import captain, court, general, redcap, ashi_b
from flat_paint import normal_map

F3 = os.path.join(HERE, "flat3"); PPM = 900.0; HEADW = 0.54; U = HEADW / 2   # metres per head unit
HEAD_RECT = dict(x0=-0.5, y0=-0.5, w=1.0, h=0.9); HAT_RECT = dict(x0=-0.66, y0=-1.15, w=1.32, h=1.45)
TOP = 0.8   # the puppet puts the head centre 0.4 head heights (0.8 units) above the body top
# name: (draw fn, body centre x, body half width, body top, body bottom, feet y, the drawn face's expression, role)  - head units
CAST = {"w10_ashi": (soldier_s09, 0.08, 0.6, 0.98, 2.8, 4.62, "laugh", "ashigaru"),
        "w10_captain": (captain, 0.61, 0.92, 0.72, 2.84, 5.06, "scared", "captain"),
        "w10_court": (court, 0.0, 0.68, 0.86, 2.88, 4.82, "deadpan", "court"),
        "w10_general": (general, 0.0, 0.86, 0.95, 2.92, 5.0, "smug", "general"),
        "w10_redcap": (redcap, 0.265, 1.0, 0.8, 3.15, 5.2, "shout_o", "redcap"),
        "w10_ashib": (ashi_b, -0.53, 0.97, 0.7, 2.48, 4.5, "grin_star", "ashigaru_b")}


def card(fn, want, w_m, h_m, ox, oy, path, nrad=None):
    cv = Canvas(int(round(w_m * PPM)), int(round(h_m * PPM))); cv.want = set(want)
    fn(cv, ox, oy, U * PPM)
    im = cv.out(); im.save(path)
    if nrad: normal_map(np.asarray(im, float)[..., 3] / 255.0, path[:-4] + "_n.png", rad=nrad)


def export(name):
    fn, bx, hw, bt, bb, ft, ex, role = CAST[name]; tag = "yp0"
    S = dict(role=role, R=U * hw * 0.9, D=HEADW * 1.5, H=(bb - TOP) * U, head=[HEADW, HEADW], legs=(ft - bb) * U, hat=None, hat8="w10", bodyw=hw * 0.95, v10=True)
    rec = {}
    yt, yb = bt - 0.35, bb + 0.35; mx = hw + 0.3
    br = dict(x0=-mx * U, y0=(yt - TOP) * U, w=2 * mx * U, h=(yb - yt) * U)
    p = f"{name}_body_{tag}.png"; card(fn, {"body"}, br["w"], br["h"], (mx - bx) * U * PPM, -yt * U * PPM, os.path.join(F3, p), 0.05 * PPM); rec["body"] = dict(png=p, **br)
    hr = HEAD_RECT
    p = f"{name}_head_{tag}.png"; card(fn, {"head"}, hr["w"], hr["h"], -hr["x0"] * PPM, -hr["y0"] * PPM, os.path.join(F3, p), 0.06 * PPM); rec["head"] = dict(png=p, **hr)
    rec["faces"] = {}
    p = f"{name}_face_{ex}_{tag}.png"; card(fn, {"face"}, hr["w"], hr["h"], -hr["x0"] * PPM, -hr["y0"] * PPM, os.path.join(F3, p))
    for e in (ex, "neutral"): rec["faces"][e] = p   # w10: one drawn face per role for now; the expression set comes next
    p = f"{name}_hat_{tag}.png"; card(fn, {"hat"}, HAT_RECT["w"], HAT_RECT["h"], -HAT_RECT["x0"] * PPM, -HAT_RECT["y0"] * PPM, os.path.join(F3, p), 0.04 * PPM)
    rec["hat"] = dict(png=p, rel="head", **HAT_RECT)
    meta = dict(S=S, yaws={"0": rec}, body=rec["body"], head=rec["head"], faces=rec["faces"], hat=rec["hat"], knot=None, v=8)
    json.dump(meta, open(os.path.join(F3, f"{name}.json"), "w"), indent=1); print("exported", name, flush=True)


def merge(names):
    pj = os.path.join(F3, "parts.json"); bak = os.path.join(F3, "parts_pre_w10.json")
    if not os.path.exists(bak): shutil.copy(pj, bak)
    allp = json.load(open(pj))
    for n in names: allp[n] = json.load(open(os.path.join(F3, f"{n}.json")))
    json.dump(allp, open(pj, "w"), indent=1); print("parts", list(allp))


if __name__ == "__main__":
    names = sys.argv[1:] or list(CAST)
    for n in names: export(n)
    merge(names)
