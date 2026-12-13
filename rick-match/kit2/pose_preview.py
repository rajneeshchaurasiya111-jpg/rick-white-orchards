"""w9: a quick 2D preview of one posed flat character (no Blender): the same cards, painted limbs, upper-body roll and
head roll that cast_shots.py builds, composited flat. KIT_FLAT=flat3 python kit2/pose_preview.py <name> <pose> <expr> <out.png> [json kw]
The bomb is drawn as a black disc at the pose's hold point."""
import os, sys, json, math
os.environ.setdefault("KIT_FLAT", "flat3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw
import puppet2d as P2, poses as PO

nm, pname, ex, out = sys.argv[1:5]; kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
PPM = 420.0; X0, X1, Z0, Z1 = -1.0, 1.0, -0.05, 2.0
W, H = int((X1 - X0) * PPM), int((Z1 - Z0) * PPM)
def px(x, z): return ((x - X0) * PPM, (Z1 - z) * PPM)

pz = PO.pose(pname, nm, None, **{k: v for k, v in kw.items() if k not in ("hat", "size", "headyaw")})
cards, _ = P2.cards(nm, None, kw.get("yaw", 0), kw.get("hat"), kw.get("headyaw"))
tmp = os.path.join(os.path.dirname(out), "_pp"); os.makedirs(tmp, exist_ok=True)
pj = os.path.join(tmp, "pose.json"); json.dump(dict(arms=pz["arms"], legs=pz["legs"], props=pz["props"]), open(pj, "w"))
pa, pl = os.path.join(tmp, "arms.png"), os.path.join(tmp, "legs.png")
os.environ["POSE_JSON"] = pj
pose = P2.rest_pose(nm, None); pose["props"] = pz["props"]; pose["toes"] = pz.get("toes")
pose["arms"] = {int(k): v for k, v in pz["arms"].items()}; pose["legs"] = {int(k): v for k, v in pz["legs"].items()}
ra, rl = P2.paint_limbs(nm, pose, pa, pl, None)

items = []   # (layer, png, rect, group)
for c in cards:
    if c["part"].startswith("face_") and c["part"] != "face_" + ex: continue
    grp = "head" if c["part"].startswith(("head", "face_", "hat", "knot")) else ("upper" if c["part"] == "body" else "base")
    items.append((c["layer"], os.path.join(P2.D, c["png"]), (c["x0"], c["z0"], c["w"], c["h"]), grp))
items.append((P2.LAYER["arms"], pa, (ra["x0"], ra["z0"], ra["w"], ra["h"]), "base"))
items.append((P2.LAYER["legs"], pl, (rl["x0"], rl["z0"], rl["w"], rl["h"]), "base"))
roll, hroll = pz["roll"] or 0.0, pz.get("head_roll", 0.0) if pz["roll"] else 0.0
piv, neck = pz["piv"], pz["neck"]

C = Image.new("RGBA", (W, H), (200, 196, 188, 255))
d = ImageDraw.Draw(C); gx, gy = px(0, 0); d.line((0, gy, W, gy), fill=(120, 110, 100), width=2)
for layer, png, (x0, z0, w, h), grp in sorted(items, key=lambda t: -t[0]):
    im = Image.open(png).convert("RGBA").resize((max(1, int(w * PPM)), max(1, int(h * PPM))), Image.LANCZOS)
    cx, cz = x0 + w / 2, z0 + h / 2; ang = 0.0
    if grp in ("upper", "head"):
        cx, cz = PO._rot((cx, cz), roll, piv); ang += roll
        if grp == "head" and hroll:
            nk = PO._rot(tuple(neck), roll, piv); cx, cz = PO._rot((cx, cz), hroll, nk); ang += hroll
        cz -= pz.get("drop", 0.0)
    if ang: im = im.rotate(ang, resample=Image.BICUBIC, expand=True)
    X, Y = px(cx, cz); C.alpha_composite(im, (int(X - im.width / 2), int(Y - im.height / 2)))
if pz["hold"]:
    r = 0.075 / 0.62 * PPM; X, Y = px(*pz["hold"]); d = ImageDraw.Draw(C); d.ellipse((X - r, Y - r, X + r, Y + r), fill=(12, 12, 16, 255))
C.convert("RGB").save(out); print("preview", out)
