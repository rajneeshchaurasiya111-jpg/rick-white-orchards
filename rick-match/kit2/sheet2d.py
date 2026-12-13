"""2D assembly preview of the flat cast (body, face/head, arms, hat order) with simple stroke limbs"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import limbs2d as L2
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "flat2"); PPM = 1600; SC = 0.5
meta = json.load(open(os.path.join(D, "parts.json"))); expr = sys.argv[1] if len(sys.argv) > 1 else "calm"
names = [n for n in meta if not n.startswith("_")]
GAP = 0.78; Wm = GAP * len(names) + 0.4; Hm = 2.05
sheet = Image.new("RGBA", (int(Wm * PPM * SC), int(Hm * PPM * SC)), (58, 66, 92, 255))
def put(png, cx, ztop_y, x0, y0):   # place image whose top-left is at (cx + x0, ground - (z) ...)
    im = Image.open(os.path.join(D, png)).convert("RGBA"); im = im.resize((int(im.width * SC), int(im.height * SC)), Image.LANCZOS)
    sheet.alpha_composite(im, (int((cx + x0) * PPM * SC), int((ztop_y + y0) * PPM * SC)))
def Y(z): return Hm - 0.1 - z     # metres down from the sheet top
dr = ImageDraw.Draw(sheet)
def stroke(pts, w, side=-1):
    q = [(x * PPM * SC, y * PPM * SC) for x, y in pts]
    if len(q) == 3: q = [q[0], q[1], q[1], q[2]]
    sheet.alpha_composite(L2.noodle(sheet.size, q, w * PPM * SC, sheen_side=side))
for i, n in enumerate(names):
    m = meta[n]; S = m["S"]; cx = 0.4 + GAP * i + GAP / 2
    legs, Hb, R = S["legs"], S["H"], S["R"]; Wh, Hh = S["head"]
    for sx in (-1, 1): stroke([(cx + sx * 0.06, Y(legs + 0.06)), (cx + sx * 0.068, Y(legs * 0.66)), (cx + sx * 0.074, Y(legs * 0.33)), (cx + sx * 0.078, Y(0.02))], 0.032, sx)
    for sx in (-1, 1): put(meta["_foot"]["png"], cx + sx * 0.085, Y(0.02), meta["_foot"]["x0"], meta["_foot"]["y0"])
    b = m["body"]; put(b["png"], cx, Y(legs + Hb), b["x0"], b["y0"])
    hz = legs + Hb + Hh * 0.5 - Hh * 0.10; h = m["head"]
    put(h["png"], cx, Y(hz), h["x0"], h["y0"]); put(m["faces"][expr], cx, Y(hz), h["x0"], h["y0"])
    zs = legs + Hb - 0.13
    for sx in (-1, 1):
        ap = L2.arm_rest(sx, R, zs); pts = [(cx + x, Y(z)) for x, z in ap]
        stroke(pts, 0.032, -sx); hd = pts[-1]; put(meta["_hand"]["png"], hd[0], hd[1], meta["_hand"]["x0"], meta["_hand"]["y0"])
    top = hz + Hh / 2
    if m.get("knot"): put(m["knot"]["png"], cx, Y(top - 0.035), m["knot"]["x0"], m["knot"]["y0"])
    if m.get("hat"): put(m["hat"]["png"], cx, Y(top - 0.13), m["hat"]["x0"], m["hat"]["y0"])
sheet.save(sys.argv[2] if len(sys.argv) > 2 else os.path.join(H, "sheet2d.png"))
