"""w10 tween faces (user 2026-11-27: "his eyes should be animated into the next image not just switch"):
one face card per animation frame from continuous face params, instead of picking from the fixed v5 ladder.
python kit2/rick10_faces_tween.py PARAMS.json OUTDIR [sheet.png]
PARAMS.json = [{"mh":..,"brow_dy":..,"brow_tilt":..,"brow_bend":..,"eo":..,"ew":..,"arc":..}, ...]  (one per frame)
-> OUTDIR/face_0001.png ... (same card rect as the v5 faces, so they drop into the same face card)"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rick10_export as E
import rick10
from PIL import Image

P = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
hr = E.HEAD_RECT; ims = []
for i, f in enumerate(P):
    rick10.FACE.clear(); rick10.FACE.update(f)
    p = os.path.join(OUT, f"face_{i + 1:04d}.png")
    E.card(rick10.soldier_s09, {"face"}, hr["w"], hr["h"], -hr["x0"] * E.PPM, -hr["y0"] * E.PPM, p)
    if len(sys.argv) > 3:
        im = Image.open(os.path.join(E.F3, "w10_ashi_head_yp0.png")).convert("RGBA"); im.alpha_composite(Image.open(p).convert("RGBA")); ims.append(im.resize((200, 180)))
if ims:
    cols = 8; sh = Image.new("RGBA", (200 * cols, 180 * ((len(ims) + cols - 1) // cols)), "#c4baa8")
    for i, im in enumerate(ims): sh.alpha_composite(im, (200 * (i % cols), 180 * (i // cols)))
    sh.convert("RGB").save(sys.argv[3])
print("tween faces", len(P), "->", OUT)
