"""w10 v5 (user: "the people all have the same face"): the S09 soldier's full-face ladder - eyes AND brows AND mouth change.
keys: s<k> smug (his look), w<k> wide (delight), c<k> crinkle (laughing hard, eyes shut), b<k> blink; k = mouth 0..9.
python kit2/rick10_faces_v5.py -> flat3/w10_ashi_face_v5<key>_yp0.png + world/w10_s09/faces_v5_sheet.png"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rick10_export as E
import rick10
from PIL import Image
V = {}
for k in range(13):   # 10-12: the big belly-laugh openings
    mh = 0.48 + 0.06 * k; bd = 0.05 * (mh - 0.75)
    V[f"s{k}"] = dict(mh=mh, brow_dy=bd)
    V[f"w{k}"] = dict(mh=mh, brow_dy=0.09 + bd, brow_tilt=0.03, eyes="wide")
    V[f"c{k}"] = dict(mh=mh, brow_dy=0.07 + bd, brow_tilt=0.05, brow_bend=0.06, eyes="crinkle")
    V[f"b{k}"] = dict(mh=mh, brow_dy=bd, blink=1.0)
if __name__ == "__main__":
    hr = E.HEAD_RECT; out = []
    for key, f in V.items():
        rick10.FACE.clear(); rick10.FACE.update(f)
        p = os.path.join(E.F3, f"w10_ashi_face_v5{key}_yp0.png")
        E.card(rick10.soldier_s09, {"face"}, hr["w"], hr["h"], -hr["x0"] * E.PPM, -hr["y0"] * E.PPM, p)
        if key[1:] in ("0", "5", "12"):
            im = Image.open(os.path.join(E.F3, "w10_ashi_head_yp0.png")).convert("RGBA"); im.alpha_composite(Image.open(p).convert("RGBA")); out.append(im.resize((240, 216)))
    sh = Image.new("RGBA", (240 * 3, 216 * 4), "#c4baa8")
    for i, im in enumerate(out): sh.alpha_composite(im, (240 * (i // 4), 216 * (i % 4)))
    sh.convert("RGB").save(os.path.join(HERE, "..", "world", "w10_s09", "faces_v5_sheet.png")); print("faces", len(V))
