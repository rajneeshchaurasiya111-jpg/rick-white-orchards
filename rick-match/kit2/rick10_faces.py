"""w10 anim: the S09 soldier's face variants for the laugh cycle (same card rect as his exported face, so they swap 1:1).
python kit2/rick10_faces.py  -> flat3/w10_ashi_face_<key>_yp0.png + a contact sheet world/w10_s09/faces_sheet.png"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rick10_export as E
import rick10
from PIL import Image

VARIANTS = {}   # w10 anim v2: a smooth ladder of mouth openings (picked per frame), each also as a blink
for k in range(10):
    mh = 0.48 + 0.06 * k; bd = 0.05 * (mh - 0.75)
    VARIANTS[f"m{k}"] = dict(mh=mh, brow_dy=bd); VARIANTS[f"b{k}"] = dict(mh=mh, brow_dy=bd, blink=1.0)

if __name__ == "__main__":
    hr = E.HEAD_RECT; out = []
    for k, f in VARIANTS.items():
        rick10.FACE.clear(); rick10.FACE.update(f)
        p = os.path.join(E.F3, f"w10_ashi_face_{k}_yp0.png")
        E.card(rick10.soldier_s09, {"face"}, hr["w"], hr["h"], -hr["x0"] * E.PPM, -hr["y0"] * E.PPM, p)
        hp = os.path.join(E.F3, "w10_ashi_head_yp0.png")
        im = Image.open(hp).convert("RGBA"); im.alpha_composite(Image.open(p).convert("RGBA")); out.append(im.resize((300, 270)))
        print("face", k)
    sh = Image.new("RGBA", (300 * 10, 540), "#c4baa8")
    for i, im in enumerate(out): sh.alpha_composite(im, (300 * (i // 2), 270 * (i % 2)))
    sh.convert("RGB").save(os.path.join(HERE, "..", "world", "w10_s09", "faces_sheet.png"))
