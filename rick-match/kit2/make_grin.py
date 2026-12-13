"""w7: a 'grin' face (S09: half-lidded smug eyes + a big open laugh), built from the character's own smug + happy faces."""
import sys, os
from PIL import Image
F2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flat2")
for nm in sys.argv[1:]:
    sm = Image.open(os.path.join(F2, f"{nm}_face_smug.png")).convert("RGBA"); hp = Image.open(os.path.join(F2, f"{nm}_face_happy.png")).convert("RGBA")
    W, H = sm.size; a = sm.split()[3]
    # find the mouth band: the lowest ink rows in the happy face
    hb = hp.split()[3].point(lambda v: 255 if v > 40 else 0); bb = hb.getbbox(); y_m = int(bb[1] + (bb[3] - bb[1]) * 0.62)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0)); out.alpha_composite(sm.crop((0, 0, W, y_m)), (0, 0))
    mouth = hp.crop((0, y_m, W, H)); mb = mouth.getbbox()
    m = mouth.crop(mb); s = 1.35; m = m.resize((int(m.width * s), int(m.height * s)), Image.LANCZOS)
    # inside the mouth: teeth along the top, a pink tongue at the bottom (ink rim kept)
    from PIL import ImageFilter, ImageDraw
    inner = m.split()[3].point(lambda v: 255 if v > 128 else 0).filter(ImageFilter.MinFilter(int(max(5, m.height * 0.09)) | 1))
    ib = inner.getbbox(); col = Image.new("RGBA", m.size, (0, 0, 0, 0)); d = ImageDraw.Draw(col)
    th = int((ib[3] - ib[1]) * 0.2); d.rectangle((0, ib[1], m.width, ib[1] + th), fill=(246, 242, 232, 255))
    for k in range(1, 4): x = ib[0] + (ib[2] - ib[0]) * k // 4; d.line((x, ib[1], x, ib[1] + th), fill=(30, 22, 26, 255), width=max(2, m.width // 90))
    d.ellipse((ib[0] + (ib[2] - ib[0]) * 0.22, ib[1] + (ib[3] - ib[1]) * 0.55, ib[0] + (ib[2] - ib[0]) * 0.78, ib[3] + (ib[3] - ib[1]) * 0.35), fill=(236, 116, 128, 255))
    col.putalpha(Image.fromarray(__import__("numpy").minimum(__import__("numpy").array(col.split()[3]), __import__("numpy").array(inner))))
    m.alpha_composite(col)
    cx = (mb[0] + mb[2]) // 2; out.alpha_composite(m, (cx - m.width // 2, y_m + mb[1] - 4))
    out.save(os.path.join(F2, f"{nm}_face_grin.png")); print(nm, "grin", y_m, mb)
