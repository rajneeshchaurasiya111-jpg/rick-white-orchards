"""paint soft form shading onto the flat head drawings (kit2/tex/<n>_head.png -> kit2/flat/<n>_head.png):
light from the upper left, a gentle darker band inside the rim on the lower right, a faint cool edge line on the right"""
import os, sys, json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
H = os.path.dirname(os.path.abspath(__file__))
def paint(n):
    im = np.asarray(Image.open(os.path.join(H, "tex", f"{n}_head.png")).convert("RGBA"), float)
    rgb, a = im[..., :3], im[..., 3]
    cream = (a > 200) & (rgb.sum(-1) > 450)                     # the skin area (not ink/hair)
    filled = nd.binary_fill_holes(a > 127)
    ys, xs = np.where(filled); cy, cx = ys.mean(), xs.mean(); R = (np.ptp(xs) + np.ptp(ys)) / 4
    Y, X = np.mgrid[0:a.shape[0], 0:a.shape[1]]; dx, dy = (X - cx) / R, (Y - cy) / R
    din = nd.distance_transform_edt(filled) / R                  # 0 at the silhouette .. ~1 at the centre
    light = 1.0 + 0.045 * np.clip(-(dx * 0.6 + dy * 0.8), -1, 1)   # upper-left brighter, lower-right dimmer
    edge = np.clip(1 - din / 0.22, 0, 1) ** 1.6                  # band just inside the rim
    lr = np.clip((dx * 0.55 + dy * 0.85) * 0.5 + 0.5, 0, 1)     # strongest lower-right
    shade = 1 - 0.13 * edge * lr
    k = (light * shade)[..., None]
    out = rgb.copy(); out[cream] = np.clip(rgb[cream] * k[cream], 0, 255)
    # faint cool line just inside the rim on the right (moon/sky reflection his heads show)
    line = cream & (din < 0.07) & (din > 0.03) & (dx > 0.35) & (dy < 0.4)
    w = np.clip((dx - 0.35) / 0.3, 0, 1)[line] * 0.45
    out[line] = out[line] * (1 - w[:, None]) + np.array([235, 242, 255]) * w[:, None]
    res = np.dstack([out, a]).clip(0, 255).astype(np.uint8)
    Image.fromarray(res, "RGBA").save(os.path.join(H, "flat", f"{n}_head.png"))
for n in (sys.argv[1:] or [k for k in json.load(open(os.path.join(H, "flat", "flat.json"))) if not k.startswith("_")]): paint(n); print("head painted", n)
