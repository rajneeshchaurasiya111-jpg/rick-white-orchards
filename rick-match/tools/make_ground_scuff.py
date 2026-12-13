"""p161b: his dirt = gently uneven clay with soft scooped DIVOTS (dark shallow dent + thin lit lip), no footprints.
assets/ground_scuff.png  : colour multiplier (128 = x1.0)    assets/ground_height.png : relief (128 = flat)
World mapping: X -6..6 m, Y 0.5..12.5 m, 4096 px."""
import math, random, sys
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter
N = 4096; X0, Y0, SZ = -6.0, 0.5, 12.0; PX = N / SZ
R = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
rng = np.random.default_rng(7)
def P(x, y): return ((x - X0) * PX, (Y0 + SZ - y) * PX)
def blobfield(n, size, rmin, rmax, amp, blur):
    a = np.zeros((size, size), np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(n):
        cx, cy = rng.uniform(0, size, 2); r = rng.uniform(rmin, rmax); s = rng.choice((-1, 1)) * rng.uniform(0.4, 1.0)
        a += s * np.exp(-(((xx - cx) / (r * 1.6)) ** 2 + ((yy - cy) / r) ** 2))
    im = Image.fromarray(gaussian_filter(a, blur)).resize((N, N), Image.BICUBIC)
    return np.array(im, np.float32) * amp
col = 128.0 + blobfield(260, 512, 4, 22, 16.0, 6)            # painted tonal blotches
hgt = 128.0 + blobfield(700, 512, 2, 10, 34.0, 2)             # gentle undulations (0.1-0.5 m bumps)
def stamp(arr, cx, cy, rx, ry, ang, amp):
    r = int(max(rx, ry) * 3) + 2; x0, y0 = int(cx) - r, int(cy) - r
    if x0 < 0 or y0 < 0 or x0 + 2 * r >= N or y0 + 2 * r >= N: return
    yy, xx = np.mgrid[0:2 * r, 0:2 * r].astype(np.float32); xx += x0 - cx; yy += y0 - cy
    ca, sa = math.cos(ang), math.sin(ang); u = xx * ca + yy * sa; v = -xx * sa + yy * ca
    arr[y0:y0 + 2 * r, x0:x0 + 2 * r] += amp * np.exp(-((u / rx) ** 2 + (v / ry) ** 2))
for _ in range(int(11 * SZ * SZ)):      # divots: a scoop dragged along one direction, lip pushed up at its far end
    x, y = R.uniform(X0, X0 + SZ), R.uniform(Y0, Y0 + SZ); cx, cy = P(x, y)
    L = R.uniform(0.10, 0.34) * PX; W = L * R.uniform(0.22, 0.40)
    ang = R.gauss(0, 0.45) + (math.pi if R.random() < 0.5 else 0)
    dep = R.uniform(18, 40)
    stamp(hgt, cx, cy, L * 0.5, W * 0.5, ang, -dep)                                  # dent
    lx, ly = cx + math.cos(ang) * L * 0.42, cy + math.sin(ang) * L * 0.42
    stamp(hgt, lx, ly, L * 0.3, W * 0.38, ang + math.pi / 2 * 0.15, dep * 0.9)      # lip
    stamp(col, cx, cy, L * 0.5, W * 0.5, ang, -dep * 0.35)                          # dent slightly darker (dug soil)
    stamp(col, lx, ly, L * 0.28, W * 0.3, ang, dep * 0.75)                            # lip catches light
for _ in range(int(10 * SZ * SZ)):       # specks
    cx, cy = P(R.uniform(X0, X0 + SZ), R.uniform(Y0, Y0 + SZ)); r = R.uniform(0.004, 0.009) * PX
    stamp(col, cx, cy, r, r * 0.6, 0, -R.uniform(10, 22))
col += 128.0 - col[N // 3:, :].mean()
Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)).save("assets/ground_scuff.png")
Image.fromarray(np.clip(hgt, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)).save("assets/ground_height.png")
print("ground maps ok")
