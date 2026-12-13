"""motion_check.py - find jerky camera motion and dead-still holds in rendered frames.

Usage:
    python -I tools/motion_check.py <frames_dir> [--fps 24] [--start N] [--end N]
                                    [--plot] [--csv] [--k-acc 4] [--k-jerk 4]
                                    [--floor-acc 12] [--floor-jerk 150] [--numpy]

Reads f0001.png, f0002.png ... (any *.png sorted by the number in the name).
For each consecutive pair it estimates the global camera motion on a
downscaled grayscale copy (long side 480 px):
  * with OpenCV: dense DIS optical flow -> median pan, median radial
    flow (zoom) and median tangential flow (roll);
  * numpy only: phase correlation for translation, log-radial FFT
    correlation for scale.
Motion is expressed in frame-widths per second (fw/s) so numbers do not
depend on resolution.  Zoom is converted to the speed of the frame edge
(0.5 * dlog(scale) fw per frame) so push-ins and pans share one unit.

Reports
  * per-frame velocity / acceleration / jerk (table for flagged frames,
    full CSV with --csv)
  * JERK spikes: |accel| or |jerk| above k x a robust baseline
  * STOP / START: speed collapses to ~0 (or rises from ~0) within 1-2
    frames instead of easing (a hard landing or a hard start)
  * DIRECTION snaps: velocity direction flips > 60 deg in one frame while
    moving
  * DEAD-STILL: >= 0.2 s where the whole image is frozen (camera AND
    characters) - a dead hold
  * CAMERA-LOCKED stretches (info only: locked shots are fine if the
    characters move)
Verdict: PASS / FIX.  Exit code 0 on PASS, 1 on FIX.
"""
import argparse
import os
import re
import sys

import numpy as np
from PIL import Image

try:
    import cv2  # noqa
    HAVE_CV2 = True
except Exception:  # pragma: no cover
    HAVE_CV2 = False

LONG_SIDE = 480


# ----------------------------------------------------------------- loading
def list_frames(d):
    out = []
    for name in os.listdir(d):
        if not name.lower().endswith('.png'):
            continue
        m = re.findall(r'(\d+)', name)
        if m:
            out.append((int(m[-1]), os.path.join(d, name)))
    out.sort()
    return out


def load_gray(path):
    im = Image.open(path)
    if im.mode in ('RGBA', 'LA'):
        bg = Image.new('RGB', im.size, (0, 0, 0))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    im = im.convert('L')
    w, h = im.size
    s = LONG_SIDE / float(max(w, h))
    im = im.resize((max(8, int(round(w * s))), max(8, int(round(h * s)))), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


# ---------------------------------------------------- numpy phase correlation
def _hann2(shape):
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1])).astype(np.float32)


def phase_corr(a, b):
    """shift (dx, dy) such that b(x) ~= a(x - d); plus peak strength."""
    w = _hann2(a.shape)
    A = np.fft.fft2((a - a.mean()) * w)
    B = np.fft.fft2((b - b.mean()) * w)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-9
    r = np.real(np.fft.ifft2(R))
    iy, ix = np.unravel_index(np.argmax(r), r.shape)
    peak = r[iy, ix]
    # sub-pixel by parabola fit
    def sub(c, m, p):
        d = (m - 2 * c + p)
        return 0.0 if abs(d) < 1e-12 else 0.5 * (m - p) / d
    H, W = r.shape
    dy = iy + sub(r[iy, ix], r[(iy - 1) % H, ix], r[(iy + 1) % H, ix])
    dx = ix + sub(r[iy, ix], r[iy, (ix - 1) % W], r[iy, (ix + 1) % W])
    if dy > H / 2:
        dy -= H
    if dx > W / 2:
        dx -= W
    return dx, dy, peak


def _logpolar_mag(img, nr=128, nt=180):
    w = _hann2(img.shape)
    F = np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * w)))
    F = np.log1p(F)
    H, W = F.shape
    cy, cx = H / 2.0, W / 2.0
    rmax = min(cy, cx)
    rs = np.exp(np.linspace(np.log(2.0), np.log(rmax - 1), nr))
    ts = np.linspace(0, np.pi, nt, endpoint=False)
    yy = (cy + np.outer(rs, np.sin(ts))).astype(int).clip(0, H - 1)
    xx = (cx + np.outer(rs, np.cos(ts))).astype(int).clip(0, W - 1)
    return F[yy, xx], np.log(rmax - 1) - np.log(2.0), nr


def scale_numpy(a, b):
    la, span, nr = _logpolar_mag(a)
    lb, _, _ = _logpolar_mag(b)
    dx, dy, _ = phase_corr(la, lb)          # dy along log-radius
    # image zoom by s scales spectrum by 1/s
    return float(np.exp(-dy * span / (nr - 1)))


# ------------------------------------------------------------ cv2 estimator
_DIS = None
_GRID = {}


def est_cv2(a, b):
    """Dense DIS optical flow, then robust (median) global motion.

    A rigid/similarity fit breaks on 3D camera moves with parallax (a pull-out
    over a field: near ground and far hills scale differently) and on frames
    where a big character dominates.  Medians over a dense flow field degrade
    gracefully: they track the dominant (background) motion and change
    smoothly when the real camera does.
    """
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a8 = (a * 255).astype(np.uint8)
    b8 = (b * 255).astype(np.uint8)
    fl = _DIS.calc(a8, b8, None)
    fx, fy = fl[..., 0], fl[..., 1]
    H, W = a.shape
    if (H, W) not in _GRID:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rx = xx - W / 2.0 + 0.5
        ry = yy - H / 2.0 + 0.5
        r2 = rx * rx + ry * ry
        m = r2 > (0.15 * W) ** 2
        _GRID[(H, W)] = (rx[m], ry[m], r2[m], m)
    rx, ry, r2, m = _GRID[(H, W)]
    tx = float(np.median(fx))
    ty = float(np.median(fy))
    ux, uy = fx[m] - tx, fy[m] - ty
    dlog = float(np.median((ux * rx + uy * ry) / r2))      # zoom per frame
    droll = float(np.median((uy * rx - ux * ry) / r2))     # roll (rad) per frame
    # agreement: share of pixels whose flow is within 1.5 px of the model
    pred_x = tx + dlog * rx - droll * ry
    pred_y = ty + dlog * ry + droll * rx
    conf = float(np.mean(np.hypot(fx[m] - pred_x, fy[m] - pred_y) < 1.5))
    return tx, ty, float(np.exp(dlog)), float(np.degrees(droll)), conf


def est_numpy(a, b):
    s = scale_numpy(a, b)
    dx, dy, pk = phase_corr(a, b)
    return dx, dy, s, 0.0, float(pk)


# ------------------------------------------------------------------ helpers
def runs(mask, min_len):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def group(idx, gap=2):
    """merge flagged indices into ranges."""
    out = []
    for i in sorted(idx):
        if out and i - out[-1][1] <= gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out



# -------------------------------------------------------------------- plot
def plot_png(path, x, vx, vy, vz, speed, amag, jmag, thr_a, thr_j, issues, title):
    """3 stacked panels (velocity, |accel|, |jerk|) drawn with PIL only."""
    from PIL import ImageDraw
    Wp, ph, pad = 1100, 170, 40
    img = Image.new('RGB', (Wp, pad + 3 * (ph + pad)), 'white')
    d = ImageDraw.Draw(img)
    d.text((10, 8), title, fill='black')
    x = np.asarray(x, float)
    x0, x1 = x.min(), x.max() + 1
    X = lambda v: 60 + (v - x0) / max(1e-9, x1 - x0) * (Wp - 80)
    panels = [
        ('velocity fw/s (black=speed, red=pan x, green=pan y, blue=zoom)',
         [(x, speed, 'black'), (x, vx, 'red'), (x, vy, 'green'), (x, vz, 'blue')], None),
        ('|accel| fw/s^2  (dashed = threshold)', [(x[1:], amag, 'firebrick')], thr_a),
        ('|jerk| fw/s^3  (dashed = threshold)', [(x[2:], jmag, 'purple')], thr_j),
    ]
    for k, (lab, series, thr) in enumerate(panels):
        top = pad + k * (ph + pad)
        allv = np.concatenate([s_[1] for s_ in series] + ([np.array([thr * 1.2])] if thr else []))
        lo, hi = min(0.0, float(allv.min())), float(allv.max()) or 1.0
        Y = lambda v: top + ph - (v - lo) / max(1e-9, hi - lo) * ph
        for a0, a1, kind, mj in issues:
            col = (255, 200, 200) if mj else (255, 235, 200)
            if 'DEAD' in kind:
                col = (215, 215, 215)
            d.rectangle([X(a0 - 0.5), top, X(a1 + 0.5), top + ph], fill=col)
        d.rectangle([60, top, Wp - 20, top + ph], outline='grey')
        d.text((62, top - 14), lab, fill='black')
        d.text((5, top - 4), '%.2f' % hi, fill='grey')
        d.text((5, top + ph - 10), '%.2f' % lo, fill='grey')
        if lo < 0:
            d.line([60, Y(0), Wp - 20, Y(0)], fill='lightgrey')
        if thr:
            for xx in range(60, Wp - 20, 12):
                d.line([xx, Y(thr), xx + 6, Y(thr)], fill='grey')
        for xs, ys, c in series:
            pts = [(X(a), Y(b)) for a, b in zip(xs, ys)]
            if len(pts) > 1:
                d.line(pts, fill=c, width=2 if c == 'black' else 1)
        for t in range(int(x0) // 24 * 24, int(x1) + 1, 24):
            if t >= x0:
                d.line([X(t), top + ph, X(t), top + ph + 4], fill='grey')
                d.text((X(t) - 8, top + ph + 5), str(t), fill='grey')
    img.save(path)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames_dir')
    ap.add_argument('--fps', type=float, default=24.0)
    ap.add_argument('--start', type=int, default=None)
    ap.add_argument('--end', type=int, default=None)
    ap.add_argument('--k-acc', type=float, default=4.0,
                    help='accel spike = |a| > k * baseline')
    ap.add_argument('--k-jerk', type=float, default=4.0)
    ap.add_argument('--floor-acc', type=float, default=12.0,
                    help='fw/s^2; 12 = 0.5 fw/s change in one frame at 24 fps')
    ap.add_argument('--floor-jerk', type=float, default=150.0, help='fw/s^3')
    ap.add_argument('--still-sec', type=float, default=0.2)
    ap.add_argument('--numpy', action='store_true', help='force numpy estimator')
    ap.add_argument('--plot', action='store_true', help='write <dir>_motion.png')
    ap.add_argument('--csv', action='store_true', help='write <dir>_motion.csv')
    args = ap.parse_args()

    frames = list_frames(args.frames_dir)
    if args.start is not None:
        frames = [f for f in frames if f[0] >= args.start]
    if args.end is not None:
        frames = [f for f in frames if f[0] <= args.end]
    if len(frames) < 6:
        print('need at least 6 frames, found', len(frames))
        return 2
    use_cv = HAVE_CV2 and not args.numpy
    fps = args.fps
    nums = [f[0] for f in frames]

    imgs = [load_gray(p) for _, p in frames]
    H, W = imgs[0].shape
    n = len(imgs) - 1
    dx = np.zeros(n); dy = np.zeros(n); sc = np.ones(n); rot = np.zeros(n)
    conf = np.zeros(n); diff = np.zeros(n); changed = np.zeros(n)
    for i in range(n):
        a, b = imgs[i], imgs[i + 1]
        r = est_cv2(a, b) if use_cv else est_numpy(a, b)
        dx[i], dy[i], sc[i], rot[i], conf[i] = r
        d = np.abs(b - a)
        diff[i] = float(np.mean(d))
        changed[i] = float(np.mean(d > 6 / 255.0))

    # velocity in frame-widths per second; zoom -> edge speed
    vx = dx / W * fps
    vy = dy / W * fps
    vz = 0.5 * np.log(sc) * fps            # frame edge moves 0.5*dlog(s) fw
    vr = np.radians(rot) * (H / W) * 0.5 * fps   # roll -> corner speed, approx
    # roll is reported but left out of the speed vector: the similarity fit's
    # roll term is the noisiest part and our cameras rarely roll.
    Vraw = np.stack([vx, vy, vz], 1)
    # median-of-3 removes single-frame estimator outliers (moving water,
    # characters crossing) but keeps real steps in velocity (hard stops).
    V = Vraw.copy()
    if n >= 3:
        V[1:-1] = np.median(np.stack([Vraw[:-2], Vraw[1:-1], Vraw[2:]]), axis=0)
    vx, vy, vz = V[:, 0], V[:, 1], V[:, 2]
    speed = np.linalg.norm(V, axis=1)
    # accel / jerk on the vector (per second^2 / ^3)
    A = np.diff(V, axis=0) * fps
    J = np.diff(A, axis=0) * fps
    amag = np.linalg.norm(A, axis=1)
    jmag = np.linalg.norm(J, axis=1)

    # Thresholds.  Units: fw/s (velocity), fw/s^2, fw/s^3.  A change of
    # 0.5 fw/s in one frame (accel 12 fw/s^2) is a visible kick at any speed;
    # the liked pull-out (clipA_1a_r5_v1 f200-240) peaks at ~4.5 fw/s^2 and
    # ~90 fw/s^3, the user-reported jerk (r6p_river_v11 f95-103) at 80+ and
    # 2000+.  The k x median term adapts to shots that are fast everywhere.
    NOISE_V = 0.01                       # fw/s: below this the camera is locked
    base_a = float(np.median(amag)) if amag.size else 0.0
    base_j = float(np.median(jmag)) if jmag.size else 0.0
    thr_a = max(args.k_acc * base_a, args.floor_acc)
    thr_j = max(args.k_jerk * base_j, args.floor_jerk)
    acc_flag = np.where(amag > thr_a)[0]
    jerk_flag = np.where(jmag > thr_j)[0]

    # hard stop: moving >= 0.15 fw/s, then < 0.05 fw/s on the very next frame
    # (a drop of >= 0.12 fw/s in one frame = no ease-out).  hard start: the
    # mirror image (no ease-in).  A 3-4 frame ease is never flagged.
    stops, starts = [], []
    for i in range(1, n):
        if speed[i - 1] >= 0.15 and speed[i] < 0.05 and speed[i - 1] - speed[i] >= 0.12:
            stops.append(i)
        if speed[i] >= 0.15 and speed[i - 1] < 0.05 and speed[i] - speed[i - 1] >= 0.12:
            starts.append(i)
    # direction snaps: heading turns > 60 deg in one frame while clearly moving
    snaps = []
    for i in range(1, n):
        if speed[i] > 0.15 and speed[i - 1] > 0.15:
            c = np.dot(V[i], V[i - 1]) / (np.linalg.norm(V[i]) * np.linalg.norm(V[i - 1]) + 1e-9)
            if c < 0.5:
                snaps.append(i)

    # dead-still: camera locked AND (almost) no pixel changes, >= still_sec
    still_len = max(2, int(np.ceil(args.still_sec * fps)))
    dead = runs((changed < 0.002) & (speed < NOISE_V), still_len - 1)
    cam_locked = runs(speed < NOISE_V, int(fps))     # info only

    # ---------- report
    def fr(i):            # transition index i -> frame number of the 2nd frame
        return nums[i + 1]

    print('motion_check  %s' % args.frames_dir)
    print('frames %d..%d (%d)  fps %.0f  estimator %s  analysis %dx%d' % (
        nums[0], nums[-1], len(nums), fps, 'opencv DIS dense flow' if use_cv else 'numpy phase-corr', W, H))
    print('speed fw/s: median %.3f  p95 %.3f  max %.3f @f%d' % (
        np.median(speed), np.percentile(speed, 95), speed.max(), fr(int(speed.argmax()))))
    print('accel fw/s^2: median %.2f  max %.2f   jerk fw/s^3: median %.1f  max %.1f' % (
        base_a, amag.max(), base_j, jmag.max()))
    print('thresholds: accel > %.1f   jerk > %.0f   (k x median or floor, whichever is higher)' % (thr_a, thr_j))

    flagged = set()
    for i in acc_flag:
        flagged.update([i, i + 1])
    for i in jerk_flag:
        flagged.update([i + 1])
    flagged.update(stops); flagged.update(starts); flagged.update(snaps)

    issues = []          # (first frame, last frame, kinds, major?)
    for a0, a1 in group(flagged, gap=2):
        kinds = []
        if any(a0 <= i <= a1 or a0 <= i + 1 <= a1 for i in acc_flag):
            kinds.append('ACCEL')
        if any(a0 <= i + 1 <= a1 for i in jerk_flag):
            kinds.append('JERK')
        if any(a0 <= i <= a1 for i in stops):
            kinds.append('HARD-STOP')
        if any(a0 <= i <= a1 for i in starts):
            kinds.append('HARD-START')
        if any(a0 <= i <= a1 for i in snaps):
            kinds.append('DIR-SNAP')
        major = bool(set(kinds) & {'ACCEL', 'HARD-STOP', 'HARD-START'}) or \
            ('JERK' in kinds and 'DIR-SNAP' in kinds)
        peak = max(amag[max(0, a0 - 1):min(len(amag), a1 + 1)].max(initial=0), 0)
        issues.append((fr(a0), fr(a1), '+'.join(kinds) + '  (peak accel %.0f)' % peak, major))
    for s0, s1 in dead:
        issues.append((nums[s0], nums[s1 + 1], 'DEAD-STILL %.2fs' % ((s1 - s0 + 2) / fps), True))
    issues.sort()

    print()
    if issues:
        print('FLAGGED  (FIX = must fix, check = look at it)')
        for a, b, k, mj in issues:
            print('  %-5s f%04d-f%04d  %s' % ('FIX' if mj else 'check', a, b, k))
    else:
        print('FLAGGED: none')
    if cam_locked:
        print('camera locked (info, fine if characters move): ' +
              ', '.join('f%d-f%d' % (nums[a], nums[b + 1]) for a, b in cam_locked))

    # table around flagged frames
    # (rows of the FIX ranges, max 36 lines; --csv has every frame)
    rows = set()
    idx_of = {fr(i): i for i in range(n)}
    for a, b, k, mj in issues:
        if mj and a in idx_of and b in idx_of:
            rows.update(range(max(0, idx_of[a] - 2), min(n, idx_of[b] + 3)))
    rows = sorted(rows)[:36]
    if rows:
        print()
        print('  frame   vx      vy      zoom    speed   |acc|   |jerk|  diff    ')
        for i in sorted(rows):
            a = amag[i - 1] if 0 < i <= len(amag) else 0
            j = jmag[i - 2] if 1 < i <= len(jmag) + 1 else 0
            mark = ' <' if i in flagged else ''
            print('  f%04d %+.3f  %+.3f  %+.3f  %.3f   %6.2f  %6.1f  %.4f%s' % (
                fr(i), vx[i], vy[i], vz[i], speed[i], a, j, diff[i], mark))

    bad = [x for x in issues if x[3]]
    verdict = 'FIX' if bad else 'PASS'
    print()
    print('VERDICT: %s  (%d to fix, %d to check)' % (verdict, len(bad), len(issues) - len(bad)))

    base = os.path.normpath(args.frames_dir)
    tag = ''
    if args.start is not None or args.end is not None:
        tag = '_f%s-%s' % (args.start or nums[0], args.end or nums[-1])
    if args.csv:
        p = base + tag + '_motion.csv'
        with open(p, 'w') as f:
            f.write('frame,vx,vy,vzoom,vroll,speed,acc,jerk,imgdiff,changed,conf\n')
            for i in range(n):
                a = amag[i - 1] if 0 < i <= len(amag) else 0
                j = jmag[i - 2] if 1 < i <= len(jmag) + 1 else 0
                f.write('%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.4f,%.3f,%.5f,%.4f,%.3f\n' % (
                    fr(i), vx[i], vy[i], vz[i], vr[i], speed[i], a, j, diff[i], changed[i], conf[i]))
        print('csv  ->', p)
    if args.plot:
        p = base + tag + '_motion.png'
        plot_png(p, [fr(i) for i in range(n)], vx, vy, vz, speed, amag, jmag,
                 thr_a, thr_j, issues, '%s  %s' % (os.path.basename(base), verdict))
        print('plot ->', p)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
