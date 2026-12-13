"""Camera paths for shot_render (2026-12-02). EaseTurn: like shotlib.EaseCam (each segment eases out of one key and into the
next, so a move lands and holds), but the VIEW DIRECTION turns at an even angular rate (quaternion slerp) instead of
lerping look-at points. A big pan (140 deg back to the farmer) then sweeps evenly, no whip at the end."""
from mathutils import Vector


def _smoother(t): t = max(0.0, min(1.0, t)); return t * t * t * (t * (t * 6 - 15) + 10)


class EaseTurn:
    def __init__(self, keys):
        self.k = [(float(f), Vector(l), Vector(a_), float(n)) for f, l, a_, n, *_ in keys]

    def at(self, f):
        K = self.k
        if f <= K[0][0]: return K[0][1].copy(), K[0][2].copy(), K[0][3]
        if f >= K[-1][0]: return K[-1][1].copy(), K[-1][2].copy(), K[-1][3]
        i = max(j for j in range(len(K) - 1) if K[j][0] <= f)
        (f0, l0, a0, n0), (f1, l1, a1, n1) = K[i], K[i + 1]
        u = _smoother((f - f0) / (f1 - f0))
        q0 = (a0 - l0).to_track_quat("-Z", "Y"); q1 = (a1 - l1).to_track_quat("-Z", "Y")
        d = q0.slerp(q1, u) @ Vector((0, 0, -1)); dist = (a0 - l0).length + ((a1 - l1).length - (a0 - l0).length) * u
        l = l0.lerp(l1, u)
        return l, l + d * dist, n0 + (n1 - n0) * u
