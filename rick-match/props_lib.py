"""props_lib.py - camp props matching the rick-match reference frame (forensics/t300_full.png).

Blender 5.3 / Cycles. Import from any build script:
    import sys; sys.path.insert(0, r"/data/user/0/ai.antigem/files/home/.gemini/antigravity-cli/scratch/rick-window-tax/rick-match"); import props_lib as P
    P.tent_ridge((3, 12, 0), rot_z=0.3)

Conventions
  * real-world metres, ground is z = 0, every prop stands on z = 0 at `loc`
  * a prop's front faces -Y (toward a camera placed at -Y), X is to the right
  * every public function returns the root Empty; all parts are parented to it
    (move / rotate / scale the root to place the prop)
  * colours are given as sRGB hex strings and can be changed per call (color=...)
  * textures: Poly Haven CC0 maps in assets/<id>/ (Diffuse/nor_gl/Rough/Displacement).
    Code-built meshes get proper UVs in metres; texture colour is normalised and
    re-tinted, so colour can be changed without touching the textures.
  * real CC0 assets are used where one matches the reference shape:
    stool (chinese_stool), big_jar (ceramic_vase_02), lantern (Lantern_01),
    chest (wooden_crate_01), optional rock_07 / stone_01 stones in fire_ring.
"""
import bpy, bmesh, math, random, os, glob
import numpy as np
from mathutils import Vector, Matrix, noise

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
TAU = 2.0 * math.pi


# =====================================================================================
# colours / small utils
# =====================================================================================
def _s2l(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def C(h, a=1.0):
    """sRGB hex -> linear RGBA tuple"""
    if not isinstance(h, str):
        return tuple(h) if len(h) == 4 else tuple(h) + (a,)
    h = h.lstrip("#")
    return tuple(_s2l(int(h[i:i + 2], 16) / 255.0) for i in (0, 2, 4)) + (a,)


def _scale_col(c, k):
    return (c[0] * k, c[1] * k, c[2] * k, 1.0)


def _lerp(a, b, t):
    return a + (b - a) * t


def _smooth(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def _n3(x, y, z):
    return noise.noise(Vector((x, y, z)))


def _coll():
    return bpy.context.collection


def _root(name, loc=(0, 0, 0), rot_z=0.0, scale=1.0, parent=None, rot=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = "PLAIN_AXES"
    e.empty_display_size = 0.25
    _coll().objects.link(e)
    e.location = Vector(loc)
    e.rotation_euler = rot if rot is not None else (0.0, 0.0, rot_z)
    e.scale = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
    if parent is not None:
        e.parent = parent
    e["prop"] = name
    return e


# =====================================================================================
# materials
# =====================================================================================
_MATS = {}
_STATS = {}


def _tex_path(tex, kind="Diffuse.jpg"):
    if tex.lower().endswith((".jpg", ".png")):
        if kind != "Diffuse.jpg":
            return None  # single-image texture: no extra maps
        return tex if os.path.isabs(tex) else os.path.join(ASSETS, tex)
    p = os.path.join(ASSETS, tex, kind)
    return p if os.path.exists(p) else None


def _img(path, noncolor=False):
    im = bpy.data.images.load(path, check_existing=True)
    if noncolor:
        im.colorspace_settings.name = "Non-Color"
    return im


def _lum_stats(im):
    """mean / std of linear luminance of an sRGB 8-bit image (cached)"""
    key = im.filepath
    if key in _STATS:
        return _STATS[key]
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(-1, 4)[::7, :3]
    if im.colorspace_settings.name != "Non-Color":
        a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    L = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    st = (float(L.mean()), float(max(L.std(), 1e-3)))
    _STATS[key] = st
    return st


class _NB:
    """tiny node-tree builder"""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.nt = self.m.node_tree
        self.N = self.nt.nodes
        self.N.clear()
        self.out = self.N.new("ShaderNodeOutputMaterial")
        self.b = self.N.new("ShaderNodeBsdfPrincipled")
        self.L(self.b.outputs[0], self.out.inputs[0])
        self._tc = None

    def n(self, t, **kw):
        node = self.N.new(t)
        for k, v in kw.items():
            setattr(node, k, v)
        return node

    def L(self, a, b):
        self.nt.links.new(a, b)

    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L(v, sock)
        else:
            sock.default_value = v

    def tc(self, kind):
        if self._tc is None:
            self._tc = self.n("ShaderNodeTexCoord")
        return self._tc.outputs[kind]

    def math(self, op, a, b=None, clamp=False):
        node = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.set(node.inputs[0], a)
        if b is not None:
            self.set(node.inputs[1], b)
        return node.outputs[0]

    def vmath(self, op, a, b=None):
        node = self.n("ShaderNodeVectorMath", operation=op)
        self.set(node.inputs[0], a)
        if b is not None:
            self.set(node.inputs[1], b)
        return node.outputs["Value" if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else "Vector"]

    def mix(self, fac, a, b, blend="MIX"):
        node = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        ins = {s.identifier: s for s in node.inputs}
        self.set(ins["Factor_Float"], fac)
        self.set(ins["A_Color"], a)
        self.set(ins["B_Color"], b)
        return [s for s in node.outputs if s.identifier == "Result_Color"][0]

    def mr(self, x, a, b, c, d, clamp=True):
        node = self.n("ShaderNodeMapRange", clamp=clamp)
        self.set(node.inputs[0], x)
        for i, v in zip((1, 2, 3, 4), (a, b, c, d)):
            self.set(node.inputs[i], v)
        return node.outputs[0]

    def mapping(self, vec, scale=(1, 1, 1), rot=(0, 0, 0), loc=(0, 0, 0)):
        node = self.n("ShaderNodeMapping")
        self.set(node.inputs["Vector"], vec)
        node.inputs["Location"].default_value = loc
        node.inputs["Rotation"].default_value = rot
        node.inputs["Scale"].default_value = scale
        return node.outputs[0]

    def img(self, im, vec, box=False):
        node = self.n("ShaderNodeTexImage", image=im)
        if box:
            node.projection = "BOX"
            node.projection_blend = 0.35
        self.set(node.inputs["Vector"], vec)
        return node

    def noise(self, vec, scale, detail=3.0, rough=0.55):
        node = self.n("ShaderNodeTexNoise")
        self.set(node.inputs["Vector"], vec)
        node.inputs["Scale"].default_value = scale
        node.inputs["Detail"].default_value = detail
        node.inputs["Roughness"].default_value = rough
        return node.outputs["Fac"]

    def bw(self, col):
        node = self.n("ShaderNodeRGBToBW")
        self.set(node.inputs[0], col)
        return node.outputs[0]

    def xyz(self, vec):
        node = self.n("ShaderNodeSeparateXYZ")
        self.set(node.inputs[0], vec)
        return node.outputs

    def attr(self, name="var"):
        return self.n("ShaderNodeAttribute", attribute_name=name).outputs["Color"]

    def bump(self, height, strength, dist, normal=None):
        node = self.n("ShaderNodeBump")
        node.inputs["Strength"].default_value = strength
        node.inputs["Distance"].default_value = dist
        self.set(node.inputs["Height"], height)
        if normal is not None:
            self.set(node.inputs["Normal"], normal)
        return node.outputs[0]

    def normal_map(self, im, vec, strength):
        it = self.img(im, vec)
        nm = self.n("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = strength
        self.L(it.outputs["Color"], nm.inputs["Color"])
        return nm.outputs[0]

    def P(self, name, v):
        self.set(self.b.inputs[name], v)


def _common_tint(nb, col, rand=0.08, use_var=True):
    """per-object random brightness + 'var' vertex colour attribute"""
    if use_var:
        col = nb.mix(1.0, col, nb.attr("var"), "MULTIPLY")
    if rand:
        oi = nb.n("ShaderNodeObjectInfo")
        r = nb.mr(oi.outputs["Random"], 0.0, 1.0, 1.0 - rand, 1.0 + rand)
        col = nb.mix(1.0, col, r, "MULTIPLY")
    return col


def tex_mat(name, tex, color, contrast=0.8, size=1.0, proj="UV", rough=0.75, bump=0.3, nmap=0.0,
            color2=None, mottle=0.0, mottle_scale=1.5, metal=0.0, coat=0.0, coat_rough=0.15, spec=0.4,
            rand=0.08, grime=None, seams=None, tex_rot=0.0, use_var=True, sheen=0.0, stretch=(1, 1)):
    """Image-textured PBR material. The texture's luminance (normalised by its mean/std) modulates
    `color` by +-contrast, so any texture can be re-tinted. proj: 'UV' or 'BOX' (object space).
    grime=(height_m, hex, amount) darkens toward z=0 (object space). seams=(spacing_m, axis 0/1/2, dark)."""
    if name in _MATS:
        return _MATS[name]
    nb = _NB(name)
    base_c = C(color)
    co = nb.tc("UV") if proj == "UV" else nb.tc("Object")
    vec = nb.mapping(co, (stretch[0] / size, stretch[1] / size, 1.0 / size), rot=(0, 0, tex_rot))
    im = _img(_tex_path(tex))
    mean, std = _lum_stats(im)
    it = nb.img(im, vec, box=(proj != "UV"))
    lum = nb.bw(it.outputs["Color"])
    mod = nb.mr(lum, mean - 2.2 * std, mean + 2.2 * std, 1.0 - contrast, 1.0 + contrast)
    if mottle:
        n = nb.noise(nb.tc("Object"), mottle_scale, 2.0, 0.5)
        f = nb.mr(n, 0.3, 0.7, 0.0, mottle)
        col = nb.mix(f, base_c, C(color2) if color2 else _scale_col(base_c, 0.6))
    else:
        col = base_c
    col = nb.mix(1.0, col, mod, "MULTIPLY")
    col = _common_tint(nb, col, rand, use_var)
    if seams:
        sp, ax, dark = seams
        c = nb.xyz(nb.tc("Object"))[ax]
        fr = nb.math("FRACT", nb.math("DIVIDE", c, sp))
        d = nb.math("MULTIPLY", nb.math("MINIMUM", fr, nb.math("SUBTRACT", 1.0, fr)), sp)
        f = nb.mr(d, 0.004, 0.016, dark, 0.0)
        col = nb.mix(f, col, nb.mix(1.0, col, (0.45, 0.42, 0.38, 1), "MULTIPLY"))
    if grime:
        gh, gc, ga = grime
        z = nb.xyz(nb.tc("Object"))[2]
        n = nb.noise(nb.tc("Object"), 3.0, 3.0, 0.6)
        zz = nb.math("ADD", z, nb.math("MULTIPLY", nb.math("SUBTRACT", n, 0.5), gh * 0.6))
        f = nb.mr(zz, 0.0, gh, ga, 0.0)
        col = nb.mix(f, col, C(gc))
    nb.P("Base Color", col)
    rp = _tex_path(tex, "Rough.jpg")
    if rp and proj == "UV":
        rit = nb.img(_img(rp, True), vec)
        nb.P("Roughness", nb.mr(rit.outputs["Color"], 0.0, 1.0, max(0.0, rough - 0.2), min(1.0, rough + 0.2)))
    else:
        nb.P("Roughness", rough)
    nb.P("Metallic", metal)
    nb.P("Specular IOR Level", spec)
    if coat:
        nb.P("Coat Weight", coat)
        nb.P("Coat Roughness", coat_rough)
    if sheen:
        nb.P("Sheen Weight", sheen)
    normal = None
    np_ = _tex_path(tex, "nor_gl.jpg")
    if nmap and np_ and proj == "UV":
        normal = nb.normal_map(_img(np_, True), vec, nmap)
    if bump:
        dp = _tex_path(tex, "Displacement.jpg")
        if dp:
            h = nb.img(_img(dp, True), vec, box=(proj != "UV")).outputs["Color"]
        else:
            h = lum
        normal = nb.bump(h, bump, 0.02 * size, normal)
    if normal is not None:
        nb.P("Normal", normal)
    _MATS[name] = nb.m
    return nb.m


def endgrain_mat(name, light="#c9a275", dark="#8a5a32", bark="#3b2c22", rings=11, bark_w=0.1,
                 tex="rough_wood", rough=0.85, ring_k=0.75):
    """Cut log / board end: concentric rings around UV (0.5,0.5); radius 0.5 in UV = outer edge."""
    if name in _MATS:
        return _MATS[name]
    nb = _NB(name)
    uv = nb.tc("UV")
    s = nb.xyz(uv)
    dx = nb.math("SUBTRACT", s[0], 0.5)
    dy = nb.math("SUBTRACT", s[1], 0.5)
    d = nb.math("MULTIPLY", nb.math("SQRT", nb.math("ADD", nb.math("MULTIPLY", dx, dx), nb.math("MULTIPLY", dy, dy))), 2.0)
    n = nb.noise(nb.mapping(uv, (5, 5, 5)), 1.0, 3.0, 0.5)
    d2 = nb.math("ADD", d, nb.math("MULTIPLY", nb.math("SUBTRACT", n, 0.5), 0.09))
    ring = nb.math("SINE", nb.math("MULTIPLY", d2, rings * TAU))
    rl = nb.mr(ring, 0.55, 1.0, 0.0, ring_k)
    col = nb.mix(rl, C(light), C(dark))
    # fine saw / fibre texture from a real wood map
    im = _img(_tex_path(tex))
    mean, std = _lum_stats(im)
    it = nb.img(im, nb.mapping(uv, (2.5, 2.5, 2.5)))
    lum = nb.bw(it.outputs["Color"])
    col = nb.mix(1.0, col, nb.mr(lum, mean - 2 * std, mean + 2 * std, 0.8, 1.2), "MULTIPLY")
    # radial checks (drying cracks)
    ang = nb.math("ARCTAN2", dy, dx)
    cr = nb.math("ABSOLUTE", nb.math("SINE", nb.math("ADD", nb.math("MULTIPLY", ang, 2.5), nb.math("MULTIPLY", n, 4.0))))
    crack = nb.math("MULTIPLY", nb.mr(cr, 0.0, 0.035, 0.6, 0.0), nb.mr(d, 0.25, 0.4, 0.0, 1.0))
    col = nb.mix(crack, col, C(dark))
    pith = nb.mr(d, 0.0, 0.07, 0.7, 0.0)
    col = nb.mix(pith, col, C(dark))
    bk = nb.mr(d, 1.0 - bark_w - 0.03, 1.0 - bark_w, 0.0, 1.0)
    col = nb.mix(bk, col, C(bark))
    col = _common_tint(nb, col, 0.1)
    nb.P("Base Color", col)
    nb.P("Roughness", rough)
    nb.P("Specular IOR Level", 0.3)
    nb.P("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", rl, 0.4), nb.math("MULTIPLY", crack, -1.0)), 0.25, 0.01))
    _MATS[name] = nb.m
    return nb.m


def spiral_mat(name, color="#d3a24a", color2="#9c6d28", turns=7.0, tex="reed_roof_04"):
    """Straw bale end cap: coiled spiral around UV centre, fibre detail from a real straw map."""
    if name in _MATS:
        return _MATS[name]
    nb = _NB(name)
    uv = nb.tc("UV")
    s = nb.xyz(uv)
    dx = nb.math("SUBTRACT", s[0], 0.5)
    dy = nb.math("SUBTRACT", s[1], 0.5)
    d = nb.math("MULTIPLY", nb.math("SQRT", nb.math("ADD", nb.math("MULTIPLY", dx, dx), nb.math("MULTIPLY", dy, dy))), 2.0)
    a = nb.math("DIVIDE", nb.math("ARCTAN2", dy, dx), TAU)
    n = nb.noise(nb.mapping(uv, (6, 6, 6)), 1.0, 3.0, 0.5)
    sp = nb.math("FRACT", nb.math("ADD", nb.math("SUBTRACT", nb.math("MULTIPLY", d, turns), a), nb.math("MULTIPLY", n, 0.35)))
    tri = nb.math("ABSOLUTE", nb.math("SUBTRACT", nb.math("MULTIPLY", sp, 2.0), 1.0))
    band = nb.mr(tri, 0.55, 1.0, 0.0, 1.0)
    col = nb.mix(nb.math("MULTIPLY", band, 0.75), C(color), C(color2))
    im = _img(_tex_path(tex))
    mean, std = _lum_stats(im)
    it = nb.img(im, nb.mapping(nb.tc("Object"), (2.5, 2.5, 2.5)), box=True)
    lum = nb.bw(it.outputs["Color"])
    col = nb.mix(1.0, col, nb.mr(lum, mean - 2 * std, mean + 2 * std, 0.65, 1.35), "MULTIPLY")
    col = nb.mix(nb.mr(d, 0.0, 0.3, 0.35, 0.0), col, C(color2))
    col = _common_tint(nb, col, 0.06)
    nb.P("Base Color", col)
    nb.P("Roughness", 0.9)
    nb.P("Specular IOR Level", 0.3)
    nb.P("Sheen Weight", 0.25)
    nb.P("Normal", nb.bump(nb.math("ADD", nb.math("MULTIPLY", band, 0.6), lum), 0.5, 0.008))
    _MATS[name] = nb.m
    return nb.m


def iron_mat(name="iron", color="#1f1d1d", rust="#5a3523", rust_amt=0.3, tex="rusty_metal_04"):
    """Cast / wrought iron: near-black, dull metal, pitted, with rust patches from a real rust map."""
    if name in _MATS:
        return _MATS[name]
    nb = _NB(name)
    obj = nb.tc("Object")
    im = _img(_tex_path(tex))
    mean, std = _lum_stats(im)
    it = nb.img(im, nb.mapping(obj, (2.0, 2.0, 2.0)), box=True)
    rustmap = it.outputs["Color"]
    lum = nb.bw(rustmap)
    n = nb.noise(obj, 6.0, 4.0, 0.6)
    rf = nb.mr(nb.math("ADD", n, nb.math("MULTIPLY", lum, 0.6)), 0.75, 1.05, 0.0, rust_amt)
    col = nb.mix(1.0, C(color), nb.mr(lum, mean - 2 * std, mean + 2 * std, 0.75, 1.3), "MULTIPLY")
    col = nb.mix(rf, col, nb.mix(0.5, C(rust), rustmap, "MULTIPLY"))
    col = _common_tint(nb, col, 0.05)
    nb.P("Base Color", col)
    nb.P("Metallic", nb.mr(rf, 0.0, 0.3, 0.55, 0.0))
    nb.P("Roughness", nb.mr(n, 0.3, 0.7, 0.42, 0.75))
    pit = nb.noise(obj, 140.0, 2.0, 0.5)
    h = nb.math("ADD", pit, nb.math("MULTIPLY", rf, 1.5))
    dp = _tex_path(tex, "Displacement.jpg")
    if dp:
        h = nb.math("ADD", h, nb.math("MULTIPLY", nb.img(_img(dp, True), nb.mapping(obj, (2.0, 2.0, 2.0)), box=True).outputs["Color"], 2.0))
    nb.P("Normal", nb.bump(h, 0.22, 0.004))
    _MATS[name] = nb.m
    return nb.m


def solid_mat(name, color, rough=0.6, metal=0.0, emit=None, estr=0.0, coat=0.0, bumpn=0.0, bscale=40.0):
    if name in _MATS:
        return _MATS[name]
    nb = _NB(name)
    col = _common_tint(nb, C(color), 0.05)
    nb.P("Base Color", col)
    nb.P("Roughness", rough)
    nb.P("Metallic", metal)
    if coat:
        nb.P("Coat Weight", coat)
    if emit:
        nb.P("Emission Color", C(emit))
        nb.P("Emission Strength", estr)
    if bumpn:
        nb.P("Normal", nb.bump(nb.noise(nb.tc("Object"), bscale, 3.0, 0.6), bumpn, 0.01))
    _MATS[name] = nb.m
    return nb.m


def glaze_mat(name, color="#4a2320", color2="#6b2f22", clay="#8c5a3e", glaze_z=0.035, gloss=0.16):
    """Glossy dark clay glaze over a real ceramic texture; unglazed clay foot below glaze_z (object z)."""
    if name in _MATS:
        return _MATS[name]
    nb = _NB(name)
    obj = nb.tc("Object")
    z = nb.xyz(obj)[2]
    n = nb.noise(obj, 9.0, 3.0, 0.6)
    line = nb.math("ADD", glaze_z, nb.math("MULTIPLY", nb.math("SUBTRACT", n, 0.5), glaze_z * 0.9))
    g = nb.math("GREATER_THAN", z, line)
    pool = nb.noise(obj, 3.0, 4.0, 0.6)
    gc = nb.mix(nb.mr(pool, 0.35, 0.7, 0.0, 1.0), C(color), C(color2))
    cim = _img(os.path.join(ASSETS, "ceramic_pot", "textures", "ceramic_pot_diff_1k.jpg"))
    cm, cs = _lum_stats(cim)
    clum = nb.bw(nb.img(cim, nb.mapping(obj, (3.0, 3.0, 3.0)), box=True).outputs["Color"])
    gc = nb.mix(1.0, gc, nb.mr(clum, cm - 2 * cs, cm + 2 * cs, 0.85, 1.15), "MULTIPLY")
    gc = nb.mix(1.0, gc, nb.attr("var"), "MULTIPLY")
    col = nb.mix(g, C(clay), gc)
    oi = nb.n("ShaderNodeObjectInfo")
    col = nb.mix(1.0, col, nb.mr(oi.outputs["Random"], 0, 1, 0.92, 1.08), "MULTIPLY")
    nb.P("Base Color", col)
    nb.P("Roughness", nb.mix(g, (0.85, 0.85, 0.85, 1), (gloss, gloss, gloss, 1)))
    nb.P("Coat Weight", nb.math("MULTIPLY", g, 0.5))
    nb.P("Coat Roughness", 0.06)
    rings = nb.math("SINE", nb.math("MULTIPLY", z, 260.0))
    nb.P("Normal", nb.bump(nb.math("ADD", nb.math("ADD", nb.math("MULTIPLY", rings, 0.25), nb.noise(obj, 30.0, 3.0, 0.5)), clum), 0.06, 0.004))
    _MATS[name] = nb.m
    return nb.m


def rope_mat(name="rope", color="#6b5236", r=0.006, strands=3, pitch=0.035, tex="hessian_230"):
    """Twisted rope. Expects sweep() UVs: u = around (metres), v = along (metres)."""
    if name in _MATS:
        return _MATS[name]
    nb = _NB(name)
    uv = nb.tc("UV")
    s = nb.xyz(uv)
    t = nb.math("ADD", nb.math("DIVIDE", s[1], pitch), nb.math("MULTIPLY", s[0], strands / (TAU * r)))
    tw = nb.math("ABSOLUTE", nb.math("SINE", nb.math("MULTIPLY", t, math.pi)))
    im = _img(_tex_path(tex))
    mean, std = _lum_stats(im)
    it = nb.img(im, nb.mapping(uv, (12, 12, 12)))
    lum = nb.bw(it.outputs["Color"])
    col = nb.mix(1.0, C(color), nb.mr(lum, mean - 2 * std, mean + 2 * std, 0.8, 1.2), "MULTIPLY")
    col = nb.mix(1.0, col, nb.mr(tw, 0.0, 1.0, 0.55, 1.1), "MULTIPLY")
    col = _common_tint(nb, col, 0.06)
    nb.P("Base Color", col)
    nb.P("Roughness", 0.9)
    nb.P("Sheen Weight", 0.3)
    nb.P("Normal", nb.bump(tw, 0.6, 0.003))
    _MATS[name] = nb.m
    return nb.m


# ---- named material presets (cached by name, change colours via the props' kwargs) ----
def M_wood(name="wood_bench", color="#97582f", contrast=0.85, size=0.9, tex="rough_wood", **kw):
    return tex_mat(name, tex, color, contrast=contrast, size=size, rough=0.78, bump=0.35, nmap=0.6,
                   mottle=kw.pop("mottle", 0.35), color2=kw.pop("color2", None), **kw)


def M_canvas(name="canvas", color="#d8cfb8", grime="#7d6c58"):
    return tex_mat(name, "hessian_380", color, contrast=0.32, size=0.55, rough=0.92, bump=0.12, nmap=0.4,
                   mottle=0.3, color2=None, mottle_scale=0.8, grime=(0.5, grime, 0.55), seams=(0.85, 1, 0.22), sheen=0.2)


def M_straw(name="straw", color="#cf9a3c", color2="#a9772c"):
    return tex_mat(name, "reed_roof_04", color, contrast=0.45, size=0.22, rough=0.85, bump=0.4, nmap=0.6,
                   mottle=0.3, color2=color2, mottle_scale=2.5, sheen=0.3, stretch=(1.0, 0.75))


# =====================================================================================
# mesh builder with explicit UVs, material indices and a 'var' colour attribute
# =====================================================================================
class MB:
    def __init__(self):
        self.v = []
        self.col = []
        self.f = []
        self.uv = []
        self.mi = []

    def vert(self, co, col=1.0):
        self.v.append(Vector(co))
        if isinstance(col, (int, float)):
            col = (col, col, col)
        self.col.append(tuple(col[:3]) + (1.0,))
        return len(self.v) - 1

    def face(self, idx, uvs, mi=0):
        self.f.append(list(idx))
        self.uv.append([tuple(u) for u in uvs])
        self.mi.append(mi)

    def build(self, name, mats, parent=None, sharp=35.0, solidify=0.0):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in self.v], [], self.f)
        uvl = me.uv_layers.new(name="UVMap")
        flat = [c for fu in self.uv for u in fu for c in u]
        uvl.data.foreach_set("uv", flat)
        me.polygons.foreach_set("material_index", self.mi)
        ca = me.color_attributes.new("var", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", [c for col in self.col for c in col])
        for m in mats:
            me.materials.append(m)
        if sharp:
            me.set_sharp_from_angle(angle=math.radians(sharp))
        else:
            me.shade_smooth()
        me.update()
        o = bpy.data.objects.new(name, me)
        _coll().objects.link(o)
        if parent is not None:
            o.parent = parent
        if solidify:
            md = o.modifiers.new("solid", "SOLIDIFY")
            md.thickness = solidify
            md.offset = 0.0
        return o


def lathe(mb, prof, segs, M=None, mi=0, polar=None, rref=None, rpol=None, disp=None, col=None, angles=None,
          uoff=None, closed=False, swap_uv=False, unit_u=False):
    """Revolve profile [(r, z), ...] around local Z. Traverse bottom->outside->top for outward normals.
    mi: int or per-segment list. polar: per-segment bools -> planar polar UVs (end caps).
    disp(a, i, r, z) -> (r, z). col(a, i, r, z) -> float|rgb. angles: explicit angle list (len segs)."""
    M = M or Matrix.Identity(4)
    n = len(prof)
    if angles is None:
        angles = [TAU * j / segs for j in range(segs)]
    segs = len(angles)
    if rref is None:
        rref = max(r for r, z in prof)
    rpol = rpol or rref
    s = [0.0]
    for i in range(1, n):
        s.append(s[-1] + math.hypot(prof[i][0] - prof[i - 1][0], prof[i][1] - prof[i - 1][1]))
    if closed:
        s.append(s[-1] + math.hypot(prof[0][0] - prof[-1][0], prof[0][1] - prof[-1][1]))
    rings = []
    for i, (r, z) in enumerate(prof):
        if r < 1e-7:
            zz = z
            c = col(0.0, i, r, z) if col else 1.0
            idx = mb.vert(M @ Vector((0, 0, zz)), c)
            rings.append([idx] * segs)
        else:
            ring = []
            for j, a in enumerate(angles):
                rr, zz = disp(a, i, r, z) if disp else (r, z)
                c = col(a, i, r, z) if col else 1.0
                ring.append(mb.vert(M @ Vector((rr * math.cos(a), rr * math.sin(a), zz)), c))
            rings.append(ring)
    nseg = n if closed else n - 1
    for i in range(nseg):
        i2 = (i + 1) % n
        m = mi[i] if isinstance(mi, (list, tuple)) else mi
        pol = polar[i] if polar else False
        for j in range(segs):
            j2 = (j + 1) % segs

            def uvc(ii, jj, vs):
                a = angles[jj % segs] + (TAU if jj >= segs else 0.0)
                if pol:
                    r = prof[ii][0]
                    return (0.5 + r * math.cos(a) / (2 * rpol), 0.5 + r * math.sin(a) / (2 * rpol))
                u = a / TAU if unit_u else a * rref
                if uoff:
                    u += uoff(j)
                return (vs, u) if swap_uv else (u, vs)

            A, B = rings[i][j], rings[i][j2]
            Cc, D = rings[i2][j2], rings[i2][j]
            ua, ub = uvc(i, j, s[i]), uvc(i, j + 1, s[i])
            uc, ud = uvc(i2, j + 1, s[i + 1]), uvc(i2, j, s[i + 1])
            if A == B:
                mb.face([A, Cc, D], [ua, uc, ud], m)
            elif Cc == D:
                mb.face([A, B, Cc], [ua, ub, uc], m)
            else:
                mb.face([A, B, Cc, D], [ua, ub, uc, ud], m)


def _frame(p0, p1):
    """matrix with origin p0, local Z along p0->p1"""
    d = (Vector(p1) - Vector(p0))
    z = d.normalized()
    x = Vector((0, 0, 1)).cross(z)
    if x.length < 1e-4:
        x = Vector((1, 0, 0))
    x.normalize()
    y = z.cross(x)
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = Vector(p0)
    return M, d.length


def tube(mb, p0, p1, r, segs=12, mi=0, mi_cap=None, bevel=0.0, rfn=None, nlen=1, disp=None, col=None,
         caps=True, rot=0.0, rcap=None):
    """cylinder p0->p1. caps get polar UVs (centre 0.5,0.5; edge radius 0.5) and material mi_cap.
    rfn(t) radius factor along length, disp(a,t)->dr extra radial offset."""
    M, Lh = _frame(p0, p1)
    if rot:
        M = M @ Matrix.Rotation(rot, 4, "Z")
    if mi_cap is None:
        mi_cap = mi
    prof, pm, pol = [], [], []
    b = min(bevel, r * 0.5, Lh * 0.25)
    rf = rfn or (lambda t: 1.0)
    ts = [k / nlen for k in range(nlen + 1)]
    if caps:
        prof.append((0.0, 0.0))
        if b:
            prof.append(((r - b) * rf(0), 0.0))
    for k, t in enumerate(ts):
        z = b + (Lh - 2 * b) * t if b else Lh * t
        prof.append((r * rf(t), z))
    if caps:
        if b:
            prof.append(((r - b) * rf(1), Lh))
        prof.append((0.0, Lh))
    nseg = len(prof) - 1
    for i in range(nseg):
        cap_seg = caps and (i == 0 or i == nseg - 1)
        pm.append(mi_cap if cap_seg else mi)
        pol.append(cap_seg)

    def dd(a, i, rr, z):
        t = z / Lh if Lh else 0
        extra = disp(a, t) if disp else 0.0
        if rr < 1e-7:
            return rr, z
        return rr + extra * (rr / r), z

    lathe(mb, prof, segs, M=M, mi=pm, polar=pol, rref=r, rpol=rcap or r, disp=dd if disp else None,
          col=(lambda a, i, rr, z: col(z / Lh if Lh else 0)) if col else None)


def sweep(mb, pts, r, segs=8, closed=False, mi=0, col=None, caps=True, rot0=0.0, square=False):
    """sweep a circle (or square if square=True, segs=4) along a polyline with mitred joints.
    UV: u = around (metres), v = along (metres)."""
    P = [Vector(p) for p in pts]
    n = len(P)
    if square:
        segs = 4
        rot0 = math.pi / 4
        r = r * math.sqrt(2)
    segd = []
    for i in range(n - 1 if not closed else n):
        segd.append((P[(i + 1) % n] - P[i]).normalized())
    T, K, S = [], [], []
    for i in range(n):
        if closed:
            a, b = segd[i - 1], segd[i % len(segd)]
        else:
            a = segd[i - 1] if i > 0 else segd[0]
            b = segd[i] if i < n - 1 else segd[-1]
        t = (a + b)
        t = t.normalized() if t.length > 1e-6 else b
        T.append(t)
        cosh = max(0.35, a.dot(t))
        k = (b - a)
        K.append(k.normalized() if k.length > 1e-6 else None)
        S.append(1.0 / cosh)
    # parallel transport frame
    up = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((1, 0, 0))
    nrm = T[0].cross(up).normalized()
    frames = []
    for i in range(n):
        if i > 0:
            q = T[i - 1].rotation_difference(T[i])
            nrm = q @ nrm
            nrm = (nrm - T[i] * nrm.dot(T[i])).normalized()
        frames.append((nrm.copy(), T[i].cross(nrm).normalized()))
    L = [0.0]
    for i in range(1, n):
        L.append(L[-1] + (P[i] - P[i - 1]).length)
    if closed:
        L.append(L[-1] + (P[0] - P[-1]).length)
    rings = []
    for i in range(n):
        nn, bb = frames[i]
        ring = []
        for j in range(segs):
            a = rot0 + TAU * j / segs
            off = (nn * math.cos(a) + bb * math.sin(a)) * r
            if K[i] is not None and S[i] > 1.0001:
                off = off + K[i] * off.dot(K[i]) * (S[i] - 1.0)
            c = col(L[i] / max(L[-1], 1e-6)) if col else 1.0
            ring.append(mb.vert(P[i] + off, c))
        rings.append(ring)
    rr = r / (math.sqrt(2) if square else 1.0)
    for i in range(n if closed else n - 1):
        i2 = (i + 1) % n
        for j in range(segs):
            j2 = (j + 1) % segs
            u0, u1 = (j / segs) * TAU * rr, ((j + 1) / segs) * TAU * rr
            mb.face([rings[i][j], rings[i][j2], rings[i2][j2], rings[i2][j]],
                    [(u0, L[i]), (u1, L[i]), (u1, L[i + 1]), (u0, L[i + 1])], mi)
    if caps and not closed:
        for (i, flip) in ((0, True), (n - 1, False)):
            c = mb.vert(P[i], 1.0)
            for j in range(segs):
                j2 = (j + 1) % segs
                a0, a1 = TAU * j / segs + rot0, TAU * j2 / segs + rot0
                uv0 = (0.5 + 0.5 * math.cos(a0), 0.5 + 0.5 * math.sin(a0))
                uv1 = (0.5 + 0.5 * math.cos(a1), 0.5 + 0.5 * math.sin(a1))
                if flip:
                    mb.face([c, rings[i][j2], rings[i][j]], [(0.5, 0.5), uv1, uv0], mi)
                else:
                    mb.face([c, rings[i][j], rings[i][j2]], [(0.5, 0.5), uv0, uv1], mi)


def box(mb, center, size, M=None, bevel=0.0, bsegs=2, grain=0, mi=0, mi_end=None, jitter=0.0, seed=0,
        col=1.0, ring_r=0.3, pith=(0.0, -0.18), uvoff=(0.0, 0.0)):
    """rounded box. Side faces: UV in metres with the texture's V along `grain` axis (0=x,1=y,2=z).
    End faces (normal along grain): mi_end with end-grain UVs (rings centred on a virtual pith
    offset `pith` from the face centre, ring radius ring_r = UV 0.5)."""
    M = M or Matrix.Identity(4)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bevel, min(size) * 0.45), segments=bsegs,
                        affect="EDGES", profile=0.5, clamp_overlap=True)
    bm.normal_update()
    vmap = {}
    for v in bm.verts:
        co = v.co.copy()
        if jitter:
            co += Vector((_n3(co.x * 7 + seed, co.y * 7, co.z * 7), _n3(co.x * 7, co.y * 7 + seed, co.z * 7 + 3),
                          _n3(co.x * 7 + 5, co.y * 7, co.z * 7 + seed))) * jitter
        vmap[v] = mb.vert(M @ (Vector(center) + co), col)
    if mi_end is None:
        mi_end = mi
    others = [k for k in range(3) if k != grain]
    for f in bm.faces:
        nrm = f.normal
        ax = max(range(3), key=lambda k: abs(nrm[k]))
        uvs = []
        if ax == grain:
            for v in f.verts:
                c = v.co
                uvs.append((0.5 + (c[others[0]] - pith[0]) / (2 * ring_r), 0.5 + (c[others[1]] - pith[1]) / (2 * ring_r)))
            m = mi_end
        else:
            k = 3 - grain - ax
            for v in f.verts:
                c = Vector(center) + v.co
                uvs.append((c[k] + uvoff[0], c[grain] + uvoff[1]))
            m = mi
        mb.face([vmap[v] for v in f.verts], uvs, m)
    bm.free()


def grid(mb, P, mi=0, uv=None):
    """quad grid from 2-D list of points P[i][j]; uv[i][j] optional (else metres along edges)"""
    ni, nj = len(P), len(P[0])
    idx = [[mb.vert(P[i][j]) for j in range(nj)] for i in range(ni)]
    if uv is None:
        uv = [[None] * nj for _ in range(ni)]
        for i in range(ni):
            for j in range(nj):
                uu = sum((P[i][k] - P[i][k - 1]).length for k in range(1, j + 1))
                vv = sum((P[k][j] - P[k - 1][j]).length for k in range(1, i + 1))
                uv[i][j] = (uu, vv)
    for i in range(ni - 1):
        for j in range(nj - 1):
            mb.face([idx[i][j], idx[i][j + 1], idx[i + 1][j + 1], idx[i + 1][j]],
                    [uv[i][j], uv[i][j + 1], uv[i + 1][j + 1], uv[i + 1][j]], mi)
    return idx


# =====================================================================================
# real asset instancing (Poly Haven glTF)
# =====================================================================================
_ASSET_TPL = {}


def _asset_templates(aid):
    if aid in _ASSET_TPL:
        return _ASSET_TPL[aid]
    paths = glob.glob(os.path.join(ASSETS, aid, "*.gltf"))
    if not paths:
        raise FileNotFoundError(f"asset {aid} not in {ASSETS}")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=paths[0])
    new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    lib = bpy.data.collections.get("_prop_asset_templates") or bpy.data.collections.new("_prop_asset_templates")
    lib.use_fake_user = True
    tpl = []
    for o in new:
        mw = o.matrix_world.copy()
        for c in list(o.users_collection):
            c.objects.unlink(o)
        lib.objects.link(o)
        if o.type == "MESH":
            tpl.append((o, mw))
    _ASSET_TPL[aid] = tpl
    return tpl


def _asset_bounds(aid):
    tpl = _asset_templates(aid)
    pts = [mw @ Vector(c) for o, mw in tpl for c in o.bound_box]
    mn = Vector([min(p[k] for p in pts) for k in range(3)])
    mx = Vector([max(p[k] for p in pts) for k in range(3)])
    return mn, mx


def retint_mat(src, name, color, contrast=0.9, rough=None, coat=None, coat_rough=0.08, spec=None, keep_normal=True,
               rough_scale=None):
    """Copy an imported asset material and re-tint its base colour: tint * normalised luminance
    of the original diffuse texture (keeps the real texture detail, normal map and roughness map)."""
    if name in _MATS:
        return _MATS[name]
    m = src.copy()
    m.name = name
    nt = m.node_tree
    bsdf = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"][0]
    bc = bsdf.inputs["Base Color"]
    if bc.is_linked:
        srcsock = bc.links[0].from_socket
        node = bc.links[0].from_node
        im = node.image if node.type == "TEX_IMAGE" else None
        mean, std = _lum_stats(im) if im else (0.3, 0.1)
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(srcsock, bw.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        nt.links.new(bw.outputs[0], mr.inputs[0])
        mr.inputs[1].default_value = mean - 2.2 * std
        mr.inputs[2].default_value = mean + 2.2 * std
        mr.inputs[3].default_value = 1.0 - contrast
        mr.inputs[4].default_value = 1.0 + contrast
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        mx.blend_type = "MULTIPLY"
        ins = {s.identifier: s for s in mx.inputs}
        ins["Factor_Float"].default_value = 1.0
        ins["A_Color"].default_value = C(color)
        nt.links.new(mr.outputs[0], ins["B_Color"])
        nt.links.new([s for s in mx.outputs if s.identifier == "Result_Color"][0], bc)
    else:
        bc.default_value = C(color)
    if rough is not None:
        r = bsdf.inputs["Roughness"]
        if r.is_linked and rough_scale is not None:
            mth = nt.nodes.new("ShaderNodeMapRange")
            nt.links.new(r.links[0].from_socket, mth.inputs[0])
            mth.inputs[3].default_value = rough_scale[0]
            mth.inputs[4].default_value = rough_scale[1]
            nt.links.new(mth.outputs[0], r)
        else:
            for l in list(r.links):
                nt.links.remove(l)
            r.default_value = rough
    if coat is not None:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = coat_rough
    if spec is not None:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if not keep_normal:
        n = bsdf.inputs["Normal"]
        for l in list(n.links):
            nt.links.remove(l)
    _MATS[name] = m
    return m


def place_asset(aid, parent, loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0, mats=None, name=None):
    """linked duplicates of an imported asset under `parent`. mats: {orig_material_name: material}"""
    tpl = _asset_templates(aid)
    S = Matrix.LocRotScale(Vector(loc), __import__("mathutils").Euler(rot), Vector((scale,) * 3) if isinstance(scale, (int, float)) else Vector(scale))
    out = []
    for o, mw in tpl:
        c = o.copy()
        c.name = (name or aid) + "_" + o.name
        _coll().objects.link(c)
        c.parent = parent
        c.matrix_parent_inverse = Matrix.Identity(4)
        c.matrix_basis = S @ mw
        if mats:
            for k, slot in enumerate(c.material_slots):
                orig = slot.material
                if orig is not None and orig.name in mats:
                    slot.link = "OBJECT"
                    slot.material = mats[orig.name]
        out.append(c)
    return out


def _asset_mat(aid, idx=0):
    o, mw = _asset_templates(aid)[idx]
    return o.data.materials[0]


# =====================================================================================
# STRAW BALES (tawara rice-straw bales)
# =====================================================================================
def _bale_radius(a, z, R, L, straps, groove, lump, seed):
    """outer radius of a bale body at angle a, axial z (centre 0)"""
    r = R * (1.0 + 0.035 * math.cos(math.pi * z / L))
    for k in range(straps):
        zk = -L / 2 + L * (k + 1) / (straps + 1)
        r -= R * groove * math.exp(-((z - zk) / (0.045 * L + 0.012)) ** 2)
    r *= 1.0 + lump * _n3(math.cos(a) * 1.3 + seed, math.sin(a) * 1.3, z * 2.5)
    return r


def _bale_into(mb_body, mb_strap, M, R, L, straps, seed, groove=0.06, lump=0.015, edge=0.45):
    e = edge * R
    dome = 0.06 * R
    prof, mis, pol = [], [], []
    ncap, nq, nb = 5, 6, max(24, int(L / 0.02))
    capside = []
    for k in range(ncap):
        rr = (R - e) * k / (ncap - 1)
        prof.append((rr, -L / 2 - dome * (1 - (rr / (R - e)) ** 2)))
    for k in range(1, nq + 1):
        t = -math.pi / 2 + (math.pi / 2) * k / nq
        prof.append((R - e + e * math.cos(t), -L / 2 + e + e * math.sin(t)))
    bottom = list(prof)
    body = [(R, -L / 2 + e + (L - 2 * e) * k / nb) for k in range(1, nb)]
    top = [(r, -z) for r, z in reversed(bottom)]
    prof = bottom + body + top
    n = len(prof)
    for i in range(n - 1):
        zc = 0.5 * (prof[i][1] + prof[i + 1][1])
        rc = 0.5 * (prof[i][0] + prof[i + 1][0])
        cap = abs(zc) > L / 2 - e * 0.45 and rc < R - e * 0.35
        mis.append(1 if cap else 0)
        pol.append(cap)

    def disp(a, i, r, z):
        if abs(z) > L / 2 - e:  # ends: keep the rounded edge, add lumps proportionally
            body = _bale_radius(a, math.copysign(L / 2 - e, z), R, L, straps, groove, lump, seed)
            return r * body / R, z
        return _bale_radius(a, z, R, L, straps, groove, lump, seed), z

    lathe(mb_body, prof, 28, M=M, mi=mis, polar=pol, rref=R, rpol=R, disp=disp)
    # rope straps sitting in the grooves
    rs = max(0.006, 0.06 * R)
    circ = [(0.45 * math.cos(TAU * k / 10), 1.25 * math.sin(TAU * k / 10)) for k in range(10)]
    for k in range(straps):
        zk = -L / 2 + L * (k + 1) / (straps + 1)
        sp = [(1.0 + rs * cx, zk + rs * cz) for cx, cz in circ]

        def sd(a, i, r, z, zk=zk):
            base = _bale_radius(a, zk, R, L, straps, groove, lump, seed)
            return base + rs * 0.15 + (r - 1.0), z

        lathe(mb_strap, sp, 40, M=M, closed=True, disp=sd, swap_uv=True, rref=R)


def straw_bale(loc=(0, 0, 0), rot=0.0, radius=0.14, length=0.62, straps=2, seed=0, color="#cf9a3c",
               strap_color="#3a2a1c", parent=None, name="straw_bale"):
    """Rolled golden straw bale lying along its local X axis, resting on z=0.
    Straw texture runs along the length, spiral-coiled end caps, rope straps sunk in grooves.
    rot: rot_z (float) or (rx, ry, rz)."""
    root = _root(name, loc, rot if isinstance(rot, (int, float)) else 0.0, parent=parent,
                 rot=None if isinstance(rot, (int, float)) else rot)
    fl = 0.93
    M = Matrix.Translation((0, 0, radius * fl)) @ Matrix.Diagonal((1, 1, fl, 1)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
    mb, ms = MB(), MB()
    _bale_into(mb, ms, M, radius, length, straps, seed)
    mb.build(name + "_body", [M_straw("straw_" + color, color), spiral_mat("straw_cap_" + color, color)], root, sharp=50)
    ms.build(name + "_straps", [rope_mat("rope_strap_" + strap_color, strap_color, r=max(0.006, 0.055 * radius), pitch=0.03)], root, sharp=0)
    root["size"] = (length, 2 * radius, 2 * radius * fl)
    return root


def bale_stack(loc=(0, 0, 0), rot_z=0.0, radius=0.13, length=0.6, layers=(1, 1), straps=2, seed=3,
               color="#cf9a3c", parent=None, name="bale_stack"):
    """Bales stacked in layers (count per layer, bottom first). Equal counts stack straight
    (bales squash a little), count-1 nests in the grooves. Reference (right of the fire): (1, 1)."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    fl = 0.93
    z = 0.0
    prev = None
    for li, cnt in enumerate(layers):
        if prev is not None:
            if cnt == prev - 1:
                z += 2 * radius * fl * 0.80
            else:
                z += 2 * radius * fl * 0.97
        for k in range(cnt):
            y = (k - (cnt - 1) / 2) * 2 * radius * 0.98
            off = Vector((rng.uniform(-0.04, 0.04) * length, y + rng.uniform(-0.01, 0.01), z))
            straw_bale(off, (0, 0, rng.uniform(-0.05, 0.05)), radius, length * rng.uniform(0.97, 1.03), straps,
                       seed=seed * 10 + li * 3 + k, color=color, parent=root, name=f"{name}_b{li}{k}")
        prev = cnt
    return root


# =====================================================================================
# WOOD: logs, firewood
# =====================================================================================
def _log_into(mb, p0, p1, r, seed, segs=16, bark_var=1.0, char=None):
    """irregular log with bark (mi 0) and end grain caps (mi 1). char: (t0, t1) charred range -> dark var"""
    def disp(a, t):
        return r * (0.06 * _n3(math.cos(a) * 1.4 + seed, math.sin(a) * 1.4, t * 2.0) +
                    0.03 * _n3(math.cos(a) * 4 + seed, math.sin(a) * 4, t * 9))

    def col(t):
        v = bark_var
        if char:
            c0, c1 = char
            f = 1.0 - _smooth(c0, c1, t)
            v *= _lerp(1.0, 0.12, f)
        return (v, v, v)

    tube(mb, p0, p1, r, segs=segs, mi=0, mi_cap=1, bevel=r * 0.12, nlen=6, disp=disp, col=col,
         rot=random.Random(seed).uniform(0, TAU))


def firewood_stack(loc=(0, 0, 0), rot_z=0.0, rows=(4, 3, 2, 1), radius=0.035, length=0.45, seed=5,
                   bark="#4a3d34", end_color="#dc9a58", parent=None, name="firewood_stack"):
    """Pyramid of cut logs, axes along Y so the cut ends face the camera (-Y).
    Light end grain with rings + bark rim, real pine bark texture on the sides."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    mb = MB()
    z = 0.0
    for ri, n in enumerate(rows):
        for k in range(n):
            r = radius * rng.uniform(0.85, 1.12)
            x = (k - (n - 1) / 2) * radius * 2.05 + rng.uniform(-0.006, 0.006)
            zc = radius + ri * radius * 2.0 * 0.87 + rng.uniform(-0.004, 0.004)
            y0 = -length / 2 + rng.uniform(-0.035, 0.03)
            y1 = length / 2 + rng.uniform(-0.03, 0.035)
            p0 = Vector((x, y0, zc + rng.uniform(-0.005, 0.005)))
            p1 = Vector((x + rng.uniform(-0.01, 0.01), y1, zc + rng.uniform(-0.005, 0.005)))
            _log_into(mb, p0, p1, r, seed * 100 + ri * 10 + k, bark_var=rng.uniform(0.8, 1.15))
    mb.build(name + "_logs", [
        tex_mat("bark_" + bark, "pine_bark", bark, contrast=0.6, size=0.3, rough=0.9, bump=0.45, nmap=0.8, mottle=0.25),
        endgrain_mat("endgrain_" + end_color, light=end_color, dark="#a8683a", bark="#3a2a20", rings=7, bark_w=0.1, ring_k=0.35)], root, sharp=40)
    return root


# =====================================================================================
# FIRE RING
# =====================================================================================
def _stone_into(mb, M, w, d, h, seed, soot_dir=None, creases=3):
    """dome 'dumpling' stone: smooth hemispherical body, lumpy, a few pleat creases into a pinched top"""
    rng = random.Random(seed)
    ca = [rng.uniform(0, TAU) for _ in range(creases)]
    prof = [(0.0, 0.0)]
    nprof = 12
    for k in range(nprof + 1):
        th = math.pi / 2 * (1 - k / nprof)  # from equator to top
        r = math.sin(th) if k < nprof else 0.0
        z = math.cos(th)
        if k == 0:
            prof.append((0.86, 0.0))
            prof.append((0.97, 0.06))
            continue
        prof.append((r, z * 1.0))
    prof[-1] = (0.0, 0.93)

    def disp(a, i, r, z):
        lump = 0.1 * _n3(math.cos(a) * 1.2 + seed, math.sin(a) * 1.2, z * 1.5) + 0.035 * _n3(math.cos(a) * 3 + seed, math.sin(a) * 3, z * 4)
        cr = 0.0
        for c in ca:
            da = math.atan2(math.sin(a - c), math.cos(a - c))
            cr += math.exp(-(da / 0.16) ** 2)
        cr *= 0.09 * _smooth(0.3, 0.8, z) * (1.0 - _smooth(0.86, 0.98, z))
        zf = z * (1 + 0.6 * lump) * (1.0 - 0.18 * z * z)
        return r * (1 + lump - cr) * (1.0 + 0.08 * z), zf

    def col(a, i, r, z):
        v = 1.0
        if soot_dir is not None:
            dd = math.cos(a - soot_dir)
            v = 1.0 - 0.55 * max(0.0, dd) * (0.5 + 0.5 * z)
        return v

    MM = M @ Matrix.Diagonal((w / 2, d / 2, h, 1))
    lathe(mb, prof, 22, M=MM, disp=disp, col=col, rref=0.5)


def fire_ring(loc=(0, 0, 0), rot_z=0.0, radius=0.36, stones=9, logs=True, stone_size=0.17, seed=11,
              stone_color="#5c524b", log_color="#b98d5c", stone_asset=None, parent=None, name="fire_ring", places=None, stone_h=1.0):
    """Ring of dark rounded lumpy stones (soot on the inner side), an ash bed with charcoal and
    two logs lying across the right-hand stones with charred inner ends (as in the reference).
    stone_asset: None (sculpted dome stones, closest to the reference) or 'rock_07' / 'stone_01'."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    mb = MB()
    stone_m = tex_mat("stone_" + stone_color, os.path.join(ASSETS, "stone_01", "textures", "stone_01_diff_1k.jpg"),
                      stone_color, contrast=0.55, size=0.35, proj="BOX", rough=0.82, bump=0.25, mottle=0.35, mottle_scale=4.0)
    for k in range(len(places) if places else stones):
        if places:   # explicit (x, y, w) relative to loc: stones placed to match a reference frame
            px_, py_, w = places[k]
            a = math.atan2(py_, px_); d = w * rng.uniform(0.8, 0.9); h = w * rng.uniform(0.68, 0.78) * stone_h
            pos = Vector((px_, py_, -0.01))
        else:
            a = TAU * k / stones + rng.uniform(-0.12, 0.12)
            w = stone_size * rng.uniform(0.85, 1.15)
            d = w * rng.uniform(0.75, 0.9)
            h = w * rng.uniform(0.5, 0.6)
            rr = radius * rng.uniform(0.95, 1.05)
            pos = Vector((rr * math.cos(a), rr * math.sin(a), -0.01))
        if stone_asset:
            mn, mx = _asset_bounds(stone_asset)
            ext = mx - mn
            s = w / max(ext.x, ext.y)
            place_asset(stone_asset, root, pos, (0, 0, a + rng.uniform(-0.3, 0.3)), s, name=f"{name}_s{k}",
                        mats={_asset_mat(stone_asset).name: retint_mat(_asset_mat(stone_asset), "stone_asset_" + stone_color, stone_color, 0.6)})
        else:
            srot = a + math.pi / 2 + rng.uniform(-0.4, 0.4)
            M = Matrix.Translation(pos) @ Matrix.Rotation(srot, 4, "Z")
            # soot faces the fire: direction to centre in the stone's local frame
            local_dir = (a + math.pi) - srot
            _stone_into(mb, M, w, d, h, seed * 31 + k, soot_dir=local_dir, creases=rng.choice((2, 3, 3, 4)))
    if mb.f:
        mb.build(name + "_stones", [stone_m], root, sharp=0)
    # ash bed + charcoal
    ash = MB()
    prof = [(0.0, 0.035), (radius * 0.35, 0.03), (radius * 0.62, 0.015), (radius * 0.8, -0.005)]
    lathe(ash, prof, 32, disp=lambda a, i, r, z: (r * (1 + 0.08 * _n3(math.cos(a) * 2 + seed, math.sin(a) * 2, 0)), z + 0.01 * _n3(math.cos(a) * 5, math.sin(a) * 5, r * 10)))
    for k in range(10):
        a = rng.uniform(0, TAU)
        rr = rng.uniform(0, radius * 0.5)
        s = rng.uniform(0.025, 0.05)
        box(ash, (rr * math.cos(a), rr * math.sin(a), 0.03), (s, s * 0.7, s * 0.5), bevel=s * 0.2, bsegs=1,
            mi=1, jitter=s * 0.15, seed=k, M=Matrix.Rotation(rng.uniform(0, 3), 4, "Z"))
    ash.build(name + "_ash", [tex_mat("ash", "dry_ground_01", "#5d5752", contrast=0.5, size=0.5, proj="BOX", rough=0.95, bump=0.2, mottle=0.5, color2="#2a2624", mottle_scale=6.0),
                              solid_mat("charcoal", "#141212", rough=0.7, bumpn=0.4)], root, sharp=40)
    if logs:
        lg = MB()
        # two long logs from the fire centre across the right-hand stones (reference layout)
        for k, (y0, y1, z1, ln) in enumerate(((0.06, 0.2, 0.1, radius * 1.5), (-0.04, 0.06, 0.095, radius * 1.42))):
            r = 0.026 + 0.003 * k
            p0 = Vector((-radius * 0.15, y0, 0.045 + r * 0.6))
            p1 = Vector((p0.x + ln, y1, z1 + r * 0.4))
            _log_into(lg, p0, p1, r, seed + k * 7, char=(0.1, 0.38))
        lg.build(name + "_logs", [
            tex_mat("logbark_" + log_color, "rough_wood", log_color, contrast=0.7, size=0.5, rough=0.8, bump=0.4, nmap=0.8, mottle=0.3),
            endgrain_mat("logend", light="#d8c2a0", dark="#a08060", bark="#4a3a2c", rings=10, bark_w=0.08)], root, sharp=40)
    return root


# =====================================================================================
# CAULDRON + POT RACK
# =====================================================================================
def cauldron(loc=(0, 0, 0), radius=0.13, ladle=True, stew=True, parent=None, name="cauldron"):
    """Black cast-iron pot: round belly, narrow neck, flared flat lip, two lugs with a wire bail
    handle standing up, stew surface and a wooden ladle leaning out. loc = bottom of the pot.
    root['bail_top'] = local z of the top of the bail (hang it from a hook there)."""
    root = _root(name, loc, 0.0, parent=parent)
    R = radius
    k = [(0.0, 0.0), (0.45, 0.015), (0.72, 0.08), (0.9, 0.2), (0.99, 0.36), (1.0, 0.48), (0.96, 0.62),
         (0.88, 0.72), (0.86, 0.78), (0.9, 0.82), (1.06, 0.85), (1.1, 0.875), (1.08, 0.9), (0.96, 0.895),
         (0.86, 0.87), (0.84, 0.8), (0.86, 0.7)]
    prof = [(r * R, z * R) for r, z in k]
    mb = MB()
    lathe(mb, prof, 32, rref=R)
    # lugs
    rim_z = 0.86 * R
    for sx in (-1, 1):
        box(mb, (sx * 1.08 * R, 0, rim_z - 0.02 * R), (0.16 * R, 0.14 * R, 0.16 * R), bevel=0.03 * R, bsegs=2)
    # bail handle: semicircle from lug to lug, plus hooked ends
    bail_h = 0.95 * R
    pts = []
    for i in range(25):
        t = math.pi * i / 24
        pts.append((math.cos(t) * 1.2 * R, 0.0, rim_z + 0.03 * R + math.sin(t) * bail_h))
    sweep(mb, pts, 0.045 * R, segs=8)
    for sx in (-1, 1):
        sweep(mb, [(sx * 1.2 * R, -0.05 * R, rim_z + 0.03 * R), (sx * 1.2 * R, 0.05 * R, rim_z + 0.03 * R)], 0.07 * R, segs=8)
    mb.build(name + "_iron", [iron_mat("iron", rust_amt=0.18)], root, sharp=40)
    root["bail_top"] = rim_z + 0.03 * R + bail_h
    if stew:
        st = MB()
        lathe(st, [(0.85 * R, 0.79 * R), (0.0, 0.79 * R)], 28, disp=lambda a, i, r, z: (r, z + 0.008 * R * _n3(math.cos(a) * 3, math.sin(a) * 3, r * 30)), polar=[True], rpol=R)
        st.build(name + "_stew", [tex_mat("stew", "dirt_floor", "#5a3418", contrast=0.25, size=0.3, rough=0.5, bump=0.15, spec=0.3, mottle=0.5, color2="#8a5a26", mottle_scale=14.0)], root, sharp=0)
    if ladle:
        ld = MB()
        a0 = Vector((-0.35 * R, 0.1 * R, 0.6 * R))
        a1 = a0 + Vector((1.0, -0.25, 1.15)).normalized() * 3.0 * R
        tube(ld, a0, a1, 0.07 * R, segs=8, bevel=0.02 * R, mi=0, mi_cap=0)
        bowl = [(0.0, 0.0), (0.25 * R, 0.01 * R), (0.33 * R, 0.08 * R), (0.36 * R, 0.17 * R), (0.3 * R, 0.17 * R), (0.0, 0.07 * R)]
        lathe(ld, bowl, 14, M=Matrix.Translation(a0 - Vector((0, 0, 0.12 * R))))
        ld.build(name + "_ladle", [M_wood("wood_ladle", "#c89b5e", size=0.3, contrast=0.6)], root, sharp=40)
    return root


def pot_rack(loc=(0, 0, 0), rot_z=0.0, width=0.85, height=0.88, chamfer=0.1, chain_to=0.5, bar=0.016,
             parent=None, name="pot_rack"):
    """Wrought-iron frame: two square posts driven into the ground, top bar with 45-degree chamfered
    corners (as in the reference), chain of links + S-hook from the middle of the bar.
    chain_to = local z of the hook bottom; root['hook_z'] holds it."""
    root = _root(name, loc, rot_z, parent=parent)
    W2 = width / 2
    c = chamfer
    mb = MB()
    pts = [(-W2, 0, -0.12), (-W2, 0, height - c), (-W2 + c, 0, height), (W2 - c, 0, height), (W2, 0, height - c), (W2, 0, -0.12)]
    sweep(mb, pts, bar, square=True)
    # small collar at the foot of each post (driven into ground)
    for sx in (-1, 1):
        box(mb, (sx * W2, 0, 0.012), (bar * 3.2, bar * 3.2, 0.024), bevel=0.006)
    # chain
    top = height - bar
    link_l, link_w, wire = 0.034, 0.018, 0.003
    z = top + 0.004
    k = 0
    while z - link_l * 0.82 > chain_to + 0.06:
        cz = z - link_l / 2
        ang = 0.0 if k % 2 == 0 else math.pi / 2
        st = []
        for i in range(16):
            t = TAU * i / 16
            hz = (link_l - link_w) / 2
            px = math.cos(t) * link_w / 2
            pz = math.sin(t) * link_w / 2 + (hz if math.sin(t) > 0 else -hz)
            st.append(Matrix.Rotation(ang, 3, "Z") @ Vector((px, 0, pz)) + Vector((0, 0, cz)))
        sweep(mb, st, wire, segs=6, closed=True)
        z -= link_l * 0.78
        k += 1
    # S-hook
    hk = []
    zt = z
    for i in range(13):
        t = math.pi * i / 12
        hk.append((0.018 * math.sin(t), 0.0, zt - 0.018 + 0.018 * math.cos(t)))
    for i in range(1, 15):
        t = math.pi * i / 14
        hk.append((-0.022 * math.sin(t), 0.0, zt - 0.036 - 0.022 + 0.022 * math.cos(t)))
    hk.append((-0.0, 0.0, zt - 0.08 + 0.012))
    sweep(mb, hk, 0.005, segs=6)
    root["hook_z"] = zt - 0.08
    mb.build(name + "_iron", [iron_mat("iron_rack", color="#151314", rust_amt=0.12)], root, sharp=40)
    return root


# =====================================================================================
# BIG JAR (real asset: ceramic_vase_02 re-glazed)
# =====================================================================================
def big_jar(loc=(0, 0, 0), height=0.4, rot_z=0.0, color="#55282a", asset=False, parent=None, name="big_jar", wscale=1.0):
    """Glossy dark red-brown clay jar: broad high shoulder, wide short-lipped mouth, body tapering
    to a narrow foot (width ~0.95 x height, like the reference). Lathe body with glaze shader using a
    real ceramic texture for surface variation. asset=True uses Poly Haven ceramic_vase_02 re-glazed
    (its flared neck is taller than the reference's)."""
    root = _root(name, loc, rot_z, parent=parent)
    if asset:
        mn, mx = _asset_bounds("ceramic_vase_02")
        s = height / (mx.z - mn.z)
        src = _asset_mat("ceramic_vase_02")
        m = retint_mat(src, "jar_glaze_" + color, color, contrast=0.35, rough=0.14, coat=0.55, spec=0.6)
        place_asset("ceramic_vase_02", root, (0, 0, -mn.z * s), (0, 0, 0), s, mats={src.name: m}, name=name)
        return root
    H = height
    k = [(0.0, 0.0), (0.27, 0.0), (0.285, 0.012), (0.285, 0.035), (0.305, 0.06), (0.36, 0.18), (0.415, 0.33),
         (0.455, 0.5), (0.472, 0.62), (0.468, 0.7), (0.445, 0.78), (0.405, 0.845), (0.36, 0.895), (0.33, 0.93),
         (0.322, 0.958), (0.338, 0.982), (0.336, 0.997), (0.318, 1.002), (0.3, 0.99), (0.296, 0.95), (0.34, 0.86),
         (0.37, 0.6), (0.0, 0.58)]
    prof = [(r * H * wscale, z * H) for r, z in k]
    mb = MB()
    lathe(mb, prof, 24, col=lambda a, i, r, z: 0.75 if i >= 18 else (1.25 if i in (15, 16, 17) else 1.0))
    mb.build(name + "_body", [glaze_mat("jar_glaze_lathe_" + color, color, glaze_z=0.05 * H)], root, sharp=0)
    return root


# =====================================================================================
# TUB (tall stave tub, pale wood, golden hoops)
# =====================================================================================
def tub(loc=(0, 0, 0), radius=0.17, height=0.56, staves=20, hoops=(0.12, 0.52, 0.84), seed=4,
        color="#e6c470", hoop_color="#d99a26", rot_z=0.0, parent=None, name="tub", hoop_h=None):
    """Tall Japanese-style stave tub (oke): pale wood staves with V-grooves and per-stave colour /
    grain offset, slight taper, rounded rim, inner floor, raised hoops (reference: golden bands)."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    R, H = radius, height
    Rb = R * 0.93
    th = 0.018
    fr = [0.0, 0.07, 0.5, 0.93]
    angles = [TAU * (k + f) / staves for k in range(staves) for f in fr]
    svar = [rng.uniform(0.82, 1.12) for _ in range(staves)]
    soff = [rng.uniform(0, 5) for _ in range(staves)]
    prof = [(Rb - th, 0.0), (Rb - 0.004, 0.0), (Rb, 0.006), (R, H - 0.006), (R - 0.004, H), (R - th + 0.004, H),
            (R - th, H - 0.006), (Rb - th, 0.06), (0.0, 0.06)]
    outer = (2, 3)

    def wall_r(z):
        return Rb + (R - Rb) * z / H

    def disp(a, i, r, z):
        if i in outer or i in (1, 4):
            fa = (a / TAU * staves) % 1.0
            g = math.exp(-(min(fa, 1 - fa) / 0.035) ** 2)
            r = r - 0.005 * g + 0.0015 * _n3(a * 3 + seed, z * 4, 0)
        return r, z

    def col(a, i, r, z):
        k = int((a / TAU * staves) + 1e-6) % staves
        return svar[k]

    mb = MB()
    lathe(mb, prof, 0, angles=angles, disp=disp, col=col, rref=R,
          uoff=lambda j: soff[(j // 4) % staves], mi=[0] * 7 + [1])
    # hoops
    hb = MB()
    for hz in hoops:
        z0 = hz * H
        hh = hoop_h if hoop_h else (0.05 if hz > 0.8 else 0.034)
        rr = wall_r(z0)
        hp = [(rr - 0.002, z0 - hh / 2), (rr + 0.002, z0 - hh / 2), (rr + 0.0045, z0 - hh / 2 + 0.003),
              (rr + 0.005, z0), (rr + 0.0045, z0 + hh / 2 - 0.003), (rr + 0.002, z0 + hh / 2), (rr - 0.002, z0 + hh / 2)]
        lathe(hb, hp, 64, closed=True, rref=rr, swap_uv=True)
    staves_m = tex_mat("tub_staves_" + color, "bamboo_veneer", color, contrast=0.55, size=0.45, rough=0.55, bump=0.2, nmap=0.5, mottle=0.2, coat=0.1, tex_rot=math.pi / 2)
    floor_m = tex_mat("tub_floor_" + color, "bamboo_veneer", color, contrast=0.5, size=0.35, rough=0.7, bump=0.2, rand=0.0, tex_rot=math.pi / 2)
    mb.build(name + "_body", [staves_m, floor_m], root, sharp=35)
    hb.build(name + "_hoops", [tex_mat("tub_hoop_" + hoop_color, "bamboo_veneer", hoop_color, contrast=0.4, size=0.5, rough=0.45, bump=0.15, nmap=0.4, coat=0.2, tex_rot=math.pi / 2)], root, sharp=50)
    return root


# =====================================================================================
# BENCH / STOOL / CRATE / LOW TABLE
# =====================================================================================
def bench(loc=(0, 0, 0), length=1.1, rot_z=0.0, height=0.33, depth=0.3, thick=0.09, leg_r=0.07, seed=2,
          color="#97582f", parent=None, name="bench"):
    """Thick slab bench on two thick round legs (inset ~22% / 19% from the ends like the reference).
    Real rough_wood texture, grain along the slab, end grain on the slab ends, legs grain vertical."""
    root = _root(name, loc, rot_z, parent=parent)
    mb = MB()
    zt = height - thick / 2
    box(mb, (0, 0, zt), (length, depth, thick), bevel=0.028, bsegs=3, grain=0, mi=0, mi_end=1, jitter=0.004, seed=seed,
        ring_r=0.32, pith=(0.0, -0.22))
    for fx in (-0.28, 0.31):
        x = fx * length
        tube(mb, (x, 0, 0.0), (x, 0, height - thick + 0.01), leg_r, segs=16, mi=2, mi_cap=1, bevel=0.012, nlen=4,
             rfn=lambda t: 1.0 + 0.06 * math.sin(math.pi * t) - 0.04 * t,
             disp=lambda a, t, s=seed + int(x * 10): leg_r * 0.03 * _n3(math.cos(a) * 2 + s, math.sin(a) * 2, t * 3))
    mb.build(name + "_wood", [M_wood("wood_bench_" + color, color),
                              endgrain_mat("bench_end_" + color, light="#c48a58", dark="#7a4524", bark="#5a3420", rings=16, bark_w=0.0),
                              M_wood("wood_bench_leg_" + color, color, contrast=0.9, size=0.6, color2="#6b3a20")], root, sharp=40)
    return root


def stool(loc=(0, 0, 0), rot_z=0.0, height=0.36, color="#a0623a", asset="painted_wooden_stool", parent=None, name="stool"):
    """Square-seat stool with four legs and low crossbars. Real asset (uniform scale to `height`,
    re-tinted to the reference's orange-brown): 'painted_wooden_stool' (default, straight legs + low
    stretchers like the reference) or 'chinese_stool'. asset=None builds a simple coded stool."""
    root = _root(name, loc, rot_z, parent=parent)
    if asset:
        mn, mx = _asset_bounds(asset)
        s = height / (mx.z - mn.z)
        mats = {}
        for o, mw in _asset_templates(asset):
            for m0 in o.data.materials:
                mats[m0.name] = retint_mat(m0, f"stool_{asset}_{m0.name}_{color}", color, contrast=0.35)
        place_asset(asset, root, (0, 0, -mn.z * s), (0, 0, 0), s, mats=mats, name=name)
        return root
    mb = MB()
    seat, th = 0.3, 0.04
    box(mb, (0, 0, height - th / 2), (seat, seat * 0.9, th), bevel=0.012, bsegs=2, grain=0, mi=0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(mb, (sx * seat * 0.38, sy * seat * 0.33, (height - th) / 2), (0.035, 0.035, height - th), bevel=0.006, grain=2)
    mb.build(name + "_wood", [M_wood("wood_stool_" + color, color)], root)
    return root


def crate(loc=(0, 0, 0), size=0.34, rot_z=0.0, height=None, color="#6d3524", lid_color="#8a4a2c", seed=6,
          parent=None, name="crate"):
    """Plank box with corner battens and an overhanging lid with cleats (reference: the red-brown
    box beside the jar). size = width; depth 0.85*size; height default 1.1*size."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    W, D = size, size * 0.85
    H = height or size * 1.1
    t = 0.016
    mb = MB()
    bh = H - 0.03
    nplank = 3
    ph = bh / nplank
    for k in range(nplank):
        zc = ph * (k + 0.5)
        hgt = ph - 0.004
        for (cx, cy, sx, sy, g) in ((0, -D / 2 + t / 2, W, t, 0), (0, D / 2 - t / 2, W, t, 0),
                                    (-W / 2 + t / 2, 0, t, D - 2 * t, 1), (W / 2 - t / 2, 0, t, D - 2 * t, 1)):
            box(mb, (cx, cy, zc), (sx, sy, hgt), bevel=0.003, bsegs=1, grain=g, mi=0, jitter=0.0015, seed=rng.randint(0, 99),
                uvoff=(rng.uniform(0, 3), rng.uniform(0, 3)))
    box(mb, (0, 0, 0.012), (W - 2 * t, D - 2 * t, 0.012), grain=0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(mb, (sx * (W / 2 + 0.004), sy * (D / 2 + 0.004), bh / 2), (0.03, 0.03, bh), bevel=0.004, grain=2, mi=0,
                uvoff=(rng.uniform(0, 3), 0))
    lid = MB()
    lt = 0.028
    box(lid, (0, 0, bh + lt / 2), (W + 0.03, D + 0.03, lt), bevel=0.005, bsegs=2, grain=0, mi=0)
    for sx in (-1, 1):
        box(lid, (sx * W * 0.32, 0, bh + lt + 0.009), (0.035, D, 0.018), bevel=0.004, grain=1, mi=0)
    mb.build(name + "_body", [M_wood("wood_crate_" + color, color, size=0.7, contrast=0.6, tex="rough_wood")], root, sharp=40)
    lc = lid_color or color
    lid.build(name + "_lid", [M_wood("wood_crate_lid_" + lc, lc, size=0.7, contrast=0.75, tex="rough_wood")], root, sharp=40)
    return root


def chest(loc=(0, 0, 0), rot_z=0.0, length=0.62, color="#5a3a28", parent=None, name="chest"):
    """Long lidded wooden chest with rope handles: Poly Haven wooden_crate_01, uniform scale."""
    root = _root(name, loc, rot_z, parent=parent)
    mn, mx = _asset_bounds("wooden_crate_01")
    s = length / (mx.x - mn.x)
    mats = {}
    for o, mw in _asset_templates("wooden_crate_01"):
        m = o.data.materials[0]
        mats[m.name] = retint_mat(m, "chest_" + color, color, contrast=0.8)
    place_asset("wooden_crate_01", root, (0, 0, -mn.z * s), (0, 0, 0), s, mats=mats, name=name)
    return root


def _bowl_into(mb, M, r, h, mi_out=0, mi_in=1):
    k = [(0.0, 0.0), (0.42, 0.0), (0.45, 0.05), (0.42, 0.1), (0.62, 0.22), (0.86, 0.5), (0.98, 0.85), (1.0, 1.0),
         (0.95, 1.0), (0.92, 0.86), (0.8, 0.52), (0.55, 0.28), (0.0, 0.2)]
    prof = [(a * r, b * h) for a, b in k]
    lathe(mb, prof, 24, M=M, mi=[mi_out] * 8 + [mi_in] * 4, rref=r)


def low_table_with_bowls(loc=(0, 0, 0), rot_z=0.0, length=0.62, width=0.36, height=0.12, bowls=3, seed=8,
                         color="#5e2a22", bowl_color="#5a1e18", parent=None, name="low_table"):
    """Low lacquered tray-table (raised rim, four short square legs) with small lacquer bowls.
    Real lacquered_cherry_wood texture."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    mb = MB()
    tt = 0.03
    ztop = height - tt / 2
    for sy in (-1, 1):  # apron boards under the top hide most of the legs (reference: solid front face)
        box(mb, (0, sy * (width / 2 - 0.03), height - tt - 0.025), (length - 0.06, 0.016, 0.05), bevel=0.003, grain=0)
    for sx in (-1, 1):
        box(mb, (sx * (length / 2 - 0.03), 0, height - tt - 0.025), (0.016, width - 0.08, 0.05), bevel=0.003, grain=1)
    box(mb, (0, 0, ztop), (length, width, tt), bevel=0.004, bsegs=2, grain=0)
    rim_h, rim_t = 0.018, 0.014
    for sy in (-1, 1):
        box(mb, (0, sy * (width / 2 - rim_t / 2), height + rim_h / 2), (length, rim_t, rim_h), bevel=0.004, grain=0)
    for sx in (-1, 1):
        box(mb, (sx * (length / 2 - rim_t / 2), 0, height + rim_h / 2), (rim_t, width - 2 * rim_t, rim_h), bevel=0.004, grain=1)
    for sx in (-1, 1):
        for sy in (-1, 1):
            box(mb, (sx * (length / 2 - 0.035), sy * (width / 2 - 0.035), (height - tt) / 2), (0.03, 0.03, height - tt),
                bevel=0.004, grain=2)
    tm = tex_mat("lacquer_" + color, "lacquered_cherry_wood", color, contrast=0.45, size=0.6, rough=0.3, bump=0.05, nmap=0.3, coat=0.35, spec=0.5)
    mb.build(name + "_wood", [tm], root, sharp=40)
    bw = MB()
    for k in range(bowls):
        x = (k - (bowls - 1) / 2) * length * 0.3 + rng.uniform(-0.02, 0.02)
        y = rng.uniform(-0.05, 0.05)
        r = rng.uniform(0.05, 0.06)
        _bowl_into(bw, Matrix.Translation((x, y, height)), r, r * 0.75)
    bw.build(name + "_bowls", [tex_mat("bowl_out_" + bowl_color, "lacquered_cherry_wood", bowl_color, contrast=0.35, size=0.3, rough=0.25, bump=0.0, coat=0.5, spec=0.5),
                               tex_mat("bowl_in", "lacquered_cherry_wood", "#8a2a1e", contrast=0.3, size=0.3, rough=0.3, bump=0.0, coat=0.5)], root, sharp=0)
    return root


# =====================================================================================
# TENT (canvas ridge tent)
# =====================================================================================
def _peg_into(mb, pos, outward, tilt=0.35, h=0.2, s=0.024):
    out = Vector((outward[0], outward[1], 0)).normalized()
    up = (Vector((0, 0, 1)) * math.cos(tilt) + out * math.sin(tilt)).normalized()
    M, _ = _frame(Vector(pos) - up * h * 0.45, Vector(pos) + up * h * 0.55)
    box(mb, (0, 0, h / 2), (s, s * 1.3, h), M=M, bevel=0.004, bsegs=1, grain=2)
    box(mb, (0, 0, h * 0.86), (s * 1.6, s * 1.4, s * 0.6), M=M, bevel=0.003, bsegs=1, grain=2)  # head / notch block
    return Vector(pos) + up * h * 0.5


def _rope_line(mb, a, b, sag=0.02, r=0.0055, n=10):
    a, b = Vector(a), Vector(b)
    pts = [a.lerp(b, t) - Vector((0, 0, sag * 4 * t * (1 - t))) for t in [k / n for k in range(n + 1)]]
    sweep(mb, pts, r, segs=6)


def tent_ridge(loc=(0, 0, 0), rot_z=0.0, length=3.0, width=2.6, height=1.6, door_open=0.12, sag=0.05, npeg=4,
               seed=9, color="#d8cfb8", pole_color="#3a2e28", parent=None, name="tent"):
    """Canvas ridge (A-frame) tent, ridge along Y, door end facing -Y.
    Roof panels sag between ridge and pegged hem (scalloped between pegs), lighter ridge cover strip,
    dark edge binding, two door flaps (door_open 0..1 pulls the lower inner corners aside),
    front/back poles poking above the ridge with knobs, guy ropes to pegs, hem pegs."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    W2, L2, H = width / 2, length / 2, height
    nu, nv = 14, 6 * npeg
    nrm = {s: Vector((s * H, 0, W2)).normalized() for s in (-1, 1)}
    slope = math.hypot(W2, H)

    def roof(s, u, v):
        y = -L2 + v * length
        x = s * u * W2
        z = H * (1 - u)
        fl = max(0.0, (u - 0.86) / 0.14)
        x += s * 0.1 * fl * fl
        z -= 0.02 * fl * fl
        z -= sag * 0.7 * math.sin(math.pi * v) * (1 - u)
        p = Vector((x, y, z))
        belly = sag * math.sin(math.pi * u) * (0.55 + 0.45 * math.sin(math.pi * v))
        p -= nrm[s] * belly
        # wrinkles radiating up from the hem pegs
        ph = v * npeg
        p += nrm[s] * 0.028 * math.cos(TAU * ph) * u ** 2.2
        p += nrm[s] * 0.008 * math.sin(TAU * v * npeg * 3 + 1.3) * u ** 1.5
        p += nrm[s] * 0.005 * _n3(u * 3 + seed, v * 6, s)
        if u > 0.82:
            p.z += 0.055 * abs(math.sin(math.pi * ph)) * ((u - 0.82) / 0.18) ** 1.5
        return p

    can = MB()
    for s in (-1, 1):
        P = [[roof(s, i / nu, j / nv) for j in range(nv + 1)] for i in range(nu + 1)]
        if s < 0:
            P = [list(reversed(r)) for r in P]
        grid(can, P, mi=0)
    # end walls: two flaps each (front door / back closed)
    nf = 10
    for end, v in ((-1, 0.0), (1, 1.0)):
        for s in (-1, 1):
            apex = roof(s, 0.0, v)
            rows = []
            for i in range(1, nf + 1):
                t = i / nf
                edge = roof(s, t, v)
                cen = Vector((0.0, edge.y, edge.z if t < 0.999 else 0.0))
                cen = Vector((0.0, apex.y, apex.z * (1 - t)))
                row = []
                nj = max(2, int(6 * t) + 1)
                for j in range(nj + 1):
                    w = j / nj
                    p = edge.lerp(cen, w)
                    p.y -= end * sag * 0.4 * math.sin(math.pi * t) * math.sin(math.pi * w)  # sag inward
                    if end < 0 and door_open > 0:
                        f = door_open * (t ** 2) * (w ** 1.6)
                        p.x += s * f * W2 * 0.6
                        p.y -= f * 0.18
                        p.z += f * H * 0.18
                    p.x -= s * 0.004 * w  # flaps meet with a tiny overlap
                    row.append(p)
                rows.append(row)
            # triangulate fan rows of varying width
            ia = can.vert(apex)
            prev = [ia]
            prev_uv = [(0.0, 0.0)]
            for i, row in enumerate(rows):
                ids = [can.vert(p) for p in row]
                uvs = [((p.x), (H - p.z)) for p in row]
                # stitch prev (m points) to ids (n points) with triangles
                a, b = 0, 0
                m, n = len(prev), len(ids)
                while a < m - 1 or b < n - 1:
                    if a < m - 1 and (b >= n - 1 or (a + 1) / max(m - 1, 1) <= (b + 1) / max(n - 1, 1)):
                        tri = [prev[a], ids[b], prev[a + 1]]
                        tuv = [prev_uv[a], uvs[b], prev_uv[a + 1]]
                        a += 1
                    else:
                        tri = [prev[a], ids[b], ids[b + 1]]
                        tuv = [prev_uv[a], uvs[b], uvs[b + 1]]
                        b += 1
                    can.face(tri if (s * end) > 0 else tri[::-1], tuv if (s * end) > 0 else tuv[::-1], 0)
                prev, prev_uv = ids, uvs
    can.build(name + "_canvas", [M_canvas("canvas_" + color, color)], root, sharp=0, solidify=0.008)
    # ridge cover strip (lighter double layer) + edge binding
    rc = MB()
    for s in (-1, 1):
        P = [[roof(s, i / 6 * 0.11, j / nv) + nrm[s] * 0.006 for j in range(nv + 1)] for i in range(7)]
        if s < 0:
            P = [list(reversed(r)) for r in P]
        grid(rc, P)
    rc.build(name + "_ridgecover", [tex_mat("canvas_ridge", "hessian_380", "#e8e2d0", contrast=0.3, size=0.5, rough=0.9, bump=0.1, mottle=0.2)], root, sharp=0, solidify=0.006)
    rp = MB()
    for v in (0.0, 1.0):
        for s in (-1, 1):
            sweep(rp, [roof(s, i / 12, v) + Vector((0, (-0.01 if v == 0 else 0.01), 0)) for i in range(13)], 0.011, segs=6)
    for s in (-1, 1):
        sweep(rp, [roof(s, 1.0, j / nv) + nrm[s] * 0.004 for j in range(nv + 1)], 0.009, segs=6)
    rp.build(name + "_binding", [tex_mat("tent_binding", "hessian_230", "#4a3b2e", contrast=0.4, size=0.2, rough=0.9, bump=0.2)], root, sharp=0)
    # poles, ridge pole, pegs, ropes
    wd = MB()
    ro = MB()
    for end in (-1, 1):
        y = end * (L2 + 0.025)
        tube(wd, (0, y, -0.1), (0, y, H + 0.24), 0.028, segs=10, bevel=0.005, mi=0, mi_cap=1)
        lathe(wd, [(0, 0), (0.03, 0.005), (0.042, 0.03), (0.035, 0.055), (0.0, 0.065)], 10, M=Matrix.Translation((0, y, H + 0.22)), mi=0)
        ptop = Vector((0, y, H + 0.18))
        pg = Vector((0, end * (L2 + 1.15), 0))
        top = _peg_into(wd, pg, (0, end, 0))
        _rope_line(ro, ptop, top + Vector((0, -end * 0.01, -0.03)), sag=0.03)
    tube(wd, (0, -L2, H - 0.035), (0, L2, H - 0.035), 0.025, segs=8, mi=0, mi_cap=1)
    for s in (-1, 1):
        for v in (0.2, 0.8):
            a = roof(s, 0.48, v) + nrm[s] * 0.01
            pg = Vector((s * (W2 + 0.75), a.y + rng.uniform(-0.05, 0.05), 0))
            top = _peg_into(wd, pg, (s, 0, 0))
            _rope_line(ro, a, top + Vector((-s * 0.01, 0, -0.03)), sag=0.02)
        for j in range(npeg + 1):
            v = j / npeg
            hm = roof(s, 1.0, v)
            pg = Vector((hm.x + s * 0.09, hm.y, 0))
            top = _peg_into(wd, pg, (s, 0, 0), h=0.16, tilt=0.45)
            _rope_line(ro, hm + Vector((0, 0, 0.01)), top + Vector((-s * 0.008, 0, -0.025)), sag=0.003, r=0.005, n=3)
    wd.build(name + "_wood", [M_wood("wood_pole_" + pole_color, pole_color, size=0.6, contrast=0.6),
                              endgrain_mat("pole_end", rings=6)], root, sharp=40)
    ro.build(name + "_ropes", [rope_mat("rope_guy", "#8a7454", r=0.0055)], root, sharp=0)
    root["size"] = (width, length, height)
    return root


# =====================================================================================
# CART (two-wheel hand cart with rolled bales)
# =====================================================================================
def _wheel_into(wood, iron, center, R, spokes=10, width=0.07, seed=0, mi_end=1):
    Mw = Matrix.Translation(center) @ Matrix.Rotation(-math.pi / 2, 4, "X")
    Ri = R - 0.075
    rim = [(Ri, -width / 2), (Ri + 0.004, -width / 2 - 0.004), (R - 0.016, -width / 2 - 0.004), (R - 0.012, -width / 2),
           (R - 0.012, width / 2), (R - 0.016, width / 2 + 0.004), (Ri + 0.004, width / 2 + 0.004), (Ri, width / 2)]
    lathe(wood, rim, 48, M=Mw, closed=True, swap_uv=True, rref=R)
    tyre = [(R - 0.013, -width / 2 + 0.003), (R, -width / 2 + 0.004), (R, width / 2 - 0.004), (R - 0.013, width / 2 - 0.003)]
    lathe(iron, tyre, 48, M=Mw, closed=True, swap_uv=True, rref=R)
    hub = [(0.0, -0.15), (0.035, -0.15), (0.05, -0.135), (0.06, -0.1), (0.075, -0.05), (0.082, 0.0), (0.075, 0.05),
           (0.06, 0.1), (0.05, 0.135), (0.035, 0.15), (0.0, 0.15)]
    lathe(wood, hub, 16, M=Mw, mi=[mi_end] + [0] * 8 + [mi_end], polar=[True] + [False] * 8 + [True], rref=0.08)
    for zz in (-0.1, 0.1):
        lathe(iron, [(0.062, zz - 0.012), (0.066, zz - 0.012), (0.066, zz + 0.012), (0.062, zz + 0.012)], 16, M=Mw, closed=True, swap_uv=True)
    for k in range(spokes):
        a = TAU * k / spokes + seed
        d = Vector((math.cos(a), math.sin(a), 0))
        p0 = Mw @ (d * 0.06)
        p1 = Mw @ (d * (Ri + 0.01))
        tube(wood, p0, p1, 0.021, segs=8, rfn=lambda t: 1.0 - 0.25 * t, bevel=0.0, nlen=2, caps=False)


def cart(loc=(0, 0, 0), rot_z=0.0, wheel_r=0.5, bed_len=1.95, bed_w=0.86, shaft_len=2.0, bales=True,
         bale_r=0.18, bale_len=0.9, seed=12, color="#4e3d30", parent=None, name="cart", bale_layout="2x2+2", bale_color="#cf9a3c", wheel_x=0.0, bale_dx=0.0, bale_dz=0.0, rails=True):
    """Two-wheel wooden hand cart (daihachi-guruma style) as in the reference: the slatted bed sits on
    top of the wheels (bolsters down to the axle), the two side beams run on as shafts that slope down
    to a T handle bar resting on the ground (front = +X). Spoked wheels with iron tyres and hub bands,
    low side rails on stakes. Loaded with rolled straw bales (bottom 2x2, top 1x2) tied down with ropes."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    R = wheel_r
    track = bed_w - 0.1
    wood, iron = MB(), MB()
    for sy in (-1, 1):
        _wheel_into(wood, iron, Vector((wheel_x, sy * track / 2, R)), R, seed=0.15 * sy)
    tube(wood, (wheel_x, -track / 2 - 0.12, R), (wheel_x, track / 2 + 0.12, R), 0.035, segs=12, mi=0, mi_cap=1)
    zb = 2 * R + 0.065  # side beam centre
    for sy in (-1, 1):  # bolsters axle -> beams, inboard of the wheels
        y = sy * (track / 2 - 0.09)
        box(wood, (wheel_x, y, (R + zb) / 2 - 0.02), (0.13, 0.07, zb - R + 0.02), bevel=0.01, bsegs=2, grain=2, mi=0, mi_end=1, ring_r=0.08, pith=(0, 0))
    wood.build(name + "_wheels", [M_wood("wood_cart_" + color, color, size=0.8, contrast=0.8, tex="weathered_planks", mottle=0.3),
                                  endgrain_mat("cart_end", light="#8a6a4a", dark="#5a4030", bark="#3a2a20", rings=8, bark_w=0.0)], root, sharp=40)
    iron.build(name + "_iron", [iron_mat("iron_cart", rust_amt=0.35)], root, sharp=40)
    bm = MB()
    x0, xb = -bed_len / 2, bed_len / 2
    x1 = xb + shaft_len
    for sy in (-1, 1):
        y = sy * (bed_w / 2 - 0.05)
        pts = [(x0, y, zb), (xb, y, zb), (xb + 0.12, y, zb - 0.03), (x1, y * 0.8, 0.05)]
        sweep(bm, pts, 0.04, square=True)
    box(bm, (x1 - 0.04, 0, 0.045), (0.07, bed_w * 0.8 + 0.3, 0.06), bevel=0.012, bsegs=2, grain=1, mi=0, mi_end=1, ring_r=0.05, pith=(0, 0))
    n = int(bed_len / 0.16)
    for k in range(n):
        x = x0 + (k + 0.5) * bed_len / n
        box(bm, (x, 0, zb + 0.052), (bed_len / n - 0.012, bed_w, 0.024), bevel=0.004, bsegs=1, grain=1, mi=0, mi_end=1,
            jitter=0.002, seed=k, uvoff=(rng.uniform(0, 4), rng.uniform(0, 4)), ring_r=0.15)
    for sy in ((-1, 1) if rails else ()):
        y = sy * (bed_w / 2 - 0.02)
        for k in range(4):
            x = x0 + 0.08 + k * (bed_len - 0.16) / 3
            box(bm, (x, y, zb + 0.17), (0.04, 0.035, 0.24), bevel=0.006, grain=2, mi=0, mi_end=1, ring_r=0.05, pith=(0, 0))
        box(bm, (0, y, zb + 0.27), (bed_len, 0.045, 0.05), bevel=0.008, bsegs=2, grain=0, mi=0, mi_end=1, ring_r=0.06, pith=(0, 0))
    bm.build(name + "_bed", [M_wood("wood_cart_" + color, color), endgrain_mat("cart_end")], root, sharp=40)
    top_z = zb + 0.064
    if bales and bale_layout == "2":   # his frame01: one big pale bale on the bed and one stacked on top (2 high)
        for k, (bx, by, bz) in enumerate(((0, 0, 0), (bale_r * 0.15, 0, bale_r * 1.85))):
            straw_bale((bx + bale_dx, by, top_z + bz + bale_dz), rng.uniform(-0.04, 0.04), bale_r, bale_len, 4, seed=seed + k, color=bale_color,
                       strap_color="#2a2418", parent=root, name=f"{name}_bale{k}")
        bales = False
    if bales and bale_layout == "3":   # his: three big pale cylinders lying along the bed, two below and one on top
        for k, (bx, by, bz) in enumerate(((-bed_len * 0.22, -bale_r * 0.95, 0), (bed_len * 0.22, bale_r * 0.95, 0), (0, 0, bale_r * 1.6))):
            straw_bale((bx + bale_dx, by, top_z + bz + bale_dz), rng.uniform(-0.04, 0.04), bale_r, bale_len, 4, seed=seed + k, color=bale_color,
                       strap_color="#2a2418", parent=root, name=f"{name}_bale{k}")
        bales = False
    if bales:
        fl = 0.93
        for k, (bx, by) in enumerate(((-bed_len / 4, -bale_r * 1.0), (-bed_len / 4, bale_r * 1.0), (bed_len / 4, -bale_r * 1.0), (bed_len / 4, bale_r * 1.0))):
            straw_bale((bx + rng.uniform(-0.03, 0.03), by, top_z), rng.uniform(-0.03, 0.03), bale_r, bale_len, 4, seed=seed + k, color=bale_color, strap_color="#2a2418", parent=root, name=f"{name}_bale{k}")
        for k, bx in enumerate((-bed_len / 4, bed_len / 4)):
            straw_bale((bx + rng.uniform(-0.03, 0.03), 0, top_z + bale_r * 2 * fl * 0.8), rng.uniform(-0.03, 0.03), bale_r, bale_len, 4,
                       seed=seed + 10 + k, color=bale_color, strap_color="#2a2418", parent=root, name=f"{name}_baletop{k}")
        ro = MB()
        ztop = top_z + bale_r * 2 * fl * 0.8 + bale_r * 2 * fl + 0.008
        zr = zb + 0.29
        yr = bed_w / 2 - 0.02
        for bx in (-bed_len / 4 - bale_len * 0.2, bed_len / 4 + bale_len * 0.2):
            pts = []
            for i in range(21):
                t = math.pi * i / 20
                pts.append((bx, -math.cos(t) * yr, zr + (math.sin(t) ** 0.55) * (ztop - zr)))
            sweep(ro, pts, 0.007, segs=6)
        ro.build(name + "_ropes", [rope_mat("rope_cart", "#6e5a40", r=0.007)], root, sharp=0)
    return root


# =====================================================================================
# HUT (low long building, flat dark roof) and TOWER
# =====================================================================================
def hut(loc=(0, 0, 0), length=6.0, rot_z=0.0, depth=3.0, height=1.9, seed=14, wall_color="#4a3e36",
        roof_color="#2e2b2c", trim_color="#8c7a64", parent=None, name="hut"):
    """Low long timber building: plank walls between square posts, sill and wall-plate beams,
    a door opening and barred (lattice) windows on the front (-Y), flat dark board roof with a
    slight pitch, overhang and a lighter fascia band (reference: far left)."""
    root = _root(name, loc, rot_z, parent=parent)
    rng = random.Random(seed)
    L2, D2, H = length / 2, depth / 2, height
    wall = MB()
    frame = MB()
    dark = MB()
    t = 0.05
    door_x = -L2 + length * 0.3
    door_w, door_h = 0.9, 1.6
    wins = [L2 - length * 0.22, L2 - length * 0.52]
    # walls: split the front into pieces around the door/windows
    def wall_piece(x0, x1, z0, z1, y, g=0):
        if x1 - x0 < 0.01 or z1 - z0 < 0.01:
            return
        box(wall, ((x0 + x1) / 2, y, (z0 + z1) / 2), (x1 - x0, t, z1 - z0), grain=2, mi=0, uvoff=(x0 * 0.0, 0))
    # front
    cuts = sorted([(door_x - door_w / 2, door_x + door_w / 2, 0.0, door_h)] + [(w - 0.45, w + 0.45, 0.85, 1.45) for w in wins])
    xs = -L2
    for (a, b, z0, z1) in cuts:
        wall_piece(xs, a, 0, H, -D2)
        wall_piece(a, b, 0, z0, -D2)
        wall_piece(a, b, z1, H, -D2)
        xs = b
    wall_piece(xs, L2, 0, H, -D2)
    box(wall, (0, D2, H / 2), (length, t, H), grain=2)
    for sx in (-1, 1):
        box(wall, (sx * L2, 0, H / 2), (t, depth, H), grain=2)
    # posts, sill, wall plate
    for k in range(int(length / 1.8) + 1):
        x = -L2 + k * length / int(length / 1.8)
        for y in (-D2, D2):
            box(frame, (x, y, H / 2), (0.12, 0.12, H), bevel=0.01, grain=2, mi=0, mi_end=1, ring_r=0.1, pith=(0, 0))
    for y in (-D2, D2):
        box(frame, (0, y - 0.0, 0.08), (length + 0.12, 0.13, 0.16), bevel=0.01, grain=0, mi=0, mi_end=1, ring_r=0.1, pith=(0, 0))
        box(frame, (0, y, H - 0.08), (length + 0.12, 0.14, 0.16), bevel=0.01, grain=0, mi=0, mi_end=1, ring_r=0.1, pith=(0, 0))
    # door frame + window lattice
    for sx in (-1, 1):
        box(frame, (door_x + sx * (door_w / 2 + 0.04), -D2 - 0.02, door_h / 2), (0.08, 0.1, door_h), bevel=0.008, grain=2)
    box(frame, (door_x, -D2 - 0.02, door_h + 0.05), (door_w + 0.24, 0.12, 0.1), bevel=0.008, grain=0)
    for w in wins:
        box(frame, (w, -D2 - 0.02, 0.8), (1.0, 0.09, 0.07), bevel=0.006, grain=0)
        box(frame, (w, -D2 - 0.02, 1.5), (1.0, 0.09, 0.07), bevel=0.006, grain=0)
        for k in range(7):
            box(frame, (w - 0.39 + k * 0.13, -D2 - 0.01, 1.15), (0.035, 0.035, 0.62), bevel=0.004, grain=2)
    # dark interior behind openings
    box(dark, (0, 0, H / 2), (length - 0.2, depth - 0.2, H - 0.05), grain=2)
    # roof
    roof = MB()
    ov, ovf = 0.35, 0.5
    rt = 0.08
    pitch = math.radians(4)
    Mr = Matrix.Translation((0, 0, H + 0.02)) @ Matrix.Rotation(-pitch, 4, "X")
    box(roof, (0, 0, rt / 2), (length + 2 * ov, depth + 2 * ovf, rt), M=Mr, bevel=0.01, grain=1, mi=0)
    for k in range(int((length + 2 * ov) / 0.5)):
        x = -L2 - ov + 0.25 + k * 0.5
        box(roof, (x, 0, rt + 0.015), (0.06, depth + 2 * ovf, 0.03), M=Mr, bevel=0.006, grain=1, mi=0)
    for sy in (-1, 1):
        box(roof, (0, sy * (D2 + ovf), rt / 2 + 0.005), (length + 2 * ov + 0.05, 0.04, rt + 0.09), M=Mr, bevel=0.006, grain=0, mi=1)
    for sx in (-1, 1):
        box(roof, (sx * (L2 + ov), 0, rt / 2 + 0.005), (0.04, depth + 2 * ovf, rt + 0.09), M=Mr, bevel=0.006, grain=1, mi=1)
    wall.build(name + "_walls", [tex_mat("hut_wall_" + wall_color, "weathered_plank_siding", wall_color, contrast=0.8, size=1.6, rough=0.85, bump=0.4, nmap=0.8, tex_rot=math.pi / 2, mottle=0.3, grime=(0.4, "#2a221d", 0.4))], root, sharp=40)
    frame.build(name + "_frame", [M_wood("hut_timber", "#3a2f29", size=1.0, contrast=0.8), endgrain_mat("hut_end", light="#7a6450", dark="#4a3a2c", rings=8, bark_w=0.0)], root, sharp=40)
    dark.build(name + "_inside", [solid_mat("hut_inside", "#0d0b0a", rough=1.0)], root, sharp=0)
    roof.build(name + "_roof", [tex_mat("hut_roof_" + roof_color, "weathered_planks", roof_color, contrast=0.7, size=1.5, rough=0.9, bump=0.4, nmap=0.8, mottle=0.3),
                                M_wood("hut_fascia_" + trim_color, trim_color, size=1.0, contrast=0.6)], root, sharp=40)
    return root


def tower(loc=(0, 0, 0), rot_z=0.0, height=3.6, width=0.5, depth=0.16, color="#35271f", emblem_color="#c9bda4",
          parent=None, name="tower"):
    """Tall dark rectangular pillar (banner-board) with a lighter divider band, a round crest emblem
    (ring + inner mark) near the top on both faces, a thin pole along the right edge poking above the
    top with a knob finial, sleeve rings tying it to the pole, and a low plinth."""
    root = _root(name, loc, rot_z, parent=parent)
    W, Hh, Dp = width, height, depth
    mb = MB()
    box(mb, (0, 0, Hh / 2 + 0.06), (W, Dp, Hh - 0.12), bevel=0.012, bsegs=2, grain=2)
    band_z = Hh - 1.65 * W
    em = MB()
    for fy in (-1, 1):
        y = fy * (Dp / 2 + 0.004)
        box(em, (0, y, band_z), (W - 0.02, 0.01, 0.028), bevel=0.003, grain=0)
        cz = Hh - 0.83 * W
        Mf = Matrix.Translation((0, y, cz)) @ Matrix.Rotation(fy * math.pi / 2, 4, "X")
        ro, ri = 0.4 * W, 0.34 * W
        lathe(em, [(ri, 0.0), (ro, 0.0), (ro, 0.008), (ri, 0.008)], 48, M=Mf, closed=True, polar=[True, False, True, False], rpol=ro)
        # inner mark: small roofed shrine/bell silhouette (stylised crest)
        lathe(em, [(0.0, 0.0), (0.06 * W, 0.0), (0.09 * W, 0.006), (0.0, 0.007)], 24, M=Mf @ Matrix.Translation((0, 0.06 * W, 0)))
        for (px, pz, sx, sz) in ((0, 0.13 * W, 0.34 * W, 0.04 * W), (0, -0.06 * W, 0.2 * W, 0.17 * W), (0, -0.17 * W, 0.3 * W, 0.035 * W)):
            Mb = Matrix.Translation((px, y, cz + pz))
            box(em, (0, 0, 0), (sx, 0.012, sz), M=Mb, bevel=0.002, grain=0)
    # pole + finial + sleeve rings
    px = W / 2 + 0.035
    wd = MB()
    tube(wd, (px, 0, 0.0), (px, 0, Hh + 0.35), 0.024, segs=10, bevel=0.004, mi=0, mi_cap=1)
    lathe(wd, [(0, 0), (0.03, 0.01), (0.04, 0.04), (0.02, 0.08), (0.0, 0.09)], 12, M=Matrix.Translation((px, 0, Hh + 0.33)))
    for k in range(6):
        z = 0.4 + k * (Hh - 0.6) / 5
        lathe(wd, [(0.024, z - 0.02), (0.033, z - 0.015), (0.033, z + 0.015), (0.024, z + 0.02)], 12, closed=True, swap_uv=True)
    box(wd, (0.02, 0, 0.06), (W + 0.16, Dp + 0.12, 0.12), bevel=0.015, bsegs=2, grain=0, mi=2)
    mb.build(name + "_board", [tex_mat("tower_cloth_" + color, "hessian_380", color, contrast=0.35, size=0.6, rough=0.85, bump=0.15, nmap=0.4, mottle=0.25, grime=(0.6, "#1e1714", 0.4))], root, sharp=40)
    em.build(name + "_emblem", [tex_mat("tower_emblem", "hessian_380", emblem_color, contrast=0.3, size=0.4, rough=0.8, bump=0.1)], root, sharp=0)
    wd.build(name + "_pole", [M_wood("tower_pole", "#2e2520", size=0.8, contrast=0.6), endgrain_mat("pole_end"),
                              tex_mat("tower_plinth", os.path.join(ASSETS, "stone_01", "textures", "stone_01_diff_1k.jpg"), "#55504c", contrast=0.6, size=0.5, proj="BOX", rough=0.9, bump=0.3)], root, sharp=40)
    return root


# =====================================================================================
# LANTERN (real asset, bonus: seen in another frame of the same video)
# =====================================================================================
def lantern(loc=(0, 0, 0), rot_z=0.0, height=0.29, lit=True, glow="#ffb35c", strength=6.0, parent=None, name="lantern"):
    """Hurricane oil lantern: Poly Haven Lantern_01 (CC0), optional warm point light inside."""
    root = _root(name, loc, rot_z, parent=parent)
    mn, mx = _asset_bounds("Lantern_01")
    s = height / (mx.z - mn.z)
    place_asset("Lantern_01", root, (0, 0, -mn.z * s), (0, 0, 0), s, name=name)
    if lit:
        ld = bpy.data.lights.new(name + "_light", "POINT")
        ld.energy = strength
        ld.color = C(glow)[:3]
        ld.shadow_soft_size = 0.02
        lo = bpy.data.objects.new(name + "_light", ld)
        _coll().objects.link(lo)
        lo.parent = root
        lo.location = (0, 0, height * 0.42)
    return root


# registry for lineups / builders
PROPS = {
    "tent_ridge": tent_ridge, "cart": cart, "straw_bale": straw_bale, "bale_stack": bale_stack,
    "big_jar": big_jar, "cauldron": cauldron, "pot_rack": pot_rack, "firewood_stack": firewood_stack,
    "tub": tub, "bench": bench, "stool": stool, "crate": crate, "chest": chest,
    "low_table_with_bowls": low_table_with_bowls, "fire_ring": fire_ring, "hut": hut, "tower": tower,
    "lantern": lantern,
}
