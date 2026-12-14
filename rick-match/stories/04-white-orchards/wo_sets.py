"""04-white-orchards (v2): Real Poly Haven branching trees (shared-mesh instanced with textured
kaolin clay_mix shader), real food_apple_01 fruit, hand-drawn vec/rick10 insect sprite cards
lit live by flatshade, soft feathered spray mist, burlap sacks, real-apple sun-shield macro,
and clean un-inked fences/foliage per rick-style-short SKILL.md rules.
"""
import glob
import math
import os
import random
import sys
import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector, noise

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KIT2 = os.path.join(ROOT, "kit2")
for _p in (ROOT, KIT2):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import props_lib as P
import flatshade

A = os.path.join(ROOT, "assets")
TEX = os.path.join(HERE, "tex")
KEY_ANGLE = 2.5
SKY = {"az": None, "mp": None}


def lin(h, a=1.0):
    h = h.lstrip("#")
    return tuple(((int(h[i:i + 2], 16) / 255.0) ** 2.2) for i in (0, 2, 4)) + (a,)


def link(o, coll=None):
    (coll or bpy.context.scene.collection).objects.link(o)
    return o


def empty(name, loc=(0, 0, 0), parent=None):
    e = bpy.data.objects.new(name, None)
    e.location = loc
    if parent is not None:
        e.parent = parent
    return link(e)


def _img(path, nc=False):
    im = bpy.data.images.load(path, check_existing=True)
    if nc:
        im.colorspace_settings.name = "Non-Color"
    return im


def render_settings(samples=160, w=1080, h=1920):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU"
    try:
        pr = bpy.context.preferences.addons["cycles"].preferences
        pr.compute_device_type = "OPTIX"
        pr.get_devices()
        for d in pr.devices:
            d.use = True
    except Exception as e:
        print("gpu init note:", e)
    sc.cycles.samples = samples
    sc.cycles.seed = 0
    sc.cycles.use_animated_seed = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    try:
        sc.cycles.denoising_prefilter = "ACCURATE"
        sc.cycles.denoising_quality = "HIGH"
    except Exception:
        pass
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.cycles.transmission_bounces = 8
    sc.cycles.volume_bounces = 1
    sc.cycles.transparent_max_bounces = 32
    sc.cycles.sample_clamp_indirect = 8.0
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.render.use_motion_blur = False
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "16"
    sc.render.film_transparent = False


def hdri_sun_az(img):
    import numpy as np
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    lum = px[h // 2:, :, 0] + px[h // 2:, :, 1] + px[h // 2:, :, 2]
    _, i = np.unravel_index(np.argmax(lum), lum.shape)
    th = ((i + 0.5) / w - 0.5) * 2 * math.pi
    return math.degrees(math.pi - th)


def sky(hdri, strength=1.0, rot=0.0, tint=None, sky_only=None, sun_az=None, sat=1.0, grad=None):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("sky")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    N = nt.nodes
    L = nt.links.new
    bg = N["Background"]
    out = N["World Output"]
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.name = "sky_map"
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(rot))
    env = N.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(os.path.join(A, "dl_hdri", hdri), check_existing=True)
    if sun_az is not None:
        rot = hdri_sun_az(env.image) - sun_az
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(rot))
    SKY["az"] = ((hdri_sun_az(env.image) + 180.0 - rot + 180.0) % 360.0) - 180.0
    SKY["mp"] = mp
    L(tc.outputs["Generated"], mp.inputs["Vector"])
    L(mp.outputs["Vector"], env.inputs["Vector"])
    col = env.outputs["Color"]
    if tint:
        mx = N.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        mx.blend_type = "MULTIPLY"
        mx.inputs["Factor"].default_value = 1.0
        L(col, mx.inputs["A"])
        mx.inputs["B"].default_value = lin(tint)
        col = mx.outputs["Result"]

    mp_lit = N.new("ShaderNodeMapping")
    mp_lit.inputs["Rotation"].default_value = mp.inputs["Rotation"].default_value
    env_lit = N.new("ShaderNodeTexEnvironment")
    env_lit.image = env.image
    L(tc.outputs["Generated"], mp_lit.inputs["Vector"])
    L(mp_lit.outputs["Vector"], env_lit.inputs["Vector"])
    col_lit = env_lit.outputs["Color"]
    if tint:
        mx2 = N.new("ShaderNodeMix")
        mx2.data_type = "RGBA"
        mx2.blend_type = "MULTIPLY"
        mx2.inputs["Factor"].default_value = 1.0
        L(col_lit, mx2.inputs["A"])
        mx2.inputs["B"].default_value = lin(tint)
        col_lit = mx2.outputs["Result"]

    clampn = N.new("ShaderNodeVectorMath")
    clampn.operation = "MINIMUM"
    L(col_lit, clampn.inputs[0])
    clampn.inputs[1].default_value = (3.0, 3.0, 3.0)
    L(clampn.outputs[0], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength

    cs = col
    if sat != 1.0:
        hs = N.new("ShaderNodeHueSaturation")
        hs.inputs["Saturation"].default_value = sat
        L(cs, hs.inputs["Color"])
        cs = hs.outputs["Color"]
    if grad:
        sx = N.new("ShaderNodeSeparateXYZ")
        L(tc.outputs["Generated"], sx.inputs[0])
        cr = N.new("ShaderNodeValToRGB")
        L(sx.outputs["Z"], cr.inputs[0])
        e = cr.color_ramp.elements
        e[0].position = 0.5
        e[0].color = lin(grad[0])
        e[1].position = 0.78
        e[1].color = lin(grad[2])
        ee = e.new(0.56)
        ee.color = lin(grad[1])
        mm = N.new("ShaderNodeMix")
        mm.data_type = "RGBA"
        mm.blend_type = "MULTIPLY"
        mm.inputs["Factor"].default_value = 1.0
        L(cs, mm.inputs["A"])
        L(cr.outputs["Color"], mm.inputs["B"])
        cs = mm.outputs["Result"]
    bg2 = N.new("ShaderNodeBackground")
    L(cs, bg2.inputs["Color"])
    bg2.name = "SkyBackground"
    if sky_only:
        bg.inputs["Strength"].default_value = sky_only[1]
        bg2.inputs["Strength"].default_value = sky_only[0]
    else:
        bg2.inputs["Strength"].default_value = strength
    lp = N.new("ShaderNodeLightPath")
    ms = N.new("ShaderNodeMixShader")
    L(lp.outputs["Is Camera Ray"], ms.inputs[0])
    L(bg.outputs[0], ms.inputs[1])
    L(bg2.outputs[0], ms.inputs[2])
    L(ms.outputs[0], out.inputs["Surface"])
    return w


def sun(az, el, energy, color="#ffffff", angle=KEY_ANGLE, name="sun", shadow=True):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = energy
    ld.color = lin(color)[:3]
    ld.angle = math.radians(angle)
    ld.use_shadow = shadow
    o = link(bpy.data.objects.new(name, ld))
    d = -Vector((math.cos(math.radians(el)) * math.cos(math.radians(az)),
                 math.cos(math.radians(el)) * math.sin(math.radians(az)),
                 math.sin(math.radians(el))))
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("-Z", "Y")
    o["dir_from"] = tuple(-d)
    return o


def bounce_fill(key_s, frac=0.4, color="#ffd8b8", el=22.0):
    az = math.degrees(math.atan2(key_s["dir_from"][1], key_s["dir_from"][0]))
    return sun(az + 180.0, el, key_s.data.energy * frac, color, angle=60.0, name="bounce_fill")


def one_shadow_check():
    suns = [o for o in bpy.data.objects if o.type == "LIGHT" and o.data.type == "SUN" and o.data.use_shadow and o.data.energy > 0]
    hard = [o for o in suns if math.degrees(o.data.angle) < 30.0]
    key_e = max([o.data.energy for o in hard] or [0.0])
    weak_ok = all(o.data.energy <= 0.5 * key_e for o in suns if o not in hard) if key_e else True
    ok = len(hard) <= 1 and weak_ok
    print(("ONE-SHADOW OK " if ok else "!!! LIGHT RULE BROKEN: ") + "hard=%s soft=%s" % ([o.name for o in hard], [o.name for o in suns if o not in hard]), flush=True)
    return ok


def point(loc, energy, color, radius=0.14, name="pt"):
    ld = bpy.data.lights.new(name, "POINT")
    ld.energy = energy
    ld.color = lin(color)[:3]
    ld.shadow_soft_size = radius
    o = link(bpy.data.objects.new(name, ld))
    o.location = loc
    return o


def haze(center, size, density, color="#ffffff", aniso=0.55, name="haze"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    v = nt.nodes.new("ShaderNodeVolumePrincipled")
    v.inputs["Density"].default_value = density
    v.inputs["Color"].default_value = lin(color)
    v.inputs["Anisotropy"].default_value = aniso
    nt.links.new(v.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    o.data.materials.append(m)
    o.visible_shadow = False
    return o


def motes(center, size, n, color="#fff2d8", r=(0.006, 0.015), seed=3, emit=0.55, name="motes"):
    rng = random.Random(seed)
    bm = bmesh.new()
    for _ in range(n):
        c = Vector((center[0] + rng.uniform(-0.5, 0.5) * size[0],
                    center[1] + rng.uniform(-0.5, 0.5) * size[1],
                    center[2] + rng.uniform(-0.5, 0.5) * size[2]))
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rng.uniform(*r), matrix=Matrix.Translation(c))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    m = flat_mat(name + "_mat", color, rough=0.5, emit=emit)
    me.materials.append(m)
    o = link(bpy.data.objects.new(name, me))
    o.visible_shadow = False
    return o


def ink_mat():
    m = bpy.data.materials.get("ink_hull_dup")
    if m:
        return m
    m = bpy.data.materials.new("ink_hull_dup")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    mx = nt.nodes.new("ShaderNodeMixShader")
    g = nt.nodes.new("ShaderNodeNewGeometry")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = lin("#141018")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(g.outputs["Backfacing"], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(e.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], o.inputs[0])
    return m


def add_ink(obj, thick=0.018):
    bpy.context.view_layer.update()
    ws = max(1e-6, sum(abs(v) for v in obj.matrix_world.to_scale()) / 3.0)
    d = obj.copy()
    d.name = obj.name + "_ink"
    for cc in obj.users_collection:
        cc.objects.link(d)
    d.parent = obj
    d.matrix_parent_inverse = Matrix.Identity(4)
    d.location = (0, 0, 0)
    d.rotation_euler = (0, 0, 0)
    d.scale = (1, 1, 1)
    d.hide_render = obj.hide_render
    for sl in d.material_slots:
        sl.link = "OBJECT"
        sl.material = ink_mat()
    md = d.modifiers.new("push", "DISPLACE")
    md.strength = thick / ws
    md.mid_level = 0.0
    md.direction = "NORMAL"
    d.visible_shadow = False
    d.visible_diffuse = False
    d.visible_glossy = False
    d.visible_transmission = False
    return d


def flat_mat(name, col, rough=0.6, emit=0.0, metal=0.0, coat=0.0, alpha=1.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = lin(col)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Alpha"].default_value = alpha
    if emit:
        b.inputs["Emission Color"].default_value = lin(col)
        b.inputs["Emission Strength"].default_value = emit
    return m


def transparent_mat():
    m = bpy.data.materials.get("_wo_transparent")
    if m:
        return m
    m = bpy.data.materials.new("_wo_transparent")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(tr.outputs[0], out.inputs[0])
    return m


def image_mat(name, png, rough=0.58, emit=0.0, alpha=False, bump=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = _img(png)
    t.interpolation = "Cubic"
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    if emit:
        nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = emit
    if alpha:
        nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    if bump:
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(t.outputs["Color"], bw.inputs[0])
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.002
        nt.links.new(bw.outputs[0], bp.inputs["Height"])
        nt.links.new(bp.outputs[0], b.inputs["Normal"])
    return m


def _haze_mix(m, col, d):
    nt = m.node_tree
    N = nt.nodes
    L = nt.links.new
    out = next(n for n in N if n.type == "OUTPUT_MATERIAL")
    src = out.inputs["Surface"].links[0].from_socket
    cd = N.new("ShaderNodeCameraData")
    hf = N.new("ShaderNodeMapRange")
    hf.interpolation_type = "SMOOTHSTEP"
    hf.inputs["From Min"].default_value = d[0]
    hf.inputs["From Max"].default_value = d[1]
    hf.inputs["To Min"].default_value = 0.0
    hf.inputs["To Max"].default_value = d[2] if d[2] else 0.9
    L(cd.outputs["View Distance"], hf.inputs["Value"])
    em = N.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = lin(col)
    em.inputs["Strength"].default_value = 1.0
    mx = N.new("ShaderNodeMixShader")
    L(hf.outputs["Result"], mx.inputs[0])
    L(src, mx.inputs[1])
    L(em.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs["Surface"])


def ground_mat(name, layers, haze_col=None, haze_d=(55, 650, 0.0)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    L = nt.links.new
    b = N["Principled BSDF"]
    b.inputs["Specular IOR Level"].default_value = 0.22
    tc = N.new("ShaderNodeTexCoord")
    xyz = tc.outputs["Object"]
    big = N.new("ShaderNodeTexNoise")
    big.inputs["Scale"].default_value = 0.05
    big.inputs["Detail"].default_value = 2
    L(xyz, big.inputs["Vector"])
    cols, nrms, rghs = [], [], []
    for (tex, tint, tile, con) in layers:
        d = os.path.join(A, tex)
        outs = {}
        for kind, nc in (("Diffuse.jpg", False), ("nor_gl.jpg", True), ("Rough.jpg", True)):
            ss = []
            for k, (sc_, rot) in enumerate(((1.0, 0.0), (0.37, 1.1))):
                mp = N.new("ShaderNodeMapping")
                mp.inputs["Scale"].default_value = (1 / (tile * sc_ if k else tile),) * 3
                mp.inputs["Rotation"].default_value = (0, 0, rot)
                L(xyz, mp.inputs["Vector"])
                t = N.new("ShaderNodeTexImage")
                t.image = _img(os.path.join(d, kind), nc)
                L(mp.outputs[0], t.inputs["Vector"])
                ss.append(t.outputs["Color"])
            mx = N.new("ShaderNodeMix")
            mx.data_type = "RGBA"
            L(big.outputs["Fac"], mx.inputs["Factor"])
            L(ss[0], mx.inputs["A"])
            L(ss[1], mx.inputs["B"])
            outs[kind] = mx.outputs["Result"]
        bw = N.new("ShaderNodeRGBToBW")
        L(outs["Diffuse.jpg"], bw.inputs[0])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 0.5
        mr.inputs["To Min"].default_value = 1 - con
        mr.inputs["To Max"].default_value = 1 + con
        mr.clamp = False
        L(bw.outputs[0], mr.inputs["Value"])
        tm = N.new("ShaderNodeVectorMath")
        tm.operation = "SCALE"
        tm.inputs[0].default_value = lin(tint)[:3]
        L(mr.outputs["Result"], tm.inputs["Scale"])
        hue = N.new("ShaderNodeMix")
        hue.data_type = "RGBA"
        hue.inputs["Factor"].default_value = 0.72
        L(tm.outputs[0], hue.inputs["A"])
        ow = N.new("ShaderNodeVectorMath")
        ow.operation = "MULTIPLY"
        L(outs["Diffuse.jpg"], ow.inputs[0])
        ow.inputs[1].default_value = tuple(min(1.6, c * 2.2) for c in lin(tint)[:3])
        L(ow.outputs[0], hue.inputs["B"])
        cols.append(hue.outputs["Result"])
        nrms.append(outs["nor_gl.jpg"])
        rghs.append(outs["Rough.jpg"])

    def blend(socks):
        cur = socks[0]
        for k in range(1, len(socks)):
            at = N.new("ShaderNodeAttribute")
            at.attribute_name = "g%d" % k
            at.attribute_type = "GEOMETRY"
            nz = N.new("ShaderNodeTexNoise")
            nz.inputs["Scale"].default_value = 1.65
            nz.inputs["Detail"].default_value = 8
            L(xyz, nz.inputs["Vector"])
            ad = N.new("ShaderNodeMath")
            ad.operation = "MULTIPLY_ADD"
            ad.inputs[1].default_value = 0.55
            ad.inputs[2].default_value = -0.275
            L(nz.outputs["Fac"], ad.inputs[0])
            su = N.new("ShaderNodeMath")
            su.operation = "ADD"
            L(at.outputs["Fac"], su.inputs[0])
            L(ad.outputs[0], su.inputs[1])
            sm = N.new("ShaderNodeMapRange")
            sm.interpolation_type = "SMOOTHSTEP"
            sm.inputs["From Min"].default_value = 0.36
            sm.inputs["From Max"].default_value = 0.64
            L(su.outputs[0], sm.inputs["Value"])
            mx = N.new("ShaderNodeMix")
            mx.data_type = "RGBA"
            L(sm.outputs["Result"], mx.inputs["Factor"])
            L(cur, mx.inputs["A"])
            L(socks[k], mx.inputs["B"])
            cur = mx.outputs["Result"]
        return cur

    L(blend(cols), b.inputs["Base Color"])
    nm = N.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.65
    L(blend(nrms), nm.inputs["Color"])
    L(nm.outputs[0], b.inputs["Normal"])
    rr = N.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.68
    rr.inputs["To Max"].default_value = 0.96
    bw2 = N.new("ShaderNodeRGBToBW")
    L(blend(rghs), bw2.inputs[0])
    L(bw2.outputs[0], rr.inputs["Value"])
    L(rr.outputs[0], b.inputs["Roughness"])
    if haze_col:
        _haze_mix(m, haze_col, haze_d)
    return m


def fbm(x, y, s=0.05, oct=4, seed=0.0):
    v = 0.0
    a = 0.5
    f = 1.0
    for _ in range(oct):
        v += a * noise.noise(Vector((x * s * f + seed, y * s * f + seed, 0.0)))
        a *= 0.5
        f *= 2.0
    return v


def ground(name, size, res, hf, mat, attrs=None, center=(0, 0)):
    sx, sy = size
    nx, ny = res
    me = bpy.data.meshes.new(name)
    vs = [(-sx / 2 + sx * i / nx + center[0], -sy / 2 + sy * j / ny + center[1],
           hf(-sx / 2 + sx * i / nx + center[0], -sy / 2 + sy * j / ny + center[1]))
          for j in range(ny + 1) for i in range(nx + 1)]
    fs = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i)
          for j in range(ny) for i in range(nx)]
    me.from_pydata(vs, [], fs)
    for p in me.polygons:
        p.use_smooth = True
    if attrs:
        for nm, fn in attrs.items():
            at = me.attributes.new(nm, "FLOAT", "POINT")
            at.data.foreach_set("value", [fn(v[0], v[1]) for v in vs])
    me.materials.append(mat)
    o = link(bpy.data.objects.new(name, me))
    o.visible_shadow = False
    return o


def hill_ring(name, cx, cy, r0, r1, hmax, mat, seed=1.0, seg=(160, 24), base=-0.5):
    na, nr = seg
    me = bpy.data.meshes.new(name)
    vs = []
    for j in range(nr + 1):
        v = j / nr
        r = r0 + (r1 - r0) * v
        env = math.sin(math.pi * v) ** 1.3
        for i in range(na):
            th = 2 * math.pi * i / na
            x = cx + r * math.cos(th)
            y = cy + r * math.sin(th)
            n = fbm(x, y, 0.015, 4, seed) + 0.35 * fbm(x, y, 0.06, 2, seed + 9)
            z = base + hmax * env * max(0.05, 0.55 + n)
            vs.append((x, y, z))
    fs = [(j * na + i, j * na + (i + 1) % na, (j + 1) * na + (i + 1) % na, (j + 1) * na + i)
          for j in range(nr) for i in range(na)]
    me.from_pydata(vs, [], fs)
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat)
    o = link(bpy.data.objects.new(name, me))
    o.visible_shadow = False
    return o


_KITS = {}


def kit(aid):
    if aid in _KITS:
        return _KITS[aid]
    paths = glob.glob(os.path.join(A, aid, "*.gltf")) + glob.glob(os.path.join(A, aid, "*.glb"))
    if not paths:
        return []
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=paths[0])
    new = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()
    meshes = []
    for o in new:
        if o.type != "MESH" or len(o.data.vertices) < 12:
            continue
        me = o.data
        me.name = f"kit_{aid}_{o.name}"
        me.transform(o.matrix_world)
        meshes.append(me)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    _KITS[aid] = meshes
    return meshes


def kit_norm(meshes, height=None, each=True, max_r=None):
    groups = [[m] for m in meshes] if each else [meshes]
    for g in groups:
        vs = [v.co for m in g for v in m.vertices]
        if not vs:
            continue
        z0 = min(v.z for v in vs)
        z1 = max(v.z for v in vs)
        cx = sum(v.x for v in vs) / len(vs)
        cy = sum(v.y for v in vs) / len(vs)
        kz = height / max(1e-4, z1 - z0) if height else 1.0
        kxy = kz
        if max_r is not None:
            rmax = max(math.hypot(v.x - cx, v.y - cy) for v in vs) * kz
            if rmax > max_r:
                kxy = kz * (max_r / rmax)
        for m in g:
            for v in m.vertices:
                v.co = Vector(((v.co.x - cx) * kxy, (v.co.y - cy) * kxy, (v.co.z - z0) * kz))
            m.update()
    return meshes


def put(me, loc, rot_z=0.0, s=1.0, name=None, shadow=True):
    o = link(bpy.data.objects.new(name or me.name, me))
    o.location = loc
    o.rotation_euler = (0, 0, rot_z)
    o.scale = (s, s, s) if isinstance(s, (int, float)) else s
    o.visible_shadow = shadow
    return o


def asset(aid, loc, rot_z=0.0, height=None, scale=None, parent=None):
    paths = glob.glob(os.path.join(A, aid, "*.gltf")) + glob.glob(os.path.join(A, aid, "*.glb"))
    if not paths:
        return empty(aid.split("/")[-1], loc, parent=parent)
    root = P._root(aid.split("/")[-1], loc, rot_z, parent=parent)
    mn, mx = P._asset_bounds(aid)
    s = scale or (height / max(1e-4, mx.z - mn.z) if height else 1.0)
    cx, cy = (mn.x + mx.x) / 2, (mn.y + mx.y) / 2
    P.place_asset(aid, root, (-cx * s, -cy * s, -mn.z * s), (0, 0, 0), s)
    return root


def _is_leaf_mat(mt):
    if mt is None:
        return False
    nm = mt.name.lower()
    if any(k in nm for k in ("lea", "foliage", "twig", "alpha")):
        return True
    if mt.node_tree:
        for n in mt.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and any(k in n.image.name.lower() for k in ("lea", "foliage")):
                return True
    return False


def _find_diff_tex(nt):
    bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
    if bs and bs.inputs["Base Color"].is_linked:
        src = bs.inputs["Base Color"].links[0].from_node
        if src.type == "TEX_IMAGE" and src.image:
            return bs, src
    tex = next((x for x in nt.nodes if x.type == "TEX_IMAGE" and x.image and "diff" in x.image.name.lower()), None)
    return bs, tex


def _ensure_leaf_alpha(nt, bs, tex):
    if bs and tex and not bs.inputs["Alpha"].is_linked:
        bw = nt.nodes.new("ShaderNodeRGBToBW")
        nt.links.new(tex.outputs["Color"], bw.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.025
        mr.inputs["From Max"].default_value = 0.07
        nt.links.new(bw.outputs[0], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], bs.inputs["Alpha"])


def _make_clay_leaf_mat_from(orig_mt, name, green_tint="#98d85a", clay_col="#f0f4f8", clay_init=0.0, glossy=False):
    """Clone real Poly Haven leaf material so alpha cutouts, veins & normals remain sharp even when chalk-white."""
    c = orig_mt.copy()
    c.name = name
    nt = c.node_tree
    Nn = nt.nodes
    Lk = nt.links.new
    bs, tex = _find_diff_tex(nt)
    if not bs or not tex:
        return c
    _ensure_leaf_alpha(nt, bs, tex)

    # Rich summer green-tinted leaf color
    g_mul = Nn.new("ShaderNodeMix")
    g_mul.data_type = "RGBA"
    g_mul.blend_type = "MULTIPLY"
    g_mul.inputs["Factor"].default_value = 1.0
    Lk(tex.outputs["Color"], g_mul.inputs["A"])
    g_mul.inputs["B"].default_value = lin(green_tint)

    # Luminance-preserving chalk white so veins & leaf depth survive full kaolin coating!
    bw = Nn.new("ShaderNodeRGBToBW")
    Lk(tex.outputs["Color"], bw.inputs[0])
    mr = Nn.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 0.55
    mr.inputs["To Min"].default_value = 0.44
    mr.inputs["To Max"].default_value = 1.08
    Lk(bw.outputs[0], mr.inputs["Value"])
    w_mul = Nn.new("ShaderNodeVectorMath")
    w_mul.operation = "SCALE"
    w_mul.inputs[0].default_value = lin(clay_col)[:3]
    Lk(mr.outputs["Result"], w_mul.inputs["Scale"])

    clay_mix = Nn.new("ShaderNodeMix")
    clay_mix.name = "clay_mix"
    clay_mix.data_type = "RGBA"
    clay_mix.inputs[0].default_value = max(0.0, min(1.0, float(clay_init)))
    Lk(g_mul.outputs["Result"], clay_mix.inputs[6])
    Lk(w_mul.outputs[0], clay_mix.inputs[7])
    Lk(clay_mix.outputs[2], bs.inputs["Base Color"])

    if glossy:
        bs.inputs["Roughness"].default_value = 0.36
        bs.inputs["Coat Weight"].default_value = 0.38
        bs.inputs["Coat Roughness"].default_value = 0.16
    else:
        bs.inputs["Roughness"].default_value = 0.68
        bs.inputs["Coat Weight"].default_value = 0.08
    return c


def _make_bark_mat_from(orig_mt, name):
    c = orig_mt.copy()
    c.name = name
    nt = c.node_tree
    bs, tex = _find_diff_tex(nt)
    if bs and tex:
        dim = nt.nodes.new("ShaderNodeMix")
        dim.data_type = "RGBA"
        dim.blend_type = "MULTIPLY"
        dim.inputs["Factor"].default_value = 1.0
        nt.links.new(tex.outputs["Color"], dim.inputs["A"])
        dim.inputs["B"].default_value = (0.78, 0.70, 0.62, 1.0)
        nt.links.new(dim.outputs["Result"], bs.inputs["Base Color"])
    return c


_TREE_CACHE = {}


def load_shared_tree(aid="tree_small_02", target_h=4.05, max_r=1.82):
    """Load and normalize Poly Haven branching tree ONCE into shared mesh datablocks (zero duplicate RAM)."""
    key = (aid, target_h, max_r)
    if key in _TREE_CACHE:
        return _TREE_CACHE[key]
    raw = kit(aid)
    if not raw and aid != "island_tree_02":
        print(f"WARN: {aid} missing, falling back to island_tree_02", flush=True)
        return load_shared_tree("island_tree_02", target_h=target_h, max_r=max_r)
    if not raw:
        return None
    kit_norm(raw, height=target_h, each=False, max_r=max_r)

    leaf_pts = []
    info = []
    for me in raw:
        slots = [(_is_leaf_mat(mt), mt) for mt in me.materials]
        has_leaf = any(flag for flag, _ in slots)
        has_wood = any(not flag for flag, _ in slots)
        info.append((me, slots, has_leaf, has_wood))
        if has_leaf:
            step = max(1, len(me.vertices) // 2500)
            for vi in range(0, len(me.vertices), step):
                v = me.vertices[vi].co
                r = math.hypot(v.x, v.y)
                if 1.45 <= v.z <= target_h * 0.88 and 0.45 <= r <= max_r * 0.96:
                    leaf_pts.append(v.copy())

    # Subsample 14 well-spaced outer canopy apple anchor points favoring camera-facing front (-Y)
    rng = random.Random(101)
    rng.shuffle(leaf_pts)
    leaf_pts.sort(key=lambda p: p.y)
    anchors = []
    for p in leaf_pts:
        if len(anchors) >= 14:
            break
        if all((p - q).length >= 0.48 for q in anchors):
            # Pull slightly outward along XY so red apples peek clearly out of leaf clusters
            out_dir = Vector((p.x, p.y, 0.0))
            if out_dir.length > 0.05:
                out_dir.normalize()
            anchors.append(p + out_dir * 0.05)

    res = dict(aid=aid, parts=info, anchors=anchors, height=target_h, max_r=max_r)
    xs = [v.co.x for me in raw for v in me.vertices]
    ys = [v.co.y for me in raw for v in me.vertices]
    zs = [v.co.z for me in raw for v in me.vertices]
    print(f"TREE LOADED {aid}: parts={len(raw)} verts={sum(len(m.vertices) for m in raw)} "
          f"X=[{min(xs):.2f},{max(xs):.2f}] Y=[{min(ys):.2f},{max(ys):.2f}] Z=[{min(zs):.2f},{max(zs):.2f}] "
          f"anchors={len(anchors)}", flush=True)
    _TREE_CACHE[key] = res
    return res


_APPLE_CACHE = {}


def load_shared_apple(diameter=0.145):
    if diameter in _APPLE_CACHE:
        return _APPLE_CACHE[diameter]
    raw = kit("food_apple_01")
    if raw:
        kit_norm(raw, height=diameter, each=False)
        me = raw[0]
        # Shift pivot to center of apple
        zs = [v.co.z for v in me.vertices]
        cz = (min(zs) + max(zs)) / 2.0
        for v in me.vertices:
            v.co.z -= cz
        me.update()
        _APPLE_CACHE[diameter] = me
        return me
    # Fallback: dimpled lathe apple (never a smooth sphere!)
    bm = bmesh.new()
    seg, rings = 20, 14
    verts = []
    for j in range(rings + 1):
        t = j / rings
        th = t * math.pi
        rad = diameter * 0.52 * (math.sin(th) ** 0.78) * (1.0 + 0.14 * math.sin(th * 2.0 - 0.5))
        zz = -diameter * 0.44 * math.cos(th)
        if j <= 2:
            zz += diameter * 0.08 * (1.0 - j / 2.0)
        if j >= rings - 2:
            zz -= diameter * 0.11 * (1.0 - (rings - j) / 2.0)
        row = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            row.append(bm.verts.new((rad * math.cos(a), rad * math.sin(a), zz)))
        verts.append(row)
    for j in range(rings):
        for i in range(seg):
            ni = (i + 1) % seg
            bm.faces.new((verts[j][i], verts[j][ni], verts[j + 1][ni], verts[j + 1][i]))
    me = bpy.data.meshes.new(f"apple_lathe_{diameter:.3f}")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    _APPLE_CACHE[diameter] = me
    return me


def make_apple_coat_mat(name, orig_mt=None, red_col="#c9241e", green_col="#76a638", clay_col="#f2f5f8",
                        clay_init=0.0, blistered=False, gloss=0.45):
    if orig_mt and not blistered:
        m = orig_mt.copy()
        m.name = name
        nt = m.node_tree
        Nn = nt.nodes
        Lk = nt.links.new
        bs, tex = _find_diff_tex(nt)
        if bs and tex:
            bs.inputs["Roughness"].default_value = 0.24 if gloss > 0.4 else 0.34
            bs.inputs["Coat Weight"].default_value = gloss
            bs.inputs["Coat Roughness"].default_value = 0.12
            # Subtle rich crimson boost
            hs = Nn.new("ShaderNodeHueSaturation")
            hs.inputs["Saturation"].default_value = 1.24
            hs.inputs["Value"].default_value = 1.06
            Lk(tex.outputs["Color"], hs.inputs["Color"])
            clay_mix = Nn.new("ShaderNodeMix")
            clay_mix.name = "clay_mix"
            clay_mix.data_type = "RGBA"
            clay_mix.inputs[0].default_value = max(0.0, min(1.0, float(clay_init)))
            Lk(hs.outputs["Color"], clay_mix.inputs[6])
            clay_mix.inputs[7].default_value = lin(clay_col)
            Lk(clay_mix.outputs[2], bs.inputs["Base Color"])
            return m

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    L = nt.links.new
    bs = N["Principled BSDF"]
    bs.inputs["Roughness"].default_value = 0.42 if blistered else 0.26
    bs.inputs["Coat Weight"].default_value = 0.14 if blistered else gloss
    bs.inputs["Coat Roughness"].default_value = 0.18 if blistered else 0.12

    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 12.0 if blistered else 3.8
    nz.inputs["Detail"].default_value = 6.0 if blistered else 3.0
    L(tc.outputs["Object"], nz.inputs["Vector"])

    cr = N.new("ShaderNodeValToRGB")
    if blistered:
        cr.color_ramp.elements[0].position = 0.30
        cr.color_ramp.elements[0].color = lin("#4a2d18")
        cr.color_ramp.elements[1].position = 0.68
        cr.color_ramp.elements[1].color = lin("#c46224")
        L(nz.outputs["Fac"], cr.inputs[0])
        bp = N.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.38
        bp.inputs["Distance"].default_value = 0.008
        L(nz.outputs["Fac"], bp.inputs["Height"])
        L(bp.outputs[0], bs.inputs["Normal"])
    else:
        cr.color_ramp.elements[0].position = 0.25
        cr.color_ramp.elements[0].color = lin(green_col)
        cr.color_ramp.elements[1].position = 0.65
        cr.color_ramp.elements[1].color = lin(red_col)
        sx = N.new("ShaderNodeSeparateXYZ")
        L(tc.outputs["Generated"], sx.inputs[0])
        L(sx.outputs["Z"], cr.inputs[0])

    clay_mix = N.new("ShaderNodeMix")
    clay_mix.name = "clay_mix"
    clay_mix.data_type = "RGBA"
    clay_mix.inputs[0].default_value = max(0.0, min(1.0, float(clay_init)))
    L(cr.outputs["Color"], clay_mix.inputs[6])
    clay_mix.inputs[7].default_value = lin(clay_col)
    L(clay_mix.outputs[2], bs.inputs["Base Color"])
    return m


def trees_bg(n, region, gz, aid="island_tree_02", h=(6.5, 9.5), seed=2, leaf="#4f7c34"):
    """Shared-mesh instanced Poly Haven background woodland border."""
    ms = kit(aid)
    if not ms:
        return []
    # Normalize a copy-free height scale factor from cached vertices
    zs = [v.co.z for m in ms for v in m.vertices]
    z0 = min(zs)
    ht = max(1e-4, max(zs) - z0)
    rng = random.Random(seed)
    out = []
    # Prepare one shared material override per material slot
    slot_mats = {}
    for mm in ms:
        mats = []
        for mt in mm.materials:
            if mt is None:
                mats.append(None)
                continue
            if mt.name not in slot_mats:
                if _is_leaf_mat(mt):
                    slot_mats[mt.name] = _make_clay_leaf_mat_from(mt, f"bg_{aid}_{mt.name}", green_tint=leaf, clay_init=0.0)
                else:
                    slot_mats[mt.name] = _make_bark_mat_from(mt, f"bg_{aid}_{mt.name}")
            mats.append(slot_mats[mt.name])
        mm_id = mm.name
        slot_mats[mm_id] = mats

    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        p = region(rng)
        if p is None:
            continue
        s = rng.uniform(*h) / ht
        par = empty("bg_tree", (p[0], p[1], gz(p[0], p[1]) - 0.1 - z0 * s))
        par.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        par.scale = (s, s, s)
        for mm in ms:
            o = put(mm, (0, 0, 0), 0, 1.0, "bg_tree_m")
            o.parent = par
            for idx, mt in enumerate(slot_mats[mm.name]):
                if mt is not None:
                    o.material_slots[idx].link = "OBJECT"
                    o.material_slots[idx].material = mt
        out.append(par)
    return out


def grass_scatter(n, region, gz, aid="grass_medium_01", tint=("#345a1e", "#5b8e30", "#9bc448"), h=(0.24, 0.48), seed=5):
    gd = os.path.join(A, aid)
    if not os.path.exists(gd):
        return []
    m = bpy.data.materials.get(f"grass_wo_{aid}")
    if not m:
        m = bpy.data.materials.new(f"grass_wo_{aid}")
        m.use_nodes = True
        nt = m.node_tree
        N = nt.nodes
        Lk = nt.links.new
        bs = N["Principled BSDF"]
        bs.inputs["Roughness"].default_value = 0.74
        tc = N.new("ShaderNodeTexCoord")
        sx = N.new("ShaderNodeSeparateXYZ")
        Lk(tc.outputs["Generated"], sx.inputs[0])
        ramp = N.new("ShaderNodeValToRGB")
        ce = ramp.color_ramp.elements
        ce[0].position = 0.0
        ce[0].color = lin(tint[0])
        ce[1].position = 1.0
        ce[1].color = lin(tint[2])
        e = ce.new(0.45)
        e.color = lin(tint[1])
        Lk(sx.outputs["Z"], ramp.inputs[0])
        Lk(ramp.outputs["Color"], bs.inputs["Base Color"])
    ms = kit(aid)
    if not ms:
        return []
    zs = [v.co.z for mm in ms for v in mm.vertices]
    z0 = min(zs)
    ht = max(1e-4, max(zs) - z0)
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = region(rng)
        if p is None:
            continue
        me = rng.choice(ms)
        s = rng.uniform(*h) / ht
        o = put(me, (p[0], p[1], gz(p[0], p[1]) - 0.02 - z0 * s), rng.uniform(0, 6.28), s, f"gr_{aid}", shadow=False)
        for idx in range(len(o.material_slots)):
            o.material_slots[idx].link = "OBJECT"
            o.material_slots[idx].material = m
        out.append(o)
    return out


def prop_scatter(n, region, gz, aid, h=(0.08, 0.22), rot_tilt=0.15, seed=41, shadow=True):
    """Scatter real Poly Haven stones, pebbles, boulders & dry twigs (shared-mesh instanced, zero ink!)."""
    ms = kit(aid)
    if not ms:
        return []
    z0 = min(v.co.z for mm in ms for v in mm.vertices)
    ht = max(1e-4, max(v.co.z for mm in ms for v in mm.vertices) - z0)
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = region(rng)
        if p is None:
            continue
        s = rng.uniform(*h) / ht
        par = empty(f"sc_{aid}", (p[0], p[1], gz(p[0], p[1]) - 0.015 - z0 * s))
        par.rotation_euler = (rng.uniform(-rot_tilt, rot_tilt), rng.uniform(-rot_tilt, rot_tilt), rng.uniform(0, 6.28))
        par.scale = (s, s, s)
        for mm in ms:
            o = put(mm, (0, 0, 0), 0, 1.0, f"sc_{aid}_m", shadow=shadow)
            o.parent = par
        out.append(par)
    return out


def scatter_fallen_apples(gz, west_blistered=False, east_blistered=True, seed=77):
    """Scatter realistic fallen red (or blistered) food_apple_01 fruit around orchard tree mulch wells."""
    rng = random.Random(seed)
    ap_me = load_shared_apple(0.11)
    orig_ap_mt = ap_me.materials[0] if len(ap_me.materials) else None
    m_red = make_apple_coat_mat("fall_ap_red", orig_mt=orig_ap_mt, clay_init=0.0, gloss=0.45)
    m_bad = make_apple_coat_mat("fall_ap_bad", orig_mt=None, blistered=True, clay_init=0.0)
    out = []
    for side_x, is_bad in ((-3.8, west_blistered), (3.8, east_blistered)):
        for ty in (5.8, 10.6, 15.4):
            cnt = 4 if is_bad else 2
            for k in range(cnt):
                ang = rng.uniform(0, 6.28)
                rad = rng.uniform(0.55, 1.38)
                ax, ay = side_x + rad * math.cos(ang), ty + rad * math.sin(ang)
                ao = link(bpy.data.objects.new(f"fap_{side_x:.0f}_{ty:.0f}_{k}", ap_me))
                ao.location = (ax, ay, gz(ax, ay) + 0.04)
                ao.rotation_euler = (rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2), rng.uniform(0, 6.28))
                sc_ = rng.uniform(0.85, 1.15)
                ao.scale = (sc_, sc_, sc_)
                mat = m_bad if is_bad else m_red
                for idx in range(len(ao.material_slots)):
                    ao.material_slots[idx].link = "OBJECT"
                    ao.material_slots[idx].material = mat
                out.append(ao)
    return out


def shrub_scatter(n, region, gz, aid="shrub_04", h=(0.28, 0.50), seed=31):
    ms = kit(aid)
    if not ms:
        return []
    z0 = min(v.co.z for mm in ms for v in mm.vertices)
    ht = max(1e-4, max(v.co.z for mm in ms for v in mm.vertices) - z0)
    slot_mats = {}
    for mm in ms:
        for mt in mm.materials:
            if mt and mt.name not in slot_mats:
                slot_mats[mt.name] = _make_clay_leaf_mat_from(mt, f"sh_{mt.name}", green_tint="#7ebc48", clay_init=0.0) if _is_leaf_mat(mt) else mt
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = region(rng)
        if p is None:
            continue
        s = rng.uniform(*h) / ht
        par = empty("shrub_clump", (p[0], p[1], gz(p[0], p[1]) - 0.02 - z0 * s))
        par.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        par.scale = (s, s, s)
        for mm in ms:
            o = put(mm, (0, 0, 0), 0, 1.0, "shrub_m", shadow=True)
            o.parent = par
            for idx, mt in enumerate(mm.materials):
                if mt and mt.name in slot_mats:
                    o.material_slots[idx].link = "OBJECT"
                    o.material_slots[idx].material = slot_mats[mt.name]
        out.append(par)
    return out


# ==============================================================================
# REAL POLY HAVEN ORCHARD APPLE TREE, CLAY MIX, SPRITES & HERO PROPS
# ==============================================================================
def build_apple_tree(name, loc, state="green", clay_init=0.0, scale=1.0, seed=1, aid="tree_small_02"):
    """Real Poly Haven CC0 branching tree (shared-mesh instanced, ZERO ink hull!) with textured
    clay_mix leaves + hung food_apple_01 orchard apples.
    state: 'green' | 'white' | 'blistered' | 'rinsed' | 'bare'
    """
    rng = random.Random(seed)
    root = empty(name, loc)
    root.rotation_euler = (0, 0, rng.uniform(-0.35, 0.35))
    root.scale = (scale, scale, scale)

    tdata = load_shared_tree(aid=aid, target_h=4.05, max_r=1.82)
    if tdata is None:
        return dict(root=root, leaf_mat=None, apple_mat=None, apples=[])

    leaf_mat = None
    bark_mats = {}
    tr_mat = transparent_mat()
    glossy = (state == "rinsed")

    for me, slots, has_leaf, has_wood in tdata["parts"]:
        # Pure leaf mesh completely hidden for bare chewed trees!
        if state == "bare" and has_leaf and not has_wood:
            continue
        o = link(bpy.data.objects.new(f"{name}_{me.name}", me))
        o.parent = root
        o.visible_shadow = True
        for idx, (is_leaf, orig_mt) in enumerate(slots):
            if orig_mt is None:
                continue
            o.material_slots[idx].link = "OBJECT"
            if is_leaf:
                if state == "bare":
                    o.material_slots[idx].material = tr_mat
                else:
                    if leaf_mat is None:
                        leaf_mat = _make_clay_leaf_mat_from(
                            orig_mt, f"{name}_leaf_m",
                            green_tint="#98d85a", clay_col="#f0f4f8",
                            clay_init=clay_init, glossy=glossy,
                        )
                    o.material_slots[idx].material = leaf_mat
            else:
                if orig_mt.name not in bark_mats:
                    bark_mats[orig_mt.name] = _make_bark_mat_from(orig_mt, f"{name}_bk_{orig_mt.name}")
                o.material_slots[idx].material = bark_mats[orig_mt.name]

    apple_mat = None
    apples = []
    if state in ("green", "white", "blistered", "rinsed"):
        ap_me = load_shared_apple(0.145)
        orig_ap_mt = ap_me.materials[0] if len(ap_me.materials) else None
        apple_mat = make_apple_coat_mat(
            f"{name}_ap_m", orig_mt=orig_ap_mt,
            clay_init=clay_init * 0.94,
            blistered=(state == "blistered"),
            gloss=0.58 if state == "rinsed" else 0.40,
        )
        for k, sp in enumerate(tdata["anchors"]):
            ao = link(bpy.data.objects.new(f"{name}_ap_{k}", ap_me))
            ao.parent = root
            ao.location = sp + Vector((rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(-0.05, 0.05)))
            ao.rotation_euler = (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(0, 6.28))
            sc_ = rng.uniform(0.88, 1.18)
            ao.scale = (sc_, sc_, sc_)
            for idx in range(len(ao.material_slots)):
                ao.material_slots[idx].link = "OBJECT"
                ao.material_slots[idx].material = apple_mat
            apples.append(ao)

    return dict(root=root, leaf_mat=leaf_mat, apple_mat=apple_mat, apples=apples)


def set_tree_clay(tree, amt):
    val = max(0.0, min(1.0, float(amt)))
    if tree.get("leaf_mat") and tree["leaf_mat"].node_tree.nodes.get("clay_mix"):
        tree["leaf_mat"].node_tree.nodes["clay_mix"].inputs[0].default_value = val
    if tree.get("apple_mat") and tree["apple_mat"].node_tree.nodes.get("clay_mix"):
        tree["apple_mat"].node_tree.nodes["clay_mix"].inputs[0].default_value = val * 0.94


def key_tree_clay(tree, frame_vals):
    """Keyframe chalk clay mix directly onto material node trees so shot.blend replays cleanly per frame."""
    for mat_key in ("leaf_mat", "apple_mat"):
        mat = tree.get(mat_key)
        if not mat or not mat.node_tree:
            continue
        nd = mat.node_tree.nodes.get("clay_mix")
        if nd is None:
            continue
        sock = nd.inputs[0]
        mul = 1.0 if mat_key == "leaf_mat" else 0.94
        for f, val in frame_vals:
            sock.default_value = max(0.0, min(1.0, float(val) * mul))
            sock.keyframe_insert("default_value", frame=int(f))


def fill_apple_basket(loc, basket_h=0.46, n=11, seed=7):
    """Pile realistic Poly Haven red apples cleanly inside wicker_basket_01."""
    rng = random.Random(seed)
    root = empty("basket_apples", loc)
    ap_me = load_shared_apple(0.115)
    orig_ap_mt = ap_me.materials[0] if len(ap_me.materials) else None
    ap_mat = make_apple_coat_mat("basket_ap_m", orig_mt=orig_ap_mt, clay_init=0.0, gloss=0.62)
    # Basket opens around z = basket_h * 0.45 .. basket_h * 1.15
    spots = [
        (0.0, 0.0, basket_h * 0.92),
        (0.11, 0.04, basket_h * 0.78), (-0.11, 0.03, basket_h * 0.79),
        (0.04, -0.09, basket_h * 0.80), (-0.05, 0.09, basket_h * 0.78),
        (0.14, -0.05, basket_h * 0.68), (-0.14, -0.06, basket_h * 0.69),
        (0.09, 0.09, basket_h * 0.67), (-0.08, -0.08, basket_h * 0.70),
        (0.02, 0.02, basket_h * 1.04), (-0.04, -0.02, basket_h * 0.98),
    ]
    for k, sp in enumerate(spots[:n]):
        ao = link(bpy.data.objects.new(f"b_ap_{k}", ap_me))
        ao.parent = root
        ao.location = sp
        ao.rotation_euler = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0, 6.28))
        sc_ = rng.uniform(0.92, 1.14)
        ao.scale = (sc_, sc_, sc_)
        for idx in range(len(ao.material_slots)):
            ao.material_slots[idx].link = "OBJECT"
            ao.material_slots[idx].material = ap_mat
    return root


def build_fence(name, p0, p1, posts=12, z0=0.0):
    """Natural weathered split-rail fence (NO ink hull per SKILL.md!)."""
    root = empty(name, (0, 0, z0))
    wood_mat = P.tex_mat(f"{name}_wood", "rough_wood", "#cfc4b2", contrast=0.72, size=0.8, rough=0.86, bump=0.40)
    a, b = Vector(p0), Vector(p1)
    d = b - a
    L = d.length
    ang = math.atan2(d.y, d.x)

    bm = bmesh.new()
    for i in range(posts + 1):
        u = i / posts
        px, py = a.x + d.x * u, a.y + d.y * u
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((px, py, 0.54)) @ Matrix.Diagonal((0.10, 0.10, 1.38, 1.0)))
    for rz in (0.44, 0.94):
        cx, cy = (a.x + b.x) / 2, (a.y + b.y) / 2
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((cx, cy, rz)) @ Matrix.Rotation(ang, 4, "Z") @ Matrix.Diagonal((L, 0.052, 0.10, 1.0))
        )
    me = bpy.data.meshes.new(name + "_mesh")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(wood_mat)
    fo = link(bpy.data.objects.new(name + "_rails", me))
    fo.parent = root
    return root


def _make_soft_mist_mat(name):
    """Feathered translucent pressurized clay aerosol mist — edges vanish smoothly with zero hard ball silhouettes!"""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    L = nt.links.new
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    tr = N.new("ShaderNodeBsdfTransparent")
    bs = N.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Base Color"].default_value = lin("#f6f8fb")
    bs.inputs["Roughness"].default_value = 0.92
    bs.inputs["Emission Color"].default_value = lin("#eef3f9")
    bs.inputs["Emission Strength"].default_value = 0.25

    lw = N.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.45
    inv = N.new("ShaderNodeValToRGB")
    inv.color_ramp.elements[0].position = 0.0
    inv.color_ramp.elements[0].color = (0.46, 0.46, 0.46, 1.0)
    inv.color_ramp.elements[1].position = 0.68
    inv.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    L(lw.outputs["Facing"], inv.inputs[0])

    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.8
    nz.inputs["Detail"].default_value = 4.0
    L(tc.outputs["Object"], nz.inputs["Vector"])
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    L(inv.outputs["Color"], mul.inputs[0])
    L(nz.outputs["Fac"], mul.inputs[1])

    mx = N.new("ShaderNodeMixShader")
    L(mul.outputs["Value"], mx.inputs[0])
    L(tr.outputs[0], mx.inputs[1])
    L(bs.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs[0])
    return m


def build_sprayer_rig(name, loc=(-2.75, 5.55, 0.0)):
    """Wheeled barrel tank + iron hoops + brass spray wand + soft feathered aerosol mist plumes."""
    root = empty(name, loc)
    wood_mat = P.tex_mat(f"{name}_tank_w", "weathered_planks", "#8c5c34", contrast=0.75, size=0.6, rough=0.82, bump=0.35)
    brass_mat = flat_mat(f"{name}_brass", "#d4a438", rough=0.28, metal=0.85)
    iron_mat = flat_mat(f"{name}_iron", "#26282e", rough=0.45, metal=0.78)
    clay_mat = flat_mat(f"{name}_clay_liq", "#f4f6f8", rough=0.65, emit=0.06)

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.38, depth=0.86, location=(0, 0, 0.62))
    tank = bpy.context.active_object
    tank.name = f"{name}_tank"
    tank.data.materials.append(wood_mat)
    tank.parent = root
    add_ink(tank, 0.012)

    for hz in (0.32, 0.90):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.39, minor_radius=0.018, location=(0, 0, hz))
        hoop = bpy.context.active_object
        hoop.data.materials.append(iron_mat)
        hoop.parent = root

    for wx in (-0.44, 0.44):
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.26, depth=0.07, location=(wx, 0, 0.26))
        wh = bpy.context.active_object
        wh.rotation_euler = (0, math.pi / 2, 0)
        wh.data.materials.append(wood_mat)
        wh.parent = root
        add_ink(wh, 0.010)

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.32, depth=0.04, location=(0, 0, 1.05))
    liq = bpy.context.active_object
    liq.data.materials.append(clay_mat)
    liq.parent = root

    # Brass wand pivot aimed from farmer toward West orchard trees
    wand = empty(f"{name}_wand", (0.45, -0.15, 1.15), parent=root)
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.022, depth=1.08, location=(0, 0.54, 0))
    barrel = bpy.context.active_object
    barrel.rotation_euler = (math.pi / 2, 0, 0)
    barrel.data.materials.append(brass_mat)
    barrel.parent = wand
    add_ink(barrel, 0.007)

    mist_m = _make_soft_mist_mat(f"{name}_mist_soft")
    puffs = []
    for k in range(18):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.20, location=(0, 1.05 + k * 0.14, 0))
        pf = bpy.context.active_object
        pf.name = f"{name}_puff_{k}"
        pf.data.materials.append(mist_m)
        pf.visible_shadow = False
        pf.parent = wand
        puffs.append(pf)

    return dict(root=root, wand=wand, puffs=puffs)


def build_sign_board(name, png_name, loc, rot_z=0.0, size=(1.55, 0.62)):
    root = empty(name, loc)
    root.rotation_euler = (0, 0, rot_z)
    wood_mat = P.tex_mat(f"{name}_post", "rough_wood", "#6a482c", contrast=0.7, size=0.6, rough=0.86)
    bm = bmesh.new()
    for px in (-size[0] * 0.36, size[0] * 0.36):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((px, 0.04, 0.85)) @ Matrix.Diagonal((0.08, 0.08, 1.72, 1.0)))
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0.02, 1.48)) @ Matrix.Diagonal((size[0] + 0.08, 0.06, size[1] + 0.08, 1.0)))
    me_f = bpy.data.meshes.new(name + "_frame")
    bm.to_mesh(me_f)
    bm.free()
    me_f.materials.append(wood_mat)
    fo = link(bpy.data.objects.new(name + "_frame", me_f))
    fo.parent = root
    add_ink(fo, 0.011)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, -0.015, 1.48))
    pl = bpy.context.active_object
    pl.name = f"{name}_face"
    pl.rotation_euler = (math.pi / 2, 0, 0)
    pl.scale = (size[0], size[1], 1.0)
    pl.data.materials.append(image_mat(f"{name}_mat", os.path.join(TEX, png_name), rough=0.62))
    pl.parent = root
    return root


def build_kaolin_sack(name, loc, rot_z=0.0, scale=1.0):
    root = empty(name, loc)
    root.rotation_euler = (0, 0, rot_z)
    root.scale = (scale, scale, scale)
    if os.path.exists(os.path.join(A, "hessian_230", "Diffuse.jpg")):
        m_bag = P.tex_mat(f"{name}_burlap", "hessian_230", "#d4c3a4", contrast=0.72, size=0.45, rough=0.90, bump=0.45)
    else:
        m_bag = flat_mat(f"{name}_burlap", "#cbb998", rough=0.90)
    m_lbl = image_mat(f"{name}_lbl", os.path.join(TEX, "kaolin_bag.png"), rough=0.82, bump=0.14)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.40))
    sack = bpy.context.active_object
    sack.name = f"{name}_body"
    sack.scale = (0.56, 0.34, 0.80)
    bpy.ops.object.transform_apply(scale=True)
    bv = sack.modifiers.new("bv", "BEVEL")
    bv.width = 0.09
    bv.segments = 4
    sack.data.materials.append(m_bag)
    sack.parent = root
    add_ink(sack, 0.011)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, -0.175, 0.42))
    lbl = bpy.context.active_object
    lbl.rotation_euler = (math.pi / 2, 0, 0)
    lbl.scale = (0.44, 0.56, 1.0)
    lbl.data.materials.append(m_lbl)
    lbl.parent = root
    return root


def build_spray_bottle(name, loc, scale=1.0):
    root = empty(name, loc)
    root.scale = (scale, scale, scale)
    m_tank = P.tex_mat(f"{name}_tan", "rusty_metal_04", "#48525e", contrast=0.7, size=0.5, rough=0.48) if os.path.exists(os.path.join(A, "rusty_metal_04", "Diffuse.jpg")) else flat_mat(f"{name}_tan", "#3a424c", rough=0.42, metal=0.65)
    m_lbl = image_mat(f"{name}_lbl", os.path.join(TEX, "spray_label.png"), rough=0.52)

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.22, depth=0.62, location=(0, 0, 0.31))
    b = bpy.context.active_object
    b.data.materials.append(m_tank)
    b.parent = root
    add_ink(b, 0.010)

    bpy.ops.mesh.primitive_plane_add(size=0.38, location=(0, -0.225, 0.34))
    pl = bpy.context.active_object
    pl.rotation_euler = (math.pi / 2, 0, 0)
    pl.data.materials.append(m_lbl)
    pl.parent = root
    return root


# ==============================================================================
# CAMERA-FACING HAND-DRAWN 2D SPRITE CARD INSECTS (lit live via flatshade!)
# ==============================================================================
def _card_plane(name, w, h, png, nrm, key_obj):
    me = bpy.data.meshes.new(name)
    hw, hh = w / 2.0, h / 2.0
    me.from_pydata([(-hw, -hh, 0.0), (hw, -hh, 0.0), (hw, hh, 0.0), (-hw, hh, 0.0)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[i].uv = c
    mat = flatshade.card_material(
        name + "_m", png, nrm, key_obj,
        emit=1.08, lo=0.56, hi=1.28, lit=0.42, sat=1.22, val=1.04, side=0.65,
    )
    me.materials.append(mat)
    o = link(bpy.data.objects.new(name, me))
    o.rotation_mode = "QUATERNION"
    o.visible_shadow = True
    return o


def build_bug_card(name, key_obj, loc=(0, 0, 2.0), kind="moth", scale=0.85, state="hunt"):
    """Expressive hand-drawn vec/rick10 2D bug card supporting instant live texture swaps."""
    root = empty(name, loc)
    root.rotation_mode = "QUATERNION"
    root.scale = (scale, scale, scale)
    w, h = 1.0, 0.75

    if kind == "moth":
        specs = {
            "hunt": ("moth_hunt.png", "moth_hunt_n.png"),
            "brake": ("moth_brake.png", "moth_brake_n.png"),
            "clay": ("moth_clay.png", "moth_clay_n.png"),
        }
    else:
        specs = {
            "hunt": ("beetle_hunt.png", "beetle_hunt_n.png"),
            "clay": ("beetle_clay.png", "beetle_clay_n.png"),
        }

    cards = {}
    for st, (png, nrm) in specs.items():
        pl = _card_plane(f"{name}_{st}", w, h, os.path.join(TEX, png), os.path.join(TEX, nrm), key_obj)
        pl.parent = root
        pl.hide_render = (st != state)
        cards[st] = pl

    return dict(root=root, cards=cards, kind=kind, base_scale=scale)


def anim_bug_card(bug, cam, f, state="hunt", tilt_deg=0.0, sx=1.0, sy=1.0, flip_x=False, seed=0):
    """Orient flat to camera (no gimbal flip), swap state card visibility, and layer wing-flutter breathing."""
    root = bug["root"]
    if state not in bug["cards"]:
        state = "clay" if "clay" in bug["cards"] and state == "brake" else "hunt"
    for st, pl in bug["cards"].items():
        pl.hide_render = (st != state)
    # Lively cartoon buzz flutter
    flutter = 1.0 + 0.055 * math.sin(f * 1.45 + seed * 1.9)
    flutter_y = 1.0 - 0.04 * math.sin(f * 1.45 + seed * 1.9)
    bs = bug["base_scale"]
    sign = -1.0 if flip_x else 1.0
    root.scale = (bs * sx * flutter * sign, bs * sy * flutter_y, bs)
    q = cam.rotation_quaternion @ Quaternion((0, 0, 1), math.radians(tilt_deg))
    root.rotation_quaternion = q


# ==============================================================================
# SUN-SHIELD MACRO: REAL FORKED BRANCH + REAL food_apple_01 PAIR + CLEAN RAYS
# ==============================================================================
def _make_arrow_mesh(name, shaft_r=0.018, head_r=0.052, length=0.56):
    bm = bmesh.new()
    s_len = length * 0.66
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=shaft_r, radius2=shaft_r,
                          depth=s_len, matrix=Matrix.Translation((0, 0, -s_len * 0.5)))
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=head_r, radius2=0.0,
                          depth=length - s_len, matrix=Matrix.Translation((0, 0, (length - s_len) * 0.5)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def build_sun_shield_pair(loc=(-0.65, 5.4, 2.08)):
    """Close-up forked apple branch with real food_apple_01 fruit: left heat-scorched vs right chalk-white deflecting rays."""
    root = empty("sun_shield_pair", loc)
    bark_mat = P.tex_mat("ss_bark", "pine_bark", "#6c4830", contrast=0.72, size=0.42, rough=0.88, bump=0.48)

    # Organic gently arched bark branch built from tapered rings
    bm = bmesh.new()
    seg_r = 12
    pts = [Vector((-1.35 + i * 0.30, 0.04 * math.sin(i * 0.7), 0.38 + 0.07 * math.sin(i * 0.55))) for i in range(10)]
    rings = []
    for i, p in enumerate(pts):
        rad = 0.072 * (1.0 - 0.35 * (i / 9.0))
        d = (pts[min(i + 1, 9)] - pts[max(i - 1, 0)]).normalized()
        q = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
        ring = [bm.verts.new(p + (q @ Vector((rad * math.cos(2 * math.pi * k / seg_r), rad * math.sin(2 * math.pi * k / seg_r), 0)))) for k in range(seg_r)]
        rings.append(ring)
    for i in range(len(rings) - 1):
        for k in range(seg_r):
            nk = (k + 1) % seg_r
            bm.faces.new((rings[i][k], rings[i][nk], rings[i + 1][nk], rings[i + 1][k]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    me_br = bpy.data.meshes.new("ss_branch_me")
    bm.to_mesh(me_br)
    bm.free()
    for p in me_br.polygons:
        p.use_smooth = True
    me_br.materials.append(bark_mat)
    br = link(bpy.data.objects.new("ss_branch", me_br))
    br.parent = root

    # Small hanging stems down to both macro apples
    for sx in (-0.54, 0.54):
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.014, depth=0.18, location=(sx, -0.02, 0.30))
        st = bpy.context.active_object
        st.data.materials.append(bark_mat)
        st.parent = root

    ap_me = load_shared_apple(0.42)
    orig_ap_mt = ap_me.materials[0] if len(ap_me.materials) else None

    # Left: blistered scorching apple
    al = link(bpy.data.objects.new("ss_apple_hot", ap_me))
    al.parent = root
    al.location = (-0.54, -0.02, 0.04)
    al.rotation_euler = (0.06, -0.1, 0.4)
    m_hot = make_apple_coat_mat("ss_ap_hot", orig_mt=None, blistered=True, clay_init=0.0)
    for idx in range(len(al.material_slots)):
        al.material_slots[idx].link = "OBJECT"
        al.material_slots[idx].material = m_hot

    # Right: chalk-dusted matte white apple preserving full dimpled geometry!
    ar = link(bpy.data.objects.new("ss_apple_clay", ap_me))
    ar.parent = root
    ar.location = (0.54, -0.02, 0.04)
    ar.rotation_euler = (0.04, 0.08, -0.5)
    m_clay = make_apple_coat_mat("ss_ap_clay", orig_mt=orig_ap_mt, clay_init=0.92, gloss=0.08)
    for idx in range(len(ar.material_slots)):
        ar.material_slots[idx].link = "OBJECT"
        ar.material_slots[idx].material = m_clay

    # Crisp sleek translucent sun rays (downward scorching orange vs reflected golden beams)
    m_hot_ray = flat_mat("hot_ray", "#ff681c", rough=0.25, emit=2.8, alpha=0.88)
    m_ref_ray = flat_mat("ref_ray", "#fff098", rough=0.25, emit=2.4, alpha=0.88)
    ar_me = _make_arrow_mesh("ss_arrow_me", shaft_r=0.017, head_r=0.052, length=0.52)

    rays_in, rays_out = [], []
    for dx in (-0.69, -0.54, -0.39):
        r_ = link(bpy.data.objects.new(f"ray_in_{dx:.2f}", ar_me.copy()))
        r_.location = (dx, -0.05, 0.80)
        r_.rotation_euler = (math.pi, 0, 0)
        r_.data.materials.append(m_hot_ray)
        r_.visible_shadow = False
        r_.parent = root
        rays_in.append((dx, r_))
    for dx, ang in ((0.39, -0.55), (0.54, 0.0), (0.69, 0.55)):
        r_ = link(bpy.data.objects.new(f"ray_out_{dx:.2f}", ar_me.copy()))
        r_.location = (dx, -0.05, 0.72)
        r_.rotation_euler = (0, ang, 0)
        r_.data.materials.append(m_ref_ray)
        r_.visible_shadow = False
        r_.parent = root
        rays_out.append((dx, ang, r_))

    return dict(root=root, rays_in=rays_in, rays_out=rays_out)


def build_rain_curtain(n=64, center=(-1.5, 6.5, 2.2), span=(8.0, 7.0, 4.4), seed=9):
    rng = random.Random(seed)
    m_rain = bpy.data.materials.get("rain_streak_v2")
    if not m_rain:
        m_rain = bpy.data.materials.new("rain_streak_v2")
        m_rain.use_nodes = True
        nt = m_rain.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = lin("#d4ecff")
        em.inputs["Strength"].default_value = 1.15
        mx = nt.nodes.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = 0.44
        nt.links.new(tr.outputs[0], mx.inputs[1])
        nt.links.new(em.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs[0])

    drops = []
    for k in range(n):
        x = center[0] + rng.uniform(-span[0] / 2, span[0] / 2)
        y = center[1] + rng.uniform(-span[1] / 2, span[1] / 2)
        z0 = center[2] + rng.uniform(-span[2] / 2, span[2] / 2)
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.0042, depth=0.52, location=(x, y, z0))
        d = bpy.context.active_object
        d.name = f"rain_{k}"
        d.rotation_euler = (0.0, 0.14, 0.0)
        d.data.materials.append(m_rain)
        d.visible_shadow = False
        drops.append((d, x, y, z0, rng.uniform(0.20, 0.30)))
    return drops


def build_orchard_world(mode="day", seed=1):
    """Build complete rolling American orchard landscape, un-inked fences, real trees/shrubs, lighting & haze."""
    if mode == "day":
        sky("kloofendal_48d_partly_cloudy_puresky_4k.hdr", strength=0.95, sun_az=-125.0, tint="#fff4de", sat=1.22)
        key = sun(-125.0, 34.0, 8.2, "#fff2cf")
        bounce_fill(key, 0.40, "#b8d6fa", el=22.0)
        hcol = "#d8e6f2"
    elif mode == "amber":
        sky("kloofendal_48d_partly_cloudy_puresky_4k.hdr", strength=0.92, sun_az=-110.0, tint="#ffcf8c", sat=1.35)
        key = sun(-110.0, 22.0, 8.6, "#ffcb88")
        bounce_fill(key, 0.38, "#94addc", el=20.0)
        hcol = "#f0cca0"
    elif mode == "sunset":
        sky("kloofendal_48d_partly_cloudy_puresky_4k.hdr", strength=0.95, sun_az=-138.0,
            tint="#ffd0b4", sat=1.35, grad=("#f89a4c", "#c85878", "#2a346c"))
        key = sun(-138.0, 14.0, 7.6, "#ffb074")
        bounce_fill(key, 0.40, "#7084c4", el=24.0)
        hcol = "#dca094"
    elif mode == "dusk":
        sky("kloppenheim_07_puresky_4k.hdr", strength=0.95, rot=35.0, tint="#b8ccfc", sat=1.30)
        key = sun(-120.0, 22.0, 4.0, "#a8c4ff", angle=0.6)
        sun(60.0, 56.0, 0.65, "#6882c8", angle=56.0, name="sky_fill")
        point((-4.6, 5.2, 2.2), 750.0, "#ffaa48", radius=0.16, name="shed_lantern")
        hcol = "#4a5c88"
    elif mode == "rain":
        sky("kloofendal_48d_partly_cloudy_puresky_4k.hdr", strength=0.88, sun_az=-120.0, tint="#9cb4d0", sat=0.78)
        key = sun(-120.0, 36.0, 6.4, "#dce8fa")
        bounce_fill(key, 0.42, "#9cb2d0", el=24.0)
        hcol = "#a8bacd"
    else:  # sunburst
        sky("kloofendal_48d_partly_cloudy_puresky_4k.hdr", strength=1.0, sun_az=-130.0,
            tint="#ffe8be", sat=1.32, grad=("#ffda88", "#e88464", "#446cb0"))
        key = sun(-130.0, 19.0, 8.5, "#ffdfa2")
        bounce_fill(key, 0.40, "#a6c2f2", el=22.0)
        hcol = "#f4cfa4"

    # Directional empty placed far toward sun so flatshade insect cards shade cleanly from real sun direction!
    sun_proxy = empty("sun_proxy", tuple(Vector(key["dir_from"]) * 120.0))

    haze((0, 12, 8), (64, 64, 24), 0.0007, hcol)
    if mode in ("day", "amber", "sunburst"):
        motes((0, 7.5, 2.0), (14, 14, 4.2), 110, "#fff2d4", seed=seed + 5, emit=0.55)

    def hf(x, y):
        base = 0.055 * math.sin(x * 0.24) * math.cos(y * 0.17) - (0.018 * abs(x) if abs(x) > 12 else 0.0)
        # Subtle tractor wheel-rut depressions along work aisles (X ≈ ±1.85 ± 0.42)
        rut = 0.0
        for rx in (-2.25, -1.42, 1.42, 2.25):
            rut -= 0.032 * math.exp(-((x - rx) / 0.24) ** 2)
        # Subtle raised orchard soil berms along tree rows (X = ±3.8)
        berm = 0.055 * (math.exp(-((x + 3.8) / 1.15) ** 2) + math.exp(-((x - 3.8) / 1.15) ** 2))
        micro = 0.028 * fbm(x, y, 0.35, 3, seed + 1.7)
        return base + rut + berm + micro

    TREE_XY = [(sx, ty) for sx in (-3.8, 3.8) for ty in (5.8, 10.6, 15.4, 20.2)]

    def forest_mask(x, y):
        # Fallen leaves/organic mulch along split-rail fence base & patchy field borders
        fence = math.exp(-(x / 0.85) ** 2) * 0.88
        patch = max(0.0, 0.45 + 0.55 * fbm(x, y, 0.22, 3, seed + 4.1))
        return min(1.0, max(fence, patch * 0.58))

    def rut_dirt(x, y):
        # Crisp worn dual tractor wheel-ruts + central orchard lane
        d = 0.0
        for rx in (-2.25, -1.42, 1.42, 2.25):
            d = max(d, math.exp(-((x - rx) / 0.38) ** 2) * 0.96)
        return d

    def tree_well(x, y):
        # Rich dark tilled mulch/soil rings right around every apple tree trunk!
        m = 0.0
        for tx, ty in TREE_XY:
            m = max(m, math.exp(-((math.hypot(x - tx, y - ty)) / 1.25) ** 2.4) * 1.0)
        return m

    layers = [
        ("sparse_grass", "#7c8c48", 1.55, 0.48),
        ("forest_ground_04" if os.path.exists(os.path.join(A, "forest_ground_04", "Diffuse.jpg")) else "leafy_grass", "#867052", 1.35, 0.52),
        ("park_dirt" if os.path.exists(os.path.join(A, "park_dirt", "Diffuse.jpg")) else "raked_dirt", "#967a5a", 1.25, 0.50),
        ("brown_mud_dry", "#644c34", 1.10, 0.54),
    ]
    gmat = ground_mat("orchard_ground", layers, haze_col=hcol)
    ground("orchard_floor", (90, 90), (160, 160), hf, gmat,
           {"g1": forest_mask, "g2": rut_dirt, "g3": tree_well}, center=(0, 14))

    rmat = ground_mat("valley_hills", [("sparse_grass", "#4c6c34", 7.0, 0.36), ("brown_mud_dry", "#5a4d3c", 6.0, 0.32)], haze_col=hcol, haze_d=(30, 190, 0.72))
    hill_ring("valley_ridge", 0.0, 14.0, 44.0, 140.0, 16.5, rmat, seed=seed + 3)

    trees_bg(16, lambda r: (r.uniform(-34, 34), r.uniform(23, 38)), hf, aid="island_tree_02", h=(6.5, 9.5), seed=seed + 10)

    def _grass_pt(r):
        # Richer grass clustered along fence, orchard borders & tree-well shoulders (never inside wheel ruts!)
        for _ in range(10):
            choice = r.random()
            if choice < 0.34:
                x, y = r.choice([-1, 1]) * r.uniform(0.14, 0.88), r.uniform(0.8, 20.0)
            elif choice < 0.64:
                tx, ty = r.choice(TREE_XY)
                ang = r.uniform(0, 6.28)
                rad = r.uniform(1.05, 2.15)
                x, y = tx + rad * math.cos(ang), ty + rad * math.sin(ang)
            elif choice < 0.84:
                x, y = r.choice([-1, 1]) * r.uniform(4.2, 9.2), r.uniform(1.5, 22.0)
            else:
                x, y = r.uniform(-6.8, 6.8), r.uniform(0.5, 21.0)
            if abs(abs(x) - 1.85) >= 0.56:
                return (x, y)
        return (r.choice([-1, 1]) * r.uniform(0.2, 0.8), r.uniform(1.0, 18.0))

    grass_scatter(300, _grass_pt, hf, aid="grass_medium_01", tint=("#2e4f1b", "#5c802e", "#9cb64c"), h=(0.18, 0.42), seed=seed + 20)
    grass_scatter(200, _grass_pt, hf, aid="grass_bermuda_01", tint=("#3c5622", "#6c8634", "#a8a852"), h=(0.10, 0.28), seed=seed + 25)
    shrub_scatter(34, lambda r: (r.choice([-1, 1]) * r.uniform(0.18, 0.72), r.uniform(1.8, 19.5)), hf, aid="shrub_04", h=(0.24, 0.46), seed=seed + 30)

    # Natural stones, pebbles & fallen orchard twigs (zero ink hull!)
    prop_scatter(24, lambda r: (r.choice([-1, 1]) * r.uniform(0.18, 2.85), r.uniform(1.0, 17.5)), hf, "rock_07", h=(0.06, 0.16), rot_tilt=0.12, seed=seed + 41)
    prop_scatter(20, lambda r: (r.choice([-1, 1]) * r.uniform(0.25, 4.8), r.uniform(1.5, 18.0)), hf, "stone_01", h=(0.05, 0.13), rot_tilt=0.12, seed=seed + 43)
    prop_scatter(24, lambda r: (r.choice([-3.8, 3.8]) + r.uniform(-1.5, 1.5), r.choice([5.8, 10.6, 15.4]) + r.uniform(-1.5, 1.5)), hf, "dry_branches_medium_01", h=(0.06, 0.14), rot_tilt=0.06, seed=seed + 47)
    scatter_fallen_apples(hf, west_blistered=False, east_blistered=(mode in ("amber", "sunset", "dusk", "sunburst")), seed=seed + 53)

    build_fence("split_fence", (0.0, 1.8), (0.0, 21.0), posts=14)
    for _aid, _pos, _rz, _h in (
        ("wooden_crate_01", (-5.5, 4.2), 0.35, 0.65),
        ("wooden_bucket_01", (-4.8, 4.5), -0.4, 0.44),
        ("wooden_crate_01", (5.4, 4.5), -0.25, 0.65),
    ):
        asset(_aid, (_pos[0], _pos[1], hf(_pos[0], _pos[1]) - 0.01), rot_z=_rz, height=_h)
    if mode in ("dusk",):
        asset("Lantern_01", (-4.6, 5.2, 1.85), rot_z=0.2, height=0.45)

    return dict(key=key, sun_proxy=sun_proxy, hf=hf, mode=mode, hcol=hcol)
