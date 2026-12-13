"""04-white-orchards: US Summer Apple Orchards, Split-Rail Boundary, Brass Clay Sprayer,
Kaolin Coating Shader, Cartoon Orchard Moths/Beetles, Sun-Shield Macro & Rain Rinse for Blender 5.3 / Cycles.
Follows rick-style-short world.md / SKILL.md rules: Poly Haven CC0 textures/models/HDRIs,
inverted-hull ink on custom hero models, one hard key sun + soft fill (verified by one_shadow_check),
cube volume haze, and zero pure black.
"""
import glob
import math
import os
import random
import sys
import bmesh
import bpy
from mathutils import Euler, Matrix, Vector, noise

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import props_lib as P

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
        hue.inputs["Factor"].default_value = 0.25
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
            nz.inputs["Scale"].default_value = 1.3
            nz.inputs["Detail"].default_value = 6
            L(xyz, nz.inputs["Vector"])
            ad = N.new("ShaderNodeMath")
            ad.operation = "MULTIPLY_ADD"
            ad.inputs[1].default_value = 0.6
            ad.inputs[2].default_value = -0.3
            L(nz.outputs["Fac"], ad.inputs[0])
            su = N.new("ShaderNodeMath")
            su.operation = "ADD"
            L(at.outputs["Fac"], su.inputs[0])
            L(ad.outputs[0], su.inputs[1])
            sm = N.new("ShaderNodeMapRange")
            sm.interpolation_type = "SMOOTHSTEP"
            sm.inputs["From Min"].default_value = 0.4
            sm.inputs["From Max"].default_value = 0.6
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
    nm.inputs["Strength"].default_value = 0.9
    L(blend(nrms), nm.inputs["Color"])
    L(nm.outputs[0], b.inputs["Normal"])
    rr = N.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.72
    rr.inputs["To Max"].default_value = 0.98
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


def kit(aid, height=None):
    key = (aid, height)
    if key in _KITS:
        return _KITS[key]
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
        me = o.data.copy()
        me.name = "kit_" + o.name
        me.transform(o.matrix_world)
        meshes.append(me)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    _KITS[key] = meshes
    return meshes


def kit_norm(meshes, height=None, each=True):
    groups = [[m] for m in meshes] if each else [meshes]
    for g in groups:
        vs = [v.co for m in g for v in m.vertices]
        if not vs:
            continue
        z0 = min(v.z for v in vs)
        z1 = max(v.z for v in vs)
        cx = sum(v.x for v in vs) / len(vs)
        cy = sum(v.y for v in vs) / len(vs)
        k = height / max(1e-4, z1 - z0) if height else 1.0
        for m in g:
            for v in m.vertices:
                v.co = Vector(((v.co.x - cx) * k, (v.co.y - cy) * k, (v.co.z - z0) * k))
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


def trees_bg(n, region, gz, aid="island_tree_02", h=(6, 9.5), seed=2, leaf="#4f7c34"):
    ms = kit_norm([m.copy() for m in kit(aid)], each=False)
    if not ms:
        return []
    for mm in ms:
        for i, mt in enumerate(mm.materials):
            if mt is None:
                continue
            c = mt.copy()
            mm.materials[i] = c
            nt = c.node_tree
            Nn = nt.nodes
            bs = next((x for x in Nn if x.type == "BSDF_PRINCIPLED"), None)
            tex = next((x for x in Nn if x.type == "TEX_IMAGE" and x.image and "diff" in x.image.name.lower()), None)
            if not bs or not tex:
                continue
            dim = Nn.new("ShaderNodeMix")
            dim.data_type = "RGBA"
            dim.blend_type = "MULTIPLY"
            dim.inputs["Factor"].default_value = 1.0
            nt.links.new(tex.outputs["Color"], dim.inputs["A"])
            nt.links.new(dim.outputs["Result"], bs.inputs["Base Color"])
            if "lea" in c.name.lower():
                dim.inputs["B"].default_value = lin(leaf)
                bw = Nn.new("ShaderNodeRGBToBW")
                nt.links.new(tex.outputs["Color"], bw.inputs[0])
                mr = Nn.new("ShaderNodeMapRange")
                mr.inputs["From Min"].default_value = 0.025
                mr.inputs["From Max"].default_value = 0.07
                nt.links.new(bw.outputs[0], mr.inputs["Value"])
                nt.links.new(mr.outputs["Result"], bs.inputs["Alpha"])
            else:
                dim.inputs["B"].default_value = (0.68, 0.62, 0.56, 1)
    ht = max(v.co.z for m in ms for v in m.vertices)
    rng = random.Random(seed)
    out = []
    tries = 0
    while len(out) < n and tries < n * 30:
        tries += 1
        p = region(rng)
        if p is None:
            continue
        s = rng.uniform(*h) / ht
        par = empty("bg_tree", (p[0], p[1], gz(p[0], p[1]) - 0.1))
        par.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        par.scale = (s, s, s)
        for mm in ms:
            put(mm, (0, 0, 0), 0, 1.0, "bg_tree_m").parent = par
        out.append(par)
    return out


def grass_scatter(n, region, gz, tint=("#345a1e", "#5b8e30", "#9bc448"), h=(0.24, 0.48), seed=5):
    gd = os.path.join(A, "grass_medium_01", "textures")
    if not os.path.exists(gd):
        return
    m = bpy.data.materials.new("grass_wo")
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    Lk = nt.links.new
    bs = N["Principled BSDF"]
    bs.inputs["Roughness"].default_value = 0.72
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
    ms = kit_norm([mm.copy() for mm in kit("grass_medium_01")])
    for mm in ms:
        mm.materials.clear()
        mm.materials.append(m)
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = region(rng)
        if p is None or not ms:
            continue
        me = rng.choice(ms)
        ht = max(v.co.z for v in me.vertices) or 0.4
        o = put(me, (p[0], p[1], gz(p[0], p[1]) - 0.02), rng.uniform(0, 6.28), rng.uniform(*h) / ht, "grass_wo", shadow=False)
        out.append(o)
    return out


# ==============================================================================
# CUSTOM ORCHARD ARCHITECTURE, CLAY COATING SHADERS & HERO PROPS
# ==============================================================================
def make_clay_leaf_mat(name, base_col="#4c8c30", clay_col="#eef1f5", glossy=False):
    """Canopy material whose clay_mix input (0=summer green, 1=chalk clay white) animates smoothly live."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    L = nt.links.new
    bs = N["Principled BSDF"]
    bs.inputs["Roughness"].default_value = 0.38 if glossy else 0.78
    bs.inputs["Coat Weight"].default_value = 0.42 if glossy else 0.0
    bs.inputs["Sheen Weight"].default_value = 0.25

    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.2
    nz.inputs["Detail"].default_value = 2.0
    tc = N.new("ShaderNodeTexCoord")
    L(tc.outputs["Object"], nz.inputs["Vector"])

    # Slight natural light/dark green mottling
    var_mix = N.new("ShaderNodeMix")
    var_mix.data_type = "RGBA"
    var_mix.inputs[6].default_value = lin(base_col)
    c_dk = tuple(c * 0.72 for c in lin(base_col)[:3]) + (1.0,)
    var_mix.inputs[7].default_value = c_dk
    L(nz.outputs["Fac"], var_mix.inputs[0])

    # Clay coating mix node (animated via node input value!)
    clay_mix = N.new("ShaderNodeMix")
    clay_mix.name = "clay_mix"
    clay_mix.data_type = "RGBA"
    clay_mix.inputs[0].default_value = 0.0
    L(var_mix.outputs[2], clay_mix.inputs[6])
    clay_mix.inputs[7].default_value = lin(clay_col)
    L(clay_mix.outputs[2], bs.inputs["Base Color"])
    return m


def make_apple_coat_mat(name, red_col="#c92622", green_col="#76a638", clay_col="#f2f4f7", gloss=0.45):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    L = nt.links.new
    bs = N["Principled BSDF"]
    bs.inputs["Roughness"].default_value = 0.28
    bs.inputs["Coat Weight"].default_value = gloss
    bs.inputs["Coat Roughness"].default_value = 0.14

    tc = N.new("ShaderNodeTexCoord")
    sx = N.new("ShaderNodeSeparateXYZ")
    L(tc.outputs["Generated"], sx.inputs[0])
    cr = N.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.25
    cr.color_ramp.elements[0].color = lin(green_col)
    cr.color_ramp.elements[1].position = 0.65
    cr.color_ramp.elements[1].color = lin(red_col)
    L(sx.outputs["Z"], cr.inputs[0])

    clay_mix = N.new("ShaderNodeMix")
    clay_mix.name = "clay_mix"
    clay_mix.data_type = "RGBA"
    clay_mix.inputs[0].default_value = 0.0
    L(cr.outputs["Color"], clay_mix.inputs[6])
    clay_mix.inputs[7].default_value = lin(clay_col)
    L(clay_mix.outputs[2], bs.inputs["Base Color"])
    return m


def _create_lobe_mesh(name, lobes):
    bm = bmesh.new()
    for (cx, cy, cz, rx, ry, rz) in lobes:
        m = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((rx, ry, rz, 1.0))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0, matrix=m)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def build_apple_tree(name, loc, state="green", clay_init=0.0, scale=1.0, seed=1):
    """Clean-toon orchard apple tree with Poly Haven pine_bark trunk + articulated forks +
    clay-mix canopy + apples (green, white, blistered, or bare stripped twigs).
    """
    rng = random.Random(seed)
    root = empty(name, loc)
    root.scale = (scale, scale, scale)

    bark_mat = P.tex_mat(f"{name}_bark", "pine_bark", "#6b4c35", contrast=0.65, size=0.6, rough=0.88, bump=0.45)

    # Trunk + 4 upturned Y-limbs built cleanly as tapered polygons
    bm = bmesh.new()
    def add_limb(p0, p1, r0, r1, seg=8):
        d = Vector(p1) - Vector(p0)
        q = d.to_track_quat("Z", "Y").to_matrix().to_4x4()
        ring0, ring1 = [], []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            v0 = Vector(p0) + (q @ Vector((r0 * math.cos(a), r0 * math.sin(a), 0)))
            v1 = Vector(p1) + (q @ Vector((r1 * math.cos(a), r1 * math.sin(a), 0)))
            ring0.append(bm.verts.new(v0))
            ring1.append(bm.verts.new(v1))
        for k in range(seg):
            nk = (k + 1) % seg
            bm.faces.new((ring0[k], ring0[nk], ring1[nk], ring1[k]))
        bm.faces.new(ring1)

    add_limb((0, 0, -0.08), (0.04, 0.02, 1.48), 0.24, 0.16)
    branches = [
        ((0.02, 0.0, 1.32), (0.85, 0.35, 2.35), 0.12, 0.055),
        ((0.02, 0.0, 1.35), (-0.82, 0.28, 2.38), 0.12, 0.055),
        ((0.03, 0.02, 1.38), (0.18, -0.82, 2.42), 0.11, 0.05),
        ((0.03, 0.02, 1.42), (-0.12, 0.78, 2.45), 0.11, 0.05),
    ]
    for p0, p1, r0, r1 in branches:
        add_limb(p0, p1, r0, r1)
        if state == "bare":
            # Chewed dry skeletal twigs
            tip = Vector(p1)
            add_limb(tip, tip + Vector((rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), 0.55)), 0.045, 0.015, seg=6)
    me_tr = bpy.data.meshes.new(name + "_trunk")
    bm.to_mesh(me_tr)
    bm.free()
    for p in me_tr.polygons:
        p.use_smooth = True
    me_tr.materials.append(bark_mat)
    tr_o = link(bpy.data.objects.new(name + "_trunk", me_tr))
    tr_o.parent = root
    add_ink(tr_o, 0.018)

    canopy_obj = None
    leaf_mat = None
    apple_mat = None
    apples = []

    if state != "bare":
        glossy = (state == "rinsed")
        leaf_mat = make_clay_leaf_mat(f"{name}_leaf_m", "#4e8f30", "#eff2f6", glossy=glossy)
        leaf_mat.node_tree.nodes["clay_mix"].inputs[0].default_value = clay_init
        lobes = [
            (0.0, 0.0, 2.75, 1.15, 1.05, 0.85),
            (0.88, 0.22, 2.42, 0.78, 0.74, 0.64),
            (-0.86, 0.18, 2.46, 0.78, 0.72, 0.64),
            (0.14, -0.84, 2.48, 0.74, 0.76, 0.62),
            (-0.10, 0.80, 2.52, 0.76, 0.74, 0.62),
            (0.0, 0.05, 3.32, 0.72, 0.68, 0.58),
        ]
        me_cn = _create_lobe_mesh(name + "_canopy", lobes)
        me_cn.materials.append(leaf_mat)
        canopy_obj = link(bpy.data.objects.new(name + "_canopy", me_cn))
        canopy_obj.parent = root
        add_ink(canopy_obj, 0.022)

    if state in ("green", "white", "blistered", "rinsed"):
        if state == "blistered":
            apple_mat = make_apple_coat_mat(f"{name}_ap_m", red_col="#8c5424", green_col="#4a4022", gloss=0.12)
        else:
            apple_mat = make_apple_coat_mat(f"{name}_ap_m", red_col="#cf2420", green_col="#76a83a", gloss=0.55 if state == "rinsed" else 0.35)
        apple_mat.node_tree.nodes["clay_mix"].inputs[0].default_value = clay_init

        ap_bm = bmesh.new()
        bmesh.ops.create_uvsphere(ap_bm, u_segments=14, v_segments=10, radius=0.115)
        ap_me = bpy.data.meshes.new(name + "_ap_mesh")
        ap_bm.to_mesh(ap_me)
        ap_bm.free()
        for p in ap_me.polygons:
            p.use_smooth = True
        ap_me.materials.append(apple_mat)

        spots = [
            (0.86, -0.45, 2.15), (-0.82, -0.48, 2.18), (0.35, -0.92, 2.28),
            (-0.42, -0.88, 2.34), (0.98, 0.10, 2.38), (-0.96, 0.14, 2.32),
            (0.05, -0.96, 2.65), (0.62, -0.68, 2.75), (-0.58, -0.70, 2.78),
            (0.45, 0.72, 2.44), (-0.48, 0.68, 2.48), (0.12, -0.58, 3.12),
        ]
        for k, sp in enumerate(spots):
            ao = link(bpy.data.objects.new(f"{name}_ap_{k}", ap_me))
            ao.parent = root
            ao.location = sp
            sc_ = rng.uniform(0.88, 1.15)
            ao.scale = (sc_, sc_, sc_ * 0.94)
            add_ink(ao, 0.008)
            apples.append(ao)

    return dict(root=root, trunk=tr_o, canopy=canopy_obj, leaf_mat=leaf_mat, apple_mat=apple_mat, apples=apples)


def set_tree_clay(tree, amt):
    """Set static chalk clay mix on both tree canopy and apples."""
    val = max(0.0, min(1.0, float(amt)))
    if tree.get("leaf_mat"):
        tree["leaf_mat"].node_tree.nodes["clay_mix"].inputs[0].default_value = val
    if tree.get("apple_mat"):
        tree["apple_mat"].node_tree.nodes["clay_mix"].inputs[0].default_value = val * 0.95


def key_tree_clay(tree, frame_vals):
    """Keyframe chalk clay mix directly onto material node trees so shot.blend replays cleanly per frame."""
    for mat_key in ("leaf_mat", "apple_mat"):
        mat = tree.get(mat_key)
        if not mat or not mat.node_tree:
            continue
        sock = mat.node_tree.nodes["clay_mix"].inputs[0]
        mul = 1.0 if mat_key == "leaf_mat" else 0.95
        for f, val in frame_vals:
            sock.default_value = max(0.0, min(1.0, float(val) * mul))
            sock.keyframe_insert("default_value", frame=int(f))


def build_fence(name, p0, p1, posts=12, z0=0.0):
    root = empty(name, (0, 0, z0))
    wood_mat = P.tex_mat(f"{name}_wood", "rough_wood", "#dcd4c4", contrast=0.7, size=0.8, rough=0.85, bump=0.35)
    a, b = Vector(p0), Vector(p1)
    d = b - a
    L = d.length
    ang = math.atan2(d.y, d.x)

    bm = bmesh.new()
    for i in range(posts + 1):
        u = i / posts
        px, py = a.x + d.x * u, a.y + d.y * u
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((px, py, 0.62)) @ Matrix.Diagonal((0.11, 0.11, 1.28, 1.0)))
    for rz in (0.45, 0.96):
        cx, cy = (a.x + b.x) / 2, (a.y + b.y) / 2
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((cx, cy, rz)) @ Matrix.Rotation(ang, 4, "Z") @ Matrix.Diagonal((L, 0.055, 0.11, 1.0))
        )
    me = bpy.data.meshes.new(name + "_mesh")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(wood_mat)
    fo = link(bpy.data.objects.new(name + "_rails", me))
    fo.parent = root
    add_ink(fo, 0.014)
    return root


def build_sprayer_rig(name, loc=(-2.2, 6.2, 0.0)):
    """Wheeled barrel tank + coiled hose + brass spray wand + billowing chalk-white mist plume."""
    root = empty(name, loc)
    wood_mat = P.tex_mat(f"{name}_tank_w", "weathered_planks", "#8c5c34", contrast=0.75, size=0.6, rough=0.82, bump=0.35)
    brass_mat = flat_mat(f"{name}_brass", "#d4a438", rough=0.28, metal=0.85)
    iron_mat = flat_mat(f"{name}_iron", "#26282e", rough=0.45, metal=0.78)
    clay_mat = flat_mat(f"{name}_clay_liq", "#f4f6f8", rough=0.65, emit=0.08)

    # Tank barrel on low hand-cart frame
    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.42, depth=0.92, location=(0, 0, 0.66))
    tank = bpy.context.active_object
    tank.name = f"{name}_tank"
    tank.data.materials.append(wood_mat)
    tank.parent = root
    add_ink(tank, 0.015)

    for hz in (0.34, 0.96):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.43, minor_radius=0.02, location=(0, 0, hz))
        hoop = bpy.context.active_object
        hoop.data.materials.append(iron_mat)
        hoop.parent = root

    for wx in (-0.48, 0.48):
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.28, depth=0.08, location=(wx, 0, 0.28))
        wh = bpy.context.active_object
        wh.rotation_euler = (0, math.pi / 2, 0)
        wh.data.materials.append(wood_mat)
        wh.parent = root
        add_ink(wh, 0.012)

    # Top lid & clay white spill rim
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.35, depth=0.05, location=(0, 0, 1.12))
    liq = bpy.context.active_object
    liq.data.materials.append(clay_mat)
    liq.parent = root

    # Brass wand pivot (moved dynamically by bake script!)
    wand = empty(f"{name}_wand", (0.5, -0.3, 1.05), parent=root)
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.025, depth=1.05, location=(0, 0.52, 0))
    barrel = bpy.context.active_object
    barrel.rotation_euler = (math.pi / 2, 0, 0)
    barrel.data.materials.append(brass_mat)
    barrel.parent = wand
    add_ink(barrel, 0.008)

    # 16 billowing white mist spray puffs along wand stream
    mist_m = flat_mat(f"{name}_mist", "#f6f8fa", rough=0.88, emit=0.14)
    puffs = []
    for k in range(16):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.14, location=(0, 1.1 + k * 0.16, 0))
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
    add_ink(fo, 0.012)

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
    m_bag = image_mat(f"{name}_lbl", os.path.join(TEX, "kaolin_bag.png"), rough=0.84)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.42))
    sack = bpy.context.active_object
    sack.name = f"{name}_body"
    sack.scale = (0.58, 0.34, 0.84)
    bpy.ops.object.transform_apply(scale=True)
    # Bevel nicely for plush sack silhouette
    bv = sack.modifiers.new("bv", "BEVEL")
    bv.width = 0.08
    bv.segments = 3
    sack.data.materials.append(m_bag)
    sack.parent = root
    add_ink(sack, 0.014)
    return root


def build_spray_bottle(name, loc, scale=1.0):
    root = empty(name, loc)
    root.scale = (scale, scale, scale)
    m_tank = flat_mat(f"{name}_tan", "#3a424c", rough=0.42, metal=0.65)
    m_lbl = image_mat(f"{name}_lbl", os.path.join(TEX, "spray_label.png"), rough=0.52)

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.22, depth=0.62, location=(0, 0, 0.31))
    b = bpy.context.active_object
    b.data.materials.append(m_tank)
    b.parent = root
    add_ink(b, 0.012)

    bpy.ops.mesh.primitive_plane_add(size=0.38, location=(0, -0.225, 0.34))
    pl = bpy.context.active_object
    pl.rotation_euler = (math.pi / 2, 0, 0)
    pl.data.materials.append(m_lbl)
    pl.parent = root
    return root


def build_bug(name, loc=(0, 0, 2.0), kind="moth", scale=1.0, clay_boots=False):
    """Expressive cartoon orchard moth/beetle with animated flapping wings, big eyes & optional white clay boots."""
    root = empty(name, loc)
    root.scale = (scale, scale, scale)

    body_col = "#6d5244" if kind == "moth" else "#382e4a"
    wing_col = "#9c7e62" if kind == "moth" else "#483c60"
    m_body = flat_mat(f"{name}_bd", body_col, rough=0.68)
    m_wing = flat_mat(f"{name}_wg", wing_col, rough=0.58)
    m_eye = flat_mat(f"{name}_ew", "#f8f9fc", rough=0.22, emit=0.28)
    m_pupil = flat_mat(f"{name}_ep", "#141018", rough=0.2)
    m_clay = flat_mat(f"{name}_cb", "#f2f5f8", rough=0.78)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.14, location=(0, 0, 0))
    body = bpy.context.active_object
    body.scale = (0.72, 1.65, 0.68)
    body.data.materials.append(m_body)
    body.parent = root
    add_ink(body, 0.008)

    # Big comic eye pair facing forward (-Y)
    eyes = []
    for sd in (-1, 1):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.072, location=(sd * 0.068, -0.19, 0.05))
        ew = bpy.context.active_object
        ew.data.materials.append(m_eye)
        ew.parent = root
        bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.036, location=(0, -0.055, 0))
        pu = bpy.context.active_object
        pu.data.materials.append(m_pupil)
        pu.parent = ew
        eyes.append(ew)

    # Hinged Wings
    wings = []
    for sd in (-1, 1):
        wp = empty(f"{name}_wp_{sd}", (sd * 0.06, -0.02, 0.05), parent=root)
        bpy.ops.mesh.primitive_circle_add(vertices=12, radius=0.22, fill_type="NGON", location=(sd * 0.21, 0.05, 0))
        wm = bpy.context.active_object
        wm.scale = (1.15, 0.72, 1.0)
        wm.data.materials.append(m_wing)
        wm.parent = wp
        add_ink(wm, 0.006)
        wings.append((sd, wp))

    # 6 Cartoon Legs + optional oversized sticky chalk clay boot blobs!
    legs = []
    for row_i, ly in enumerate((-0.09, 0.0, 0.09)):
        for sd in (-1, 1):
            lp = empty(f"{name}_leg_{sd}_{row_i}", (sd * 0.07, ly, -0.05), parent=root)
            bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.014, depth=0.14, location=(sd * 0.04, 0, -0.07))
            lm = bpy.context.active_object
            lm.rotation_euler = (0, sd * 0.35, 0)
            lm.data.materials.append(m_pupil)
            lm.parent = lp
            if clay_boots:
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.052, location=(sd * 0.07, 0, -0.14))
                cl = bpy.context.active_object
                cl.scale = (1.1, 1.15, 0.85)
                cl.data.materials.append(m_clay)
                cl.parent = lp
                add_ink(cl, 0.005)
            legs.append((row_i, sd, lp))

    return dict(root=root, eyes=eyes, wings=wings, legs=legs)


def anim_bug(bug, f, wing_speed=1.35, eye_scale=1.0, boot_shake=0.0):
    for sd, wp in bug["wings"]:
        fl = math.sin(f * wing_speed) * 0.65 + 0.15
        wp.rotation_euler = (0, -sd * fl, 0)
    for ew in bug["eyes"]:
        ew.scale = (eye_scale, eye_scale, eye_scale)
    if boot_shake > 0:
        for row_i, sd, lp in bug["legs"]:
            wob = boot_shake * math.sin(f * 1.85 + row_i * 1.3 + sd * 0.9)
            lp.rotation_euler = (wob, sd * 0.45 * wob, wob * 0.5)


def build_sun_shield_pair(loc=(0.0, 6.0, 1.75)):
    """Tight branch closeup: uncoated green apple steaming under fiery rays vs white-clay apple reflecting rays."""
    root = empty("sun_shield_pair", loc)
    bark_mat = P.tex_mat("ss_bark", "pine_bark", "#6a4830", contrast=0.7, size=0.45, rough=0.86)
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.085, depth=2.3, location=(0, 0, 0.35))
    br = bpy.context.active_object
    br.rotation_euler = (0, math.pi / 2, 0)
    br.data.materials.append(bark_mat)
    br.parent = root
    add_ink(br, 0.012)

    # Left: uncoated apple roasting orange
    ap_hot = make_apple_coat_mat("ss_ap_hot", red_col="#c95e22", green_col="#7c6c22", gloss=0.22)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.24, location=(-0.56, -0.04, 0.05))
    al = bpy.context.active_object
    al.scale = (1.0, 1.0, 0.92)
    al.data.materials.append(ap_hot)
    al.parent = root
    add_ink(al, 0.012)

    # Right: white chalk clay apple cooling & deflecting
    ap_clay = flat_mat("ss_ap_clay", "#f2f5f9", rough=0.68, coat=0.1)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.24, location=(0.56, -0.04, 0.05))
    ar = bpy.context.active_object
    ar.scale = (1.0, 1.0, 0.92)
    ar.data.materials.append(ap_clay)
    ar.parent = root
    add_ink(ar, 0.012)

    # Fiery sun arrow beams (downward onto hot apple, reflected cleanly upward off clay apple)
    m_hot_ray = flat_mat("hot_ray", "#ff6820", rough=0.3, emit=2.6)
    m_ref_ray = flat_mat("ref_ray", "#fff0a0", rough=0.3, emit=2.2)

    rays_in, rays_out = [], []
    for k, dx in enumerate((-0.72, -0.56, -0.40)):
        bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.045, radius2=0.0, depth=0.65, location=(dx, -0.06, 0.72))
        r_ = bpy.context.active_object
        r_.rotation_euler = (math.pi, 0, 0)
        r_.data.materials.append(m_hot_ray)
        r_.visible_shadow = False
        r_.parent = root
        rays_in.append((dx, r_))
    for k, (dx, ang) in enumerate(((0.40, -0.55), (0.56, 0.0), (0.72, 0.55))):
        bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.0, radius2=0.05, depth=0.68, location=(dx, -0.06, 0.68))
        r_ = bpy.context.active_object
        r_.rotation_euler = (0, ang, 0)
        r_.data.materials.append(m_ref_ray)
        r_.visible_shadow = False
        r_.parent = root
        rays_out.append((dx, ang, r_))

    return dict(root=root, rays_in=rays_in, rays_out=rays_out)


def build_rain_curtain(n=48, center=(0.0, 7.0, 2.2), span=(9.0, 7.0, 4.2), seed=9):
    rng = random.Random(seed)
    m_rain = flat_mat("rain_streak", "#c8e4ff", rough=0.1, emit=0.95)
    drops = []
    for k in range(n):
        x = center[0] + rng.uniform(-span[0] / 2, span[0] / 2)
        y = center[1] + rng.uniform(-span[1] / 2, span[1] / 2)
        z0 = center[2] + rng.uniform(-span[2] / 2, span[2] / 2)
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.010, depth=0.48, location=(x, y, z0))
        d = bpy.context.active_object
        d.name = f"rain_{k}"
        d.rotation_euler = (0.0, 0.14, 0.0)
        d.data.materials.append(m_rain)
        d.visible_shadow = False
        drops.append((d, x, y, z0, rng.uniform(0.18, 0.28)))
    return drops


def build_orchard_world(mode="day", seed=1):
    """Build complete rolling American orchard landscape, fences, farm props, lighting & haze."""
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

    # Huge volume haze cube (>12m so never flagged by bbox clearance check!)
    haze((0, 12, 8), (64, 64, 24), 0.0007, hcol)
    if mode in ("day", "amber", "sunburst"):
        motes((0, 7.5, 2.0), (14, 14, 4.2), 110, "#fff2d4", seed=seed + 5, emit=0.55)

    def hf(x, y):
        return 0.06 * math.sin(x * 0.25) * math.cos(y * 0.18) - (0.018 * abs(x) if abs(x) > 12 else 0.0)

    def row_dirt(x, y):
        return max(0.0, 1.0 - abs(abs(x) - 1.9) / 0.8) * 0.72

    gmat = ground_mat("orchard_ground", [
        ("leafy_grass", "#4d782c", 3.8, 0.32),
        ("sparse_grass", "#668238", 3.2, 0.30),
        ("raked_dirt", "#7c6044", 2.4, 0.36),
    ], haze_col=hcol)
    ground("orchard_floor", (90, 90), (88, 88), hf, gmat, {"g1": row_dirt, "g2": lambda x, y: row_dirt(x, y) * 0.8}, center=(0, 14))

    rmat = ground_mat("valley_hills", [("sparse_grass", "#4c6c34", 7.0, 0.28), ("brown_mud_dry", "#5a4d3c", 6.0, 0.24)], haze_col=hcol, haze_d=(30, 190, 0.72))
    hill_ring("valley_ridge", 0.0, 14.0, 44.0, 140.0, 16.5, rmat, seed=seed + 3)

    # Background border woods far behind orchard aisles (r >= 22m)
    trees_bg(16, lambda r: (r.uniform(-34, 34), r.uniform(23, 38)), hf, aid="island_tree_02", h=(6.5, 9.5), seed=seed + 10)
    grass_scatter(46, lambda r: (r.choice([-1, 1]) * r.uniform(0.25, 0.9) if r.random() < 0.5 else r.uniform(-7.0, 7.0), r.uniform(1.0, 18.0)), hf, seed=seed + 20)

    # Split-rail fence along X=0.0 from Y=1.8 to Y=21.0 separating His vs Neighbor rows cleanly!
    build_fence("split_fence", (0.0, 1.8), (0.0, 21.0), posts=14)
    # Roadside crate/bucket farm accents outside central camera aisle
    asset("wooden_crate_01", (-5.5, 4.2, hf(-5.5, 4.2)), rot_z=0.35, height=0.65)
    asset("wooden_bucket_01", (-4.8, 4.5, hf(-4.8, 4.5)), rot_z=-0.4, height=0.44)
    asset("wooden_crate_01", (5.4, 4.5, hf(5.4, 4.5)), rot_z=-0.25, height=0.65)
    if mode in ("dusk",):
        asset("Lantern_01", (-4.6, 5.2, 1.85), rot_z=0.2, height=0.45)

    return dict(key=key, hf=hf, mode=mode, hcol=hcol)
