"""kit2 Blender builder: our cast as glossy 3D toy bodies (painted clothes) + inflated cream head cards + 3D hats/topknots +
black stick limbs, lit by ONE warm fire source (plus a faint blue moon rim / sky ambience), real shadows.
blender -b -P kit2/build2.py -- --chars taro --shot close --expr calm --out render/kit2_close_v1.png [--res 540,960] [--samples 128]"""
import bpy, bmesh, sys, os, math, json
from mathutils import Vector, Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cast2 as C2
TEX = os.path.join(HERE, "tex")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(n, d):
    return argv[argv.index(n) + 1] if n in argv else d


META = json.load(open(os.path.join(TEX, "meta.json")))
sc = bpy.context.scene


def link(o): sc.collection.objects.link(o); return o


def hexc(h, a=1.0):
    h = h.lstrip("#"); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (a,)


def img(name, noncolor=False):
    im = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    if noncolor: im.colorspace_settings.name = "Non-Color"
    return im


def principled(name, base=None, image=None, rough=0.5, coat=0.0, coat_rough=0.1, spec=0.5, alpha_from_image=False, emit=None, estr=0.0, metal=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough; b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = coat_rough
    b.inputs["Specular IOR Level"].default_value = spec; b.inputs["Metallic"].default_value = metal
    if base: b.inputs["Base Color"].default_value = hexc(base)
    if image:
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = img(image); t.interpolation = "Cubic"
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if alpha_from_image: nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    if emit: b.inputs["Emission Color"].default_value = hexc(emit); b.inputs["Emission Strength"].default_value = estr
    return m


def outline_mat():
    m = bpy.data.materials.get("ink_hull")
    if m: return m
    m = bpy.data.materials.new("ink_hull"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); mx = nt.nodes.new("ShaderNodeMixShader"); g = nt.nodes.new("ShaderNodeNewGeometry")
    e = nt.nodes.new("ShaderNodeBsdfDiffuse"); e.inputs["Color"].default_value = hexc("#141018"); tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    nt.links.new(g.outputs["Backfacing"], mx.inputs[0]); nt.links.new(e.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0])
    return m


def add_hull(obj, thick):
    """inverted-hull ink outline: a copy pushed out along the normals with flipped faces; faces toward the camera are see-through"""
    me = obj.data.copy(); bm = bmesh.new(); bm.from_mesh(me)
    bm.normal_update()
    for v in bm.verts: v.co += v.normal * thick
    bmesh.ops.reverse_faces(bm, faces=bm.faces[:]); bm.to_mesh(me); bm.free()
    me.materials.clear(); me.materials.append(outline_mat())
    h = link(bpy.data.objects.new(obj.name + "_ink", me)); h.parent = obj.parent; h.location = obj.location.copy(); h.rotation_euler = obj.rotation_euler.copy()
    h.visible_shadow = False
    for p in me.polygons: p.use_smooth = True
    return h


# ============================================================================== body
def capsule(name, S, mat):
    R, D, H = S["R"], S["D"], S["H"]
    pts = C2.profile(R, H); L = C2.arclen(pts); Lt = L[-1]
    N = 128
    # equal-arc-length angles on the unit ellipse (sin p, -D cos p), p in [-pi, pi], u = 0.5 at the front (p = 0)
    fine = [(-math.pi + 2 * math.pi * i / 4000) for i in range(4001)]
    acc = [0.0]
    for p0, p1 in zip(fine, fine[1:]):
        acc.append(acc[-1] + math.hypot(math.sin(p1) - math.sin(p0), D * (math.cos(p1) - math.cos(p0))))
    Ct = acc[-1]; phis = []; j = 0
    for i in range(N + 1):
        target = Ct * i / N
        while j < 4000 and acc[j + 1] < target: j += 1
        t = 0 if acc[j + 1] == acc[j] else (target - acc[j]) / (acc[j + 1] - acc[j]); phis.append(fine[j] + (fine[min(j + 1, 4000)] - fine[j]) * t)
    verts = []; uvs = []
    for k, (r, z) in enumerate(pts):
        for i in range(N + 1):
            p = phis[i]; verts.append((r * math.sin(p), -r * D * math.cos(p), z)); uvs.append((i / N, 1 - L[k] / Lt))
    faces = []
    for k in range(len(pts) - 1):
        for i in range(N):
            a = k * (N + 1) + i; faces.append((a, a + 1, a + N + 2, a + N + 1))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        poly.use_smooth = True
        for li in poly.loop_indices: uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    # weld the seam/pole duplicates for smooth normals but keep UVs (split normals by UV seam are fine here)
    me.materials.append(mat)
    o = link(bpy.data.objects.new(name, me))
    return o


# ============================================================================== head card
def grid_card(name, w, h, nx, ny, mat, height_img=None, strength=0.0):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=nx, y_subdivisions=ny, size=1.0)
    o = bpy.context.active_object; o.name = name
    o.scale = (w, h, 1); bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    if height_img:
        tx = bpy.data.textures.new(name + "_h", "IMAGE"); tx.image = img(height_img, noncolor=True); tx.extension = "EXTEND"
        md = o.modifiers.new("inflate", "DISPLACE"); md.texture = tx; md.texture_coords = "UV"; md.mid_level = 0.0; md.strength = strength
    for p in o.data.polygons: p.use_smooth = True
    o.rotation_euler = (math.radians(90), 0, 0)
    return o


# ============================================================================== props
def topknot(name, mat_black, mat_band):
    bpy.ops.mesh.primitive_cube_add(size=1.0); o = bpy.context.active_object; o.name = name
    o.scale = (0.075, 0.055, 0.085); bpy.ops.object.transform_apply(scale=True)
    b = o.modifiers.new("bev", "BEVEL"); b.width = 0.012; b.segments = 4
    o.data.materials.append(mat_black)
    for p in o.data.polygons: p.use_smooth = True
    bpy.ops.mesh.primitive_cube_add(size=1.0); band = bpy.context.active_object; band.name = name + "_band"
    band.scale = (0.081, 0.061, 0.014); bpy.ops.object.transform_apply(scale=True)
    bb = band.modifiers.new("bev", "BEVEL"); bb.width = 0.004; bb.segments = 3
    band.data.materials.append(mat_band); band.parent = o; band.location = (0, 0, 0.012)
    # the tuft: a short curled lock leaning back over the crown
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.026, depth=0.06); tf = bpy.context.active_object; tf.name = name + "_tuft"
    tf.data.materials.append(mat_black); tf.parent = o; tf.location = (0, 0.012, 0.055); tf.rotation_euler = (math.radians(-35), 0, 0)
    bt = tf.modifiers.new("bev", "BEVEL"); bt.width = 0.01; bt.segments = 4
    for p in tf.data.polygons: p.use_smooth = True
    return o


def lathe(name, prof, mat, n=96):
    """surface of revolution around Z from (r, z) profile"""
    verts = []; faces = []
    for (r, z) in prof:
        for i in range(n): a = 2 * math.pi * i / n; verts.append((r * math.cos(a), r * math.sin(a), z))
    for k in range(len(prof) - 1):
        for i in range(n): a = k * n + i; b = k * n + (i + 1) % n; faces.append((a, b, b + n, a + n))
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    for p in me.polygons: p.use_smooth = True
    me.materials.append(mat); return link(bpy.data.objects.new(name, me))


def hat_jingasa(name, W):
    lac = principled("lacquer_black", "#16141c", rough=0.28, coat=0.8, coat_rough=0.06)
    gold = principled("gold_mon", "#f2b030", rough=0.25, metal=0.9)
    R = W * 0.62
    prof = [(0.0, 0.135), (R * 0.12, 0.13), (R * 0.35, 0.10), (R * 0.65, 0.055), (R * 0.9, 0.018), (R, 0.0), (R * 1.0, -0.008), (R * 0.97, -0.006), (R * 0.6, 0.035), (R * 0.2, 0.08), (0.0, 0.09)]
    o = lathe(name, prof, lac)
    s = o.modifiers.new("sub", "SUBSURF"); s.levels = 1; s.render_levels = 2
    # front crest: a small gold disc lying on the slope, with three black dots (mitsudomoe-like mon)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.032, depth=0.006); d = bpy.context.active_object; d.name = name + "_mon"
    d.data.materials.append(gold); d.parent = o
    sl = math.atan2(0.10 - 0.055, R * 0.65 - R * 0.35)
    rr = R * 0.45; d.location = (0, -rr, 0.087); d.rotation_euler = (sl, 0, 0)
    for k in range(3):
        a = -math.pi / 2 + k * 2 * math.pi / 3
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.009, depth=0.004); dt = bpy.context.active_object
        dt.data.materials.append(lac); dt.parent = d; dt.location = (math.cos(a) * 0.013, math.sin(a) * 0.013, 0.003)
    return o


def hat_kasa(name, W):
    straw = principled("straw", "#d8b064", rough=0.75)
    nt = straw.node_tree; b = nt.nodes["Principled BSDF"]
    # radial straw weave: wave texture in object space by angle + rings
    tc = nt.nodes.new("ShaderNodeTexCoord"); gr = nt.nodes.new("ShaderNodeTexGradient"); gr.gradient_type = "RADIAL"
    mp = nt.nodes.new("ShaderNodeMath"); mp.operation = "MULTIPLY"; mp.inputs[1].default_value = 90
    sn = nt.nodes.new("ShaderNodeMath"); sn.operation = "SINE"
    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.color_ramp.elements[0].color = hexc("#a87a34"); ramp.color_ramp.elements[1].color = hexc("#ecc878")
    nt.links.new(tc.outputs["Object"], gr.inputs[0]); nt.links.new(gr.outputs[0], mp.inputs[0]); nt.links.new(mp.outputs[0], sn.inputs[0]); nt.links.new(sn.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    R = W * 0.78
    prof = [(0.0, 0.26), (R * 0.1, 0.235), (R * 0.5, 0.12), (R, 0.0), (R * 0.98, -0.008), (R * 0.5, 0.105), (0.0, 0.2)]
    o = lathe(name, prof, straw); return o


def hat_kabuto(name, W):
    lac = principled("lacquer_black", "#16141c", rough=0.28, coat=0.8, coat_rough=0.06)
    gold = principled("gold_crest", "#f2b030", rough=0.22, metal=0.95)
    R = W * 0.5
    bowl = [(0.0, 0.19), (R * 0.3, 0.18), (R * 0.65, 0.14), (R * 0.9, 0.07), (R * 0.98, 0.0), (R * 0.9, -0.004), (0, -0.004)]
    o = lathe(name, bowl, lac)
    shk = [(R * 0.95, 0.02), (R * 1.15, -0.06), (R * 1.32, -0.12), (R * 1.3, -0.13), (R * 0.93, 0.0)]   # neck guard (shikoro) flaring out
    sh = lathe(name + "_shikoro", shk, lac); sh.parent = o
    # crescent crest (maedate): a flat gold crescent standing on the brow
    cres = []
    for t in [i / 40 for i in range(41)]:
        a = math.pi * (0.1 + 0.8 * t); cres.append((math.cos(a) * 0.2, 0.22 + math.sin(a) * 0.17 - 0.17))
    inner = [(x * 0.82, 0.22 + (y - 0.22) * 0.55 + 0.035) for x, y in cres[::-1]]
    bm = bmesh.new(); vs = [bm.verts.new((x, 0, y)) for x, y in cres + inner]; bm.faces.new(vs)
    me = bpy.data.meshes.new(name + "_crest"); bm.to_mesh(me); bm.free(); me.materials.append(gold)
    cr = link(bpy.data.objects.new(name + "_crest", me)); cr.parent = o; cr.location = (0, -R * 0.75, 0.0)
    so = cr.modifiers.new("sol", "SOLIDIFY"); so.thickness = 0.008
    return o


# ============================================================================== limbs
def stick(name, pts, radius, mat):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 6; cu.use_fill_caps = True
    sp = cu.splines.new("BEZIER"); sp.bezier_points.add(len(pts) - 1)
    for bp, p in zip(sp.bezier_points, pts): bp.co = p; bp.handle_left_type = bp.handle_right_type = "AUTO"
    cu.materials.append(mat); o = link(bpy.data.objects.new(name, cu)); return o


def ball(name, loc, r, mat, sq=1.0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=r, location=loc); o = bpy.context.active_object; o.name = name
    o.scale = (1, 1, sq); o.data.materials.append(mat)
    for p in o.data.polygons: p.use_smooth = True
    return o


# ============================================================================== character
PARTS = {}


def empty(name, parent, loc, size=0.02):
    e = link(bpy.data.objects.new(name, None)); e.empty_display_size = size; e.parent = parent; e.location = loc; return e


def hose(name, parent, pts, radius, mat):
    """smooth rubber-hose limb: an order-3 NURBS through hook empties (one per control point). Every control point sits at
    the origin and is fully driven by its empty, so animating the empties bends the limb smoothly with no handle maths."""
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = radius; cu.bevel_resolution = 6; cu.use_fill_caps = True
    cu.resolution_u = 24
    sp = cu.splines.new("NURBS"); sp.points.add(len(pts) - 1); sp.order_u = 3; sp.use_endpoint_u = True
    for q in sp.points: q.co = (0, 0, 0, 1)
    cu.materials.append(mat); o = link(bpy.data.objects.new(name, cu)); o.parent = parent
    hooks = []
    for k, p in enumerate(pts):
        e = empty(f"{name}_h{k}", parent, p); hooks.append(e)
        m = o.modifiers.new(f"hook{k}", "HOOK"); m.object = e; m.vertex_indices_set([k])
    return o, hooks


def character(name, at=(0, 0, 0), expr="calm", rz=0.0, seat=None, scale=1.0):
    S = C2.CAST[name]; M = META[name]
    root = link(bpy.data.objects.new(name, None)); root.location = at; root.rotation_euler = (0, 0, rz); root.scale = (scale,) * 3
    legs = S["legs"] if seat is None else seat; R, D, H = S["R"], S["D"], S["H"]
    torso = empty(name + "_torso", root, (0, 0, legs))
    body_mat = principled(name + "_body", image=M["body"], rough=0.4, coat=0.4, coat_rough=0.2, spec=0.5)
    body = capsule(name + "_body", S, body_mat); body.parent = torso; body.location = (0, 0, 0); add_hull(body, 0.0045)
    limb = bpy.data.materials.get("limb_black") or principled("limb_black", "#1b1920", rough=0.32, coat=0.4, coat_rough=0.1)
    # head group pivots at the neck (top of the body, just in front)
    W, Hh = S["head"]; hd = M["head"]
    hy = -R * D - 0.02; hz = H + Hh * 0.5 - Hh * float(arg('--overlap', '0.10'))
    neck = empty(name + "_neck", torso, (0, hy, H - 0.02))
    def nl(x, y, z): return (x, y - hy, z - (H - 0.02))
    head_mat = principled(name + "_head", image=hd["png"], rough=0.55, spec=0.22, coat=0.0, alpha_from_image=True)
    cw, ch = hd["w"], hd["hgt"]; ccx = hd["x0"] + cw / 2; ccy = hd["y0"] + ch / 2
    head = grid_card(name + "_head", cw, ch, 160, 160, head_mat, hd["h"], 0.07); head.parent = neck; head.location = nl(ccx, hy, hz - ccy)
    faces = {}
    for e, png in M["faces"].items():
        fm = principled(f"{name}_face_{e}", image=png, rough=0.45, spec=0.3, alpha_from_image=True)
        f = grid_card(f"{name}_face_{e}", cw, ch, 160, 160, fm, hd["h"], 0.07); f.parent = neck
        f.location = nl(ccx, hy - 0.0025, hz - ccy); f.visible_shadow = False
        f.hide_render = (e != expr); f.hide_viewport = (e != expr); faces[e] = f
    top_z = hz + Hh / 2
    if S.get("hair") == "topknot" and not S.get("hat"):
        tk = topknot(name + "_topknot", limb, bpy.data.materials.get("silver_band") or principled("silver_band", "#c8c8d0", rough=0.3, metal=0.8)); tk.parent = neck
        tk.location = nl(0, hy + 0.005, top_z - 0.01)
    if S.get("hair") == "bun":
        b = ball(name + "_bun", (0, 0, 0), 0.06, limb); b.parent = neck; b.location = nl(0, hy + 0.04, top_z + 0.02)
    hat = None
    if S.get("hat") == "jingasa": hat = hat_jingasa(name + "_hat", W); hat.location = nl(0, hy + 0.03, top_z - 0.11); hat.rotation_euler = (math.radians(-10), 0, 0)
    if S.get("hat") == "kasa": hat = hat_kasa(name + "_hat", W); hat.location = nl(0, hy + 0.02, top_z - 0.08); hat.rotation_euler = (math.radians(-6), 0, 0)
    if S.get("hat") == "kabuto": hat = hat_kabuto(name + "_hat", W); hat.location = nl(0, hy + 0.03, top_z - 0.13)
    if hat: hat.parent = neck
    zs = H - 0.13; fy = -R * D * 0.2
    arms, legs_ = {}, {}
    for sx in (-1, 1):
        sh = (sx * R * 0.92, fy, zs); el = (sx * (R + 0.15), fy - 0.03, zs - 0.20); hd_ = (sx * (R + 0.07), fy - 0.07, zs - 0.40)
        a, ah = hose(f"{name}_arm{sx}", torso, [sh, el, hd_], 0.024, limb)
        h = ball(f"{name}_hand{sx}", (0, 0, 0), 0.042, limb); h.parent = ah[-1]; h.location = (0, 0, 0)
        arms[sx] = dict(curve=a, hooks=ah, rest=[sh, el, hd_])
        if seat is None:
            hip = (sx * 0.065, 0.0, legs + 0.06); kn = (sx * 0.085, -0.02, legs * 0.5); ft = (sx * 0.08, -0.01, 0.03)
        else:   # seated: thighs forward over the seat edge, shins down to the ground
            hip = (sx * 0.065, 0.0, legs + 0.05); kn = (sx * 0.08, -0.30, legs + 0.06); ft = (sx * 0.085, -0.27, 0.03)
        l, lh = hose(f"{name}_leg{sx}", root, [hip, kn, ft], 0.025, limb)
        f_ = ball(f"{name}_foot{sx}", (0, 0, 0), 0.035, limb, 0.6); f_.parent = lh[-1]; f_.location = (sx * 0.005, -0.025, -0.008)
        legs_[sx] = dict(curve=l, hooks=lh, rest=[hip, kn, ft])
    PARTS[name] = dict(root=root, torso=torso, neck=neck, faces=faces, arms=arms, legs=legs_, S=S, legs_h=legs, seat=seat, R=R, D=D, H=H, zs=zs, fy=fy, expr=expr)
    return root


# ============================================================================== stage
def stage():
    # ground: packed earth, warm brown with grit and bumps
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0)); g = bpy.context.active_object; g.name = "ground"
    m = bpy.data.materials.new("earth"); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    n1 = nt.nodes.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 3.0; n1.inputs["Detail"].default_value = 8
    n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 60.0; n2.inputs["Detail"].default_value = 4
    r = nt.nodes.new("ShaderNodeValToRGB"); r.color_ramp.elements[0].color = hexc("#4a3426"); r.color_ramp.elements[1].color = hexc("#7a5a40")
    mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs["Factor"].default_value = 0.35
    nt.links.new(n1.outputs["Fac"], r.inputs[0]); nt.links.new(r.outputs[0], mx.inputs["A"]); nt.links.new(n2.outputs["Color"], mx.inputs["B"])
    nt.links.new(mx.outputs["Result"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.92
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.35; nt.links.new(n2.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs[0], b.inputs["Normal"])
    g.data.materials.append(m)
    # dark hill silhouettes far behind (catch only moonlight)
    hm = principled("hill", "#1c2430", rough=0.95)
    for i, (x, y, s) in enumerate(((-6, 18, 9), (7, 22, 11), (0, 30, 14))):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1, location=(x, y, -s * 0.55)); h = bpy.context.active_object; h.scale = (s * 1.6, s, s); h.data.materials.append(hm)
        for p in h.data.polygons: p.use_smooth = True
    # world: night sky gradient (zenith deep blue -> horizon dusky blue)
    w = bpy.data.worlds.new("night"); sc.world = w; w.use_nodes = True; wn = w.node_tree; bg = wn.nodes["Background"]
    tc = wn.nodes.new("ShaderNodeTexCoord"); sep = wn.nodes.new("ShaderNodeSeparateXYZ"); rr = wn.nodes.new("ShaderNodeValToRGB")
    rr.color_ramp.elements[0].color = hexc("#3a4a6e"); rr.color_ramp.elements[1].position = 0.5; rr.color_ramp.elements[1].color = hexc("#121a30")
    wn.links.new(tc.outputs["Generated"], sep.inputs[0]); wn.links.new(sep.outputs["Z"], rr.inputs[0]); wn.links.new(rr.outputs[0], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = float(arg("--sky", "0.35"))
    # the ONE source: the campfire (warm point light + visible flame + stones)
    fx, fy = [float(v) for v in arg("--fire", "-0.9,-1.0").split(",")]
    L = bpy.data.lights.new("fire", "POINT"); L.energy = float(arg("--fireW", "220")); L.color = (1.0, 0.66, 0.40); L.shadow_soft_size = 0.14
    fo = link(bpy.data.objects.new("fire", L)); fo.location = (fx, fy, 0.32)
    fl = principled("flame", "#ff9a3a", emit="#ff8a2a", estr=18.0); fl.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 0, 0, 1)
    for i, (dx, dy, h, r) in enumerate(((0, 0, 0.42, 0.11), (0.07, 0.03, 0.3, 0.07), (-0.07, -0.02, 0.32, 0.07))):
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=r, radius2=0.0, depth=h, location=(fx + dx, fy + dy, h / 2 + 0.04)); c = bpy.context.active_object
        c.data.materials.append(fl); c.visible_shadow = False
    st = principled("stone", "#6a6460", rough=0.8)
    for k in range(9):
        a = 2 * math.pi * k / 9; s_ = ball(f"stone{k}", (fx + math.cos(a) * 0.26, fy + math.sin(a) * 0.26, 0.04), 0.07, st, 0.7)
    # faint moon from behind-left: the blue rim his characters carry
    ml = bpy.data.lights.new("moon", "SUN"); ml.energy = float(arg("--moon", "0.9")); ml.color = (0.55, 0.65, 1.0); ml.angle = math.radians(2)
    mo = link(bpy.data.objects.new("moon", ml)); mo.rotation_euler = Vector((-0.55, -0.75, -0.45)).to_track_quat("-Z", "Y").to_euler()


def camera(kind, target):
    cd = bpy.data.cameras.new("cam"); co = link(bpy.data.objects.new("cam", cd)); sc.camera = co
    if kind == "close":
        cd.lens = 50; co.location = (target[0] + 0.05, -2.7, 1.15)
        aim = Vector((target[0], 0, 1.2))
    else:
        cd.lens = 32; co.location = (0.0, -6.2, 1.15); aim = Vector((0, 0, 0.75))
    d = aim - co.location; co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cd.dof.use_dof = True; cd.dof.focus_distance = (aim - co.location).length; cd.dof.aperture_fstop = float(arg("--fstop", "2.8"))


# ============================================================================== main
if __name__ == "__main__":
    for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
    stage()
    names = arg("--chars", "taro").split(",")
    expr = arg("--expr", "calm")
    shot = arg("--shot", "close")
    xs = [0.0] if len(names) == 1 else [(-1.8 + 3.6 * i / (len(names) - 1)) for i in range(len(names))]
    if shot == "anim":   # animation test: taro waves, kenji talks, goro walks in from the right and plants his hands on his hips
        import anim2 as A
        names = ["taro", "kenji", "goro"]; xs = [-0.95, 0.0, 2.4]
        for nm, x in zip(names, xs): character(nm, (x, 0, 0), {"taro": "calm", "kenji": "neutral", "goro": "neutral"}[nm])
        F1 = int(arg("--frames", "120"))
        A.animate("taro", PARTS["taro"], [(18, 78, "wave", {"side": -1, "speed": 2.0}), (70, 120, "expr", {"to": "happy"}), (84, 120, "look", {"side": 1, "turn": 0, "tilt": 6})], 1, F1)
        A.animate("kenji", PARTS["kenji"], [(8, 92, "talk", {"side": 1}), (96, 120, "look", {"side": 1, "turn": 0, "tilt": -5})], 1, F1)
        A.animate("goro", PARTS["goro"], [(1, 66, "walk", {"x0": 2.4, "x1": 0.95, "ease": 0.2}), (66, 120, "hips", {}), (72, 120, "expr", {"to": "happy"})], 1, F1)
        sc.frame_start, sc.frame_end = 1, F1; sc.render.fps = 24
        cd = bpy.data.cameras.new("cam"); co = link(bpy.data.objects.new("cam", cd)); sc.camera = co; cd.lens = 35
        co.location = (0.1, -4.3, 1.05); aim = Vector((0.1, 0, 0.85)); co.rotation_euler = (aim - co.location).to_track_quat("-Z", "Y").to_euler()
    else:
        for nm, x in zip(names, xs): character(nm, (x, 0, 0), expr)
        camera(shot, (xs[0], 0, 0))
    res = [int(v) for v in arg("--res", "540,960").split(",")]
    sc.render.engine = "CYCLES"; sc.cycles.device = "GPU"; sc.cycles.samples = int(arg("--samples", "128")); sc.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for t in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = t; prefs.get_devices()
            if any(d.type == t for d in prefs.devices):
                for d in prefs.devices: d.use = True
                break
        except Exception: pass
    sc.render.resolution_x, sc.render.resolution_y = res; sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = arg("--view", "Standard"); sc.view_settings.exposure = float(arg("--exposure", "0.0"))
    sc.render.filepath = os.path.abspath(arg("--out", os.path.join(HERE, "..", "render", "kit2_test.png")))
    if "--blend" in argv: bpy.ops.wm.save_as_mainfile(filepath=sc.render.filepath.replace(".png", ".blend"))
    if "--norender" in argv:
        dg = bpy.context.evaluated_depsgraph_get()
        for f in (1, 30, 60, 90):
            sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
            for n in ("goro_hand1", "goro_foot-1", "goro_foot1", "taro_hand-1", "goro"):
                o = bpy.data.objects[n]; print(f, n, tuple(round(v, 3) for v in o.matrix_world.translation), o.hide_render if n.endswith("_face_happy") else "")
            print(f, "goro happy face hidden:", bpy.data.objects["goro_face_happy"].hide_render)
        raise SystemExit
    if shot == "anim":
        sc.render.filepath = sc.render.filepath.replace(".png", "") + "/f_"
        bpy.ops.render.render(animation=True)
    else:
        bpy.ops.render.render(write_still=True)
    print("wrote", sc.render.filepath)
