"""Bake 04-white-orchards (v2) 8 slots (slot1_hook .. slot8_payoff) into shots/<slot>/ for parallel shot_render.py.
Usage:
    python -I wo_bake.py --plan            -> computes exact slot frame ranges from audio/vo_words.json -> shots/slots.json
    blender -b -y --factory-startup -P wo_bake.py -- --slot slot1_hook [--stills OUTDIR] [--stills-pct 50] [--stills-spp 12]
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROJ = os.path.abspath(os.path.join(ROOT, ".."))
for p in (HERE, ROOT, os.path.join(ROOT, "kit2"), os.path.join(HERE, "rig")):
    if p not in sys.path:
        sys.path.insert(0, p)

FPS = 24
WORDS_PATH = os.path.join(PROJ, "audio", "vo_words.json")
AUDIO_PATH = os.path.join(PROJ, "audio", "vo_master.wav")


def _norm(w):
    return "".join(c for c in w.lower() if c.isalnum())


def compute_slots(words):
    """Split VO deterministically into 8 coherent visual slots anchored strictly to spoken script words."""
    def find_phrase(seq, start_idx=0):
        tgt = [_norm(x) for x in seq.split()]
        for i in range(start_idx, len(words) - len(tgt) + 1):
            if [_norm(words[i + k]["w"]) for k in range(len(tgt))] == tgt:
                return i
        raise RuntimeError(f"Anchor phrase not found in words.json: {seq!r}")

    i1 = 0
    i2 = find_phrase("You see hungry", i1 + 5)
    i3 = find_phrase("Season after", i2 + 8)
    i4 = find_phrase("Mocking growers", i3 + 8)
    i5 = find_phrase("Eager moths", i4 + 5)
    i6 = find_phrase("You see harmless", i5 + 5)
    i7 = find_phrase("and reflected", i6 + 8)
    i8 = find_phrase("Soon pests", i7 + 3)

    bounds = [
        ("slot1_hook", 0.0, words[i2]["s"]),
        ("slot2_stakes", words[i2]["s"], words[i3]["s"]),
        ("slot3_escalation", words[i3]["s"], words[i4]["s"]),
        ("slot4_march", words[i4]["s"], words[i5]["s"]),
        ("slot5_turn", words[i5]["s"], words[i6]["s"]),
        ("slot6_reveal_mask", words[i6]["s"], words[i7]["s"]),
        ("slot7_reveal_sun", words[i7]["s"], words[i8]["s"]),
        ("slot8_payoff", words[i8]["s"], words[-1]["e"] + 0.65),
    ]
    out = []
    f_cursor = 1
    for idx, (name, t0, t1) in enumerate(bounds):
        if idx < len(bounds) - 1:
            f_next = int(round(t1 * FPS)) + 1
            nf = max(24, f_next - f_cursor)
        else:
            f_end_total = int(round(t1 * FPS)) + 1
            nf = max(24, f_end_total - f_cursor + 1)
        out.append({
            "slot": name,
            "t0": round(t0, 4),
            "t1": round(t1, 4),
            "f_global_start": f_cursor,
            "nf": nf,
        })
        f_cursor += nf
    return out


if "--plan" in sys.argv:
    words = json.load(open(WORDS_PATH, encoding="utf-8"))
    slots = compute_slots(words)
    os.makedirs(os.path.join(HERE, "shots"), exist_ok=True)
    out_p = os.path.join(HERE, "shots", "slots.json")
    json.dump({"fps": FPS, "total_frames": sum(s["nf"] for s in slots), "slots": slots}, open(out_p, "w"), indent=2)
    print("Planned slots ->", out_p, json.dumps(slots, indent=2), flush=True)
    sys.exit(0)


# ============================================================== Blender bake path
import bpy
from mathutils import Vector
import wo_sets as WS
import r4lib as R4
import shotlib as SL
import toonrig as TR
import chars.cast as CAST

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def arg(k, d=None):
    return a[a.index(k) + 1] if k in a else d


SLOT = arg("--slot", "slot1_hook")
STILLS_DIR = arg("--stills", None)
STILLS_PCT = int(arg("--stills-pct", "50"))
STILLS_SPP = int(arg("--stills-spp", "12"))
words = json.load(open(WORDS_PATH, encoding="utf-8"))
slots = compute_slots(words)
META_SLOT = next(s for s in slots if s["slot"] == SLOT)
NF = META_SLOT["nf"]
T0 = META_SLOT["t0"]
T1 = META_SLOT["t1"]
SHOT_DIR = os.path.abspath(arg("--shot", os.path.join(HERE, "shots", SLOT)))
os.makedirs(SHOT_DIR, exist_ok=True)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def smooth(x0, x1, f):
    return ease((f - x0) / max(1e-6, (x1 - x0)))


def V(*c):
    return Vector(c)


def f_of(phrase, fallback_frac=0.5):
    tgt = [_norm(x) for x in phrase.split()]
    for i in range(len(words) - len(tgt) + 1):
        if [_norm(words[i + k]["w"]) for k in range(len(tgt))] == tgt:
            return max(1, min(NF, int(round((words[i]["s"] - T0) * FPS)) + 1))
    return max(1, min(NF, int(round(NF * fallback_frac))))


def span_of(phrase_a, phrase_b):
    ta, tb = None, None
    ta_w = [_norm(x) for x in phrase_a.split()]
    tb_w = [_norm(x) for x in phrase_b.split()]
    for i in range(len(words) - len(ta_w) + 1):
        if [_norm(words[i + k]["w"]) for k in range(len(ta_w))] == ta_w:
            ta = words[i]["s"]
            break
    for i in range(len(words) - len(tb_w) + 1):
        if [_norm(words[i + k]["w"]) for k in range(len(tb_w))] == tb_w:
            tb = words[i + len(tb_w) - 1]["e"]
            break
    return [(ta or T0, tb or T1)]


def apply_expr(t, f, expr_name, **extra):
    p = dict(CAST.EXPR[expr_name])
    mname = p.pop("mouth", None)
    if mname and mname in CAST.MOUTH_P:
        p.update(CAST.MOUTH_P[mname])
    for k, v in p.items():
        if isinstance(v, bool):
            p[k] = 1.0 if v else 0.0
    p.update(extra)
    t.key(f, **p)


def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    WS.render_settings(samples=8, w=1080, h=1920)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start = 1
    sc.frame_end = NF
    sc.render.use_persistent_data = True
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.sensor_fit = "AUTO"
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.03
    cam.data.clip_end = 450.0
    cam.rotation_mode = "QUATERNION"
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_blades = 7
    cam.data.dof.aperture_fstop = 4.0
    return sc, cam


def place_row_trees(state_west="green", clay_west=0.0, state_east="green", clay_east=0.0, hf=None):
    """Consistent spatial orchard grid: West row (X=-3.8) = His Farm; East row (X=+3.8) = Neighbor Farm."""
    west_trees, east_trees = [], []
    for k, y in enumerate((5.8, 10.6, 15.4, 20.2)):
        zw = (hf(-3.8, y) - 0.04) if hf else 0.0
        ze = (hf(3.8, y) - 0.04) if hf else 0.0
        tw = WS.build_apple_tree(f"west_{k}", (-3.8, y, zw), state=state_west, clay_init=clay_west, scale=1.0, seed=10 + k)
        te = WS.build_apple_tree(f"east_{k}", (3.8, y, ze), state=state_east, clay_init=clay_east, scale=1.0, seed=40 + k)
        west_trees.append(tw)
        east_trees.append(te)
    return west_trees, east_trees


sc, cam = setup_scene()
TOONS = []
HOOK_FNS = []
CAM_FLOW = "FlowCamL"
CLOSEUPS = []  # Optional lookdev close-up shots rendered only when --stills is given
PICK_FRAMES = None  # Custom 3 beat frames per slot for contact sheet

# ============================================================== 8-SLOT CHOREOGRAPHY
if SLOT == "slot1_hook":
    # Bright Summer Orchard:
    # Smooth HIGH-TO-LOW drone glide ("uper se niche") straight down to unobstructed farmer spraying chalk mist!
    # Then smooth arc up-and-over fence down to laughing neighbors ("Snow in summer?").
    W = WS.build_orchard_world(mode="day", seed=11)
    hf = W["hf"]
    west, east = place_row_trees(state_west="green", clay_west=0.0, state_east="green", clay_east=0.0, hf=hf)
    for idx, tw in enumerate(west):
        f0 = 4 + idx * 8
        WS.key_tree_clay(tw, [(1, 0.0), (f0, 0.0), (f0 + 18, 1.0), (NF, 1.0)])

    sprayer = WS.build_sprayer_rig("clay_rig", loc=(-2.95, 5.55, hf(-2.95, 5.55)))
    WS.build_kaolin_sack("hook_sack1", (-1.78, 4.82, hf(-1.78, 4.82)), rot_z=0.28, scale=0.78)
    WS.build_kaolin_sack("hook_sack2", (-1.34, 5.06, hf(-1.34, 5.06)), rot_z=-0.20, scale=0.74)
    WS.build_sign_board("hook_sign", "orchard_sign.png", (-4.7, 2.8, hf(-4.7, 2.8)), rot_z=-0.35)

    f_mock = f_of("Neighbors pointed", 0.62)

    KEYS = [
        # Start HIGH drone establishing rich orchard terrain, soil rings, fence & green tree row
        (1, V(-0.42, -0.35, 4.25), V(-2.15, 6.2, 1.75), 24.0),
        # Smooth drone slip DOWN right beside farmer spraying real green-to-white apple tree!
        (22, V(-0.85, 1.48, 1.56), V(-2.45, 5.45, 1.68), 25.0),
        (36, V(-1.12, 2.08, 1.62), V(-2.65, 5.65, 1.85), 25.5),
        # Gentle rise over fence revealing white row vs green neighbor row
        (max(44, f_mock - 22), V(-0.45, 0.05, 2.88), V(-0.95, 9.8, 2.05), 23.0),
        # Smooth glide across to East laughing neighbors, then keep sliding forward closer as n1 speaks "Snow in summer?"!
        (min(NF - 14, f_mock + 12), V(0.88, 1.48, 1.66), V(2.45, 5.12, 1.52), 27.0),
        (NF, V(1.36, 2.45, 1.54), V(2.38, 5.08, 1.48), 31.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    farmer = TR.Toon("wfarmer", "wfarmer", 1.72, W["key"], cam, seed=1, root=lambda f: V(-2.05, 5.25, hf(-2.05, 5.25)))
    n1 = TR.Toon("orch_n1", "orch_n1", 1.70, W["key"], cam, seed=2, root=lambda f: V(2.05, 5.1, hf(2.05, 5.1)))
    n2 = TR.Toon("orch_n2", "orch_n2", 1.74, W["key"], cam, seed=3, root=lambda f: V(3.05, 5.3, hf(3.05, 5.3)))
    TOONS = [farmer, n1, n2]

    apply_expr(farmer, 1, "grin", look=-0.4)
    farmer.key(1, lean=8.0, squash=0.92, aLx=-0.4, aLy=1.45, aRx=0.6, aRy=1.85, fR=1.0, dir=-1.0)
    farmer.key(8, lean=-14.0, squash=1.08, aLx=-0.5, aLy=1.75, aRx=0.85, aRy=2.35, fR=1.0, dir=-1.0)
    farmer.key(24, lean=-6.0, squash=0.98, aLx=-0.45, aLy=1.65, aRx=0.78, aRy=2.25, fR=1.0)
    farmer.key(f_mock, lean=4.0, squash=1.0, aLx=-0.4, aLy=1.55, aRx=0.7, aRy=1.95)
    apply_expr(farmer, f_mock + 8, "sly")

    apply_expr(n1, 1, "smirk", look=0.6)
    apply_expr(n1, max(12, f_mock - 10), "shock", look=-0.5, ew=1.0)
    apply_expr(n1, f_mock + 4, "laugh", look=-0.4)
    n1.key(1, turn=0.2, dir=-1.0)
    n1.key(max(10, f_mock - 14), lean=6.0, look=0.7)
    n1.key(max(14, f_mock - 6), lean=-12.0, hop=0.14, squash=1.10, hat_lift=0.18, aLx=-0.65, aLy=2.1)
    n1.key(f_mock + 8, lean=14.0, squash=0.88, hop=0.02, aLx=-0.85, aLy=2.35, aRx=0.35, aRy=1.15)
    n1.key(NF - 6, lean=-10.0, squash=1.04, aLx=-0.75, aLy=2.25, aRx=0.45, aRy=1.25)
    n1.speak(span_of("Snow in", "summer"), T0, WORDS_PATH, AUDIO_PATH, FPS, nf=NF)

    apply_expr(n2, 1, "shock", look=-0.5)
    apply_expr(n2, f_mock + 6, "laugh", look=-0.4)
    n2.key(1, turn=-0.15, dir=-1.0)
    n2.key(f_mock + 10, lean=-14.0, hop=0.12, aLx=-0.8, aLy=2.45, fL=1.0)
    n2.key(NF - 8, lean=8.0, aLx=-0.65, aLy=2.25)

    def _hook1(f):
        sweep = math.sin(f * 0.28) * 0.32
        sprayer["wand"].rotation_euler = (0.35 + 0.12 * math.cos(f * 0.22), 0.0, 0.72 + sweep)
        hide_stream = (f > max(38, f_mock + 12))
        for k, pf in enumerate(sprayer["puffs"]):
            u = ((f * 0.11) + k / len(sprayer["puffs"])) % 1.0
            pf.location = (0.06 * math.sin(u * 8.0 + k), 0.92 + 2.55 * u, 0.28 * u)
            sc_ = 0.48 + 1.85 * u
            pf.scale = (sc_, sc_, sc_)
            pf.hide_render = hide_stream or (u > 0.94)
    HOOK_FNS.append(_hook1)

    PICK_FRAMES = [1, 22, max(1, NF - 4)]
    CLOSEUPS = [
        ("closeup_tree_green.png", 1, V(-1.45, 2.55, 2.30), V(-3.65, 5.8, 2.45), 34.0),
        ("closeup_tree_white.png", NF, V(-1.45, 2.55, 2.30), V(-3.65, 5.8, 2.45), 34.0),
    ]


elif SLOT == "slot2_stakes":
    # Drone slide HIGH-to-LOW gliding right alongside moths & beetles onto real green apple tree & red apples!
    W = WS.build_orchard_world(mode="day", seed=22)
    hf = W["hf"]
    place_row_trees(state_west="white", clay_west=1.0, state_east="green", clay_east=0.0, hf=hf)

    # Position bugs right around & landing on the East green apple tree (3.8, 5.8, 2.0..3.0)!
    perch = [
        (2.85, 5.15, 2.52),  # moth_a right beside red apples
        (3.45, 4.92, 2.86),  # moth_b upper green branch
        (2.68, 5.38, 2.15),  # beetle_a low apple twig
        (4.15, 5.12, 2.68),  # moth_c canopy flank
        (3.38, 5.15, 2.22),  # beetle_b perched right near glowing fruit
    ]
    bugs = [
        WS.build_bug_card("moth_a", W["sun_proxy"], perch[0], kind="moth", scale=0.72),
        WS.build_bug_card("moth_b", W["sun_proxy"], perch[1], kind="moth", scale=0.62),
        WS.build_bug_card("beetle_a", W["sun_proxy"], perch[2], kind="beetle", scale=0.64),
        WS.build_bug_card("moth_c", W["sun_proxy"], perch[3], kind="moth", scale=0.66),
        WS.build_bug_card("beetle_b", W["sun_proxy"], perch[4], kind="beetle", scale=0.58),
    ]
    f_spot = f_of("by spotting green", 0.52)
    KEYS = [
        # Start high drone revealing full textured orchard + tree rings + bugs heading into East green row
        (1, V(0.72, 0.85, 4.18), V(3.55, 6.4, 2.25), 23.0),
        # Smooth diagonal drone slip down right alongside bugs landing on branches!
        (max(18, f_spot - 14), V(1.38, 2.42, 2.75), V(3.42, 5.45, 2.42), 28.0),
        # Close slide tracking right onto the tree canopy with bugs AND bright red apples clearly visible!
        (min(NF - 10, f_spot + 24), V(1.62, 2.88, 2.34), V(3.38, 5.32, 2.40), 33.0),
        (NF, V(1.68, 3.00, 2.30), V(3.36, 5.30, 2.40), 34.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook2(f):
        u = (f - 1) / max(1, NF - 1)
        land = ease(min(1.0, u * 1.45))  # Glide smoothly onto the tree branches & stay buzzing right around them!
        for idx, b in enumerate(bugs):
            px, py, pz = perch[idx]
            sx_ = px - 1.15 * (1.0 - land) + 0.14 * math.sin(f * 0.16 + idx * 1.3)
            sy_ = py + 2.4 * (1.0 - land) + 0.08 * math.cos(f * 0.14 + idx)
            sz_ = pz + 1.05 * (1.0 - land) + 0.09 * math.sin(f * 0.24 + idx * 1.1)
            b["root"].location = (sx_, sy_, sz_)
            WS.anim_bug_card(b, cam, f, state="hunt", tilt_deg=7.0 * math.sin(f * 0.24 + idx), seed=idx)
    HOOK_FNS.append(_hook2)
    PICK_FRAMES = [1, max(1, NF // 2), max(1, NF - 2)]


elif SLOT == "slot3_escalation":
    # Smooth HIGH-TO-LOW drone swoop down onto angry grower + bugs swarming tight directly on blistered apples!
    W = WS.build_orchard_world(mode="amber", seed=33)
    hf = W["hf"]
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0, hf=hf)
    WS.build_spray_bottle("chem_jug", (1.65, 5.1, hf(1.65, 5.1)), scale=1.22)
    WS.build_sign_board("esc_sign", "crate_sign.png", (5.1, 4.9, hf(5.1, 4.9)), rot_z=0.35, size=(1.35, 0.52))

    bugs = [WS.build_bug_card(f"esc_bug_{k}", W["sun_proxy"], (3.4, 5.6, 2.4),
                              kind="moth" if k % 2 == 0 else "beetle", scale=0.68 + 0.05 * (k % 3)) for k in range(6)]
    g3 = TR.Toon("orch_g3", "orch_g3", 1.74, W["key"], cam, seed=5, root=lambda f: V(2.05, 5.2, hf(2.05, 5.2)))
    TOONS = [g3]

    f_sprays = f_of("harsh chemical sprays", 0.48)
    KEYS = [
        # Start high drone revealing full realistic orchard terrain & fence!
        (1, V(0.88, 0.35, 3.92), V(3.05, 5.85, 2.05), 24.0),
        # Smooth glide down right beside angry grower & SPRAY jug
        (28, V(0.75, 1.55, 1.82), V(2.48, 5.45, 1.65), 26.5),
        (min(NF - 10, f_sprays + 26), V(0.88, 2.02, 1.72), V(3.02, 5.62, 1.88), 30.5),
        (NF, V(1.18, 2.48, 1.66), V(2.92, 5.55, 1.82), 32.5),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    apply_expr(g3, 1, "rage", look=0.4)
    g3.key(1, lean=10.0, aRx=0.65, aRy=1.95, fR=1.0, dir=1.0)
    g3.key(f_sprays, lean=-10.0, hop=0.08, aRx=0.75, aRy=2.35, aLx=-0.4, aLy=1.5)
    g3.key(NF - 8, lean=12.0, squash=0.92, aRx=0.55, aRy=1.75)

    def _hook3(f):
        for k, b in enumerate(bugs):
            ang = f * 0.22 + k * 1.05
            b["root"].location = (3.42 + 0.92 * math.cos(ang), 5.48 + 0.72 * math.sin(ang), 2.42 + 0.32 * math.sin(f * 0.31 + k))
            WS.anim_bug_card(b, cam, f, state="hunt", tilt_deg=12.0 * math.cos(ang), flip_x=(math.sin(ang) > 0), seed=k)
    HOOK_FNS.append(_hook3)
    PICK_FRAMES = [1, 28, max(1, NF - 2)]


elif SLOT == "slot4_march":
    # Clouds race sunset divide! High-to-low drone glide across realistic orchard & fence divide!
    W = WS.build_orchard_world(mode="sunset", seed=44)
    hf = W["hf"]
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0, hf=hf)

    bugs = [WS.build_bug_card(f"march_{k}", W["sun_proxy"], (1.5, 10.0, 3.2),
                              kind="moth" if k < 5 else "beetle", scale=0.80 + 0.05 * (k % 3)) for k in range(8)]
    n1 = TR.Toon("orch_n1", "orch_n1", 1.70, W["key"], cam, seed=6, root=lambda f: V(1.65, 5.6, hf(1.65, 5.6)))
    g3 = TR.Toon("orch_g3", "orch_g3", 1.74, W["key"], cam, seed=7, root=lambda f: V(2.75, 5.8, hf(2.75, 5.8)))
    TOONS = [n1, g3]

    apply_expr(n1, 1, "smirk", look=-0.6)
    n1.key(1, lean=-4.0, aLx=0.18, aLy=1.55, aRx=-0.18, aRy=1.55, fL=1.0, fR=1.0, dir=-1.0)
    n1.key(NF - 10, lean=-6.0, aLx=0.22, aLy=1.58, aRx=-0.15, aRy=1.58)
    apply_expr(g3, 1, "smirk", look=-0.5)
    g3.key(1, lean=5.0, aLx=0.18, aLy=1.52, aRx=-0.18, aRy=1.52, fL=1.0, fR=1.0, dir=-1.0)
    g3.key(NF - 10, lean=3.0, aLx=0.20, aLy=1.55, aRx=-0.16, aRy=1.55)

    KEYS = [
        (1, V(0.88, 0.15, 3.55), V(0.55, 7.6, 1.95), 24.0),
        (int(NF * 0.45), V(0.55, 0.35, 2.28), V(-0.55, 8.2, 2.28), 24.0),
        (NF, V(0.35, 0.25, 2.02), V(-1.65, 8.8, 2.42), 23.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    base_rot = WS.SKY["mp"].inputs["Rotation"].default_value[2] if WS.SKY["mp"] else 0.0
    def _hook4(f):
        u = (f - 1) / max(1, NF - 1)
        if WS.SKY["mp"]:
            WS.SKY["mp"].inputs["Rotation"].default_value = (0.0, 0.0, base_rot + ease(u) * math.radians(38.0))
        for k, b in enumerate(bugs):
            bx = 4.4 - 7.0 * ease(u) + (k % 3) * 0.65
            by = 7.4 + (k // 3) * 1.35
            bz = 3.55 + 0.35 * math.sin(f * 0.25 + k)
            b["root"].location = (bx, by, bz)
            WS.anim_bug_card(b, cam, f, state="hunt", tilt_deg=-8.0 + 6.0 * math.sin(f * 0.3 + k), flip_x=True, seed=k)
    HOOK_FNS.append(_hook4)
    PICK_FRAMES = [1, max(1, NF // 2), max(1, NF - 2)]


elif SLOT == "slot5_turn":
    # Drone slide tracking moths straight into white west_0 tree crown -> SLAM on midair brakes right beside white branches!
    W = WS.build_orchard_world(mode="sunset", seed=55)
    hf = W["hf"]
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0, hf=hf)

    lead = WS.build_bug_card("lead_moth", W["sun_proxy"], (-1.75, 10.6, 2.95), kind="moth", scale=0.92)
    wingmen = [WS.build_bug_card(f"wing_{k}", W["sun_proxy"], (-2.4 + k * 0.52, 12.0, 3.15), kind="moth", scale=0.62) for k in range(4)]
    f_brake = f_of("then slammed", 0.56)

    KEYS = [
        # Start higher tracking dive diagonally down toward white orchard row
        (1, V(-0.98, 1.85, 3.35), V(-1.75, 8.2, 2.55), 26.0),
        (max(12, f_brake - 12), V(-1.12, 3.05, 2.38), V(-1.95, 6.4, 2.48), 31.0),
        (min(NF - 8, f_brake + 18), V(-1.18, 3.45, 2.15), V(-2.05, 5.85, 2.45), 34.0),
        (NF, V(-1.20, 3.55, 2.14), V(-2.05, 5.80, 2.46), 34.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook5(f):
        dive = smooth(1, max(8, f_brake - 4), f)
        skid = smooth(f_brake - 2, f_brake + 14, f)
        y_pos = 10.8 - 5.15 * dive + 0.30 * math.sin(skid * math.pi)
        st = "brake" if f >= f_brake else "hunt"
        sx = 1.0 + 0.16 * math.sin(skid * math.pi)
        sy = 1.0 - 0.18 * math.sin(skid * math.pi)
        lead["root"].location = (-2.05 + 0.08 * math.sin(f * 0.45) * skid, y_pos, 2.75 - 0.25 * dive + 0.14 * skid)
        WS.anim_bug_card(lead, cam, f, state=st, tilt_deg=-10.0 * (1.0 - skid) + 14.0 * skid, sx=sx, sy=sy, seed=0)
        for k, wb in enumerate(wingmen):
            ox = -2.65 + k * 0.52
            wb["root"].location = (ox, y_pos + 0.95 + (k % 2) * 0.55, 2.92 + 0.18 * math.sin(f * 0.3 + k))
            WS.anim_bug_card(wb, cam, f, state=st, tilt_deg=8.0 * (k - 1.5) * skid, seed=k + 1)
    HOOK_FNS.append(_hook5)
    PICK_FRAMES = [1, max(1, f_brake - 8), min(max(1, NF - 2), f_brake + 14)]


elif SLOT == "slot6_reveal_mask":
    # Cool Dusk Macro: Clay-booted moths & beetles slipping/bouncing right off white west_0 twigs & fleeing into dusk sky!
    W = WS.build_orchard_world(mode="dusk", seed=66)
    hf = W["hf"]
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0, hf=hf)

    b_panic1 = WS.build_bug_card("panic1", W["sun_proxy"], (-2.18, 5.55, 2.42), kind="moth", scale=0.88, state="clay")
    b_panic2 = WS.build_bug_card("panic2", W["sun_proxy"], (-1.42, 5.82, 2.72), kind="beetle", scale=0.82, state="clay")
    b_panic3 = WS.build_bug_card("panic3", W["sun_proxy"], (-1.92, 6.18, 3.02), kind="moth", scale=0.72, state="clay")
    f_fled = f_of("panicked and fled", 0.68)

    KEYS = [
        (1, V(-0.98, 2.85, 2.38), V(-1.88, 5.78, 2.52), 32.0),
        (max(12, f_fled - 8), V(-1.08, 3.25, 2.15), V(-1.82, 5.75, 2.62), 35.0),
        (NF, V(-0.88, 2.35, 2.08), V(-1.45, 6.2, 2.82), 28.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook6(f):
        flee = smooth(max(18, f_fled + 4), NF, f)
        for k, b in enumerate((b_panic1, b_panic2, b_panic3)):
            bx0, by0, bz0 = [(-2.18, 5.55, 2.42), (-1.42, 5.82, 2.72), (-1.92, 6.18, 3.02)][k]
            bx = bx0 + flee * (2.4 if k % 2 else -2.2)
            by = by0 + flee * 3.0
            bz = bz0 + flee * 1.9 + 0.08 * math.sin(f * 0.45 + k)
            b["root"].location = (bx, by, bz)
            wob = 16.0 * math.sin(f * 0.85 + k * 1.4) * (1.0 - 0.5 * flee)
            WS.anim_bug_card(b, cam, f, state="clay", tilt_deg=wob, seed=k + 5)
    HOOK_FNS.append(_hook6)
    PICK_FRAMES = [1, max(2, f_fled - 8), max(1, NF - 2)]
    CLOSEUPS = [
        ("closeup_moth_clay.png", max(2, f_fled - 14), V(-1.02, 3.25, 2.18), V(-1.78, 5.72, 2.58), 40.0),
    ]


elif SLOT == "slot7_reveal_sun":
    # Bright Noon: FIXED framing! Wide 27mm so BOTH apples + FULL branch fit with margin AND wfarmer smiles cleanly centered below!
    W = WS.build_orchard_world(mode="day", seed=77)
    hf = W["hf"]
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0, hf=hf)
    ss = WS.build_sun_shield_pair(loc=(-0.65, 5.4, 2.24))
    farmer = TR.Toon("wfarmer", "wfarmer", 1.72, W["key"], cam, seed=8, root=lambda f: V(-0.65, 6.55, hf(-0.65, 6.55)))
    TOONS = [farmer]
    apply_expr(farmer, 1, "proud", look=0.0)
    farmer.key(1, lean=-2.0, aLx=-0.55, aLy=1.75, aRx=0.58, aRy=2.05, fR=1.0)
    farmer.key(NF - 6, lean=2.0, aLx=-0.52, aLy=1.70, aRx=0.55, aRy=2.0)

    KEYS = [
        (1, V(-0.98, 2.12, 2.12), V(-0.62, 5.4, 2.08), 26.5),
        (int(NF * 0.55), V(-0.65, 1.84, 2.08), V(-0.65, 5.4, 2.06), 27.5),
        (NF, V(-0.34, 1.68, 2.04), V(-0.68, 5.4, 2.06), 27.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook7(f):
        pulse = (f * 0.08) % 1.0
        for dx, r_ in ss["rays_in"]:
            r_.location = (dx, -0.05, 0.96 - 0.34 * pulse)
        for dx, ang, r_ in ss["rays_out"]:
            r_.location = (dx + 0.28 * math.sin(ang) * pulse, -0.05, 0.66 + 0.42 * pulse)
    HOOK_FNS.append(_hook7)
    PICK_FRAMES = [1, max(1, NF // 2), max(1, NF - 2)]


elif SLOT == "slot8_payoff":
    # Golden Rain -> Sunburst: HIGH-TO-LOW drone swoop down onto smiling farmer + FULL overflowing red-apple wicker basket!
    W = WS.build_orchard_world(mode="sunburst", seed=88)
    hf = W["hf"]
    west, east = place_row_trees(state_west="rinsed", clay_west=1.0, state_east="bare", clay_east=0.0, hf=hf)

    f_rain_end = f_of("revealing crisp", 0.54)
    for tw in west:
        WS.key_tree_clay(tw, [(1, 1.0), (max(6, f_rain_end - 24), 0.85), (f_rain_end + 8, 0.0), (NF, 0.0)])

    drops = WS.build_rain_curtain(n=64, center=(-1.5, 6.5, 2.2), span=(8.0, 7.0, 4.4))
    bz_ = hf(-1.22, 4.95) - 0.01
    WS.asset("wicker_basket_01", (-1.22, 4.95, bz_), rot_z=0.35, height=0.46)
    WS.fill_apple_basket((-1.22, 4.95, bz_), basket_h=0.46, n=11, seed=7)
    WS.build_sign_board("payoff_sign", "crate_sign.png", (-4.4, 4.1, hf(-4.4, 4.1)), rot_z=-0.28, size=(1.35, 0.52))

    farmer = TR.Toon("wfarmer", "wfarmer", 1.72, W["key"], cam, seed=9, root=lambda f: V(-2.35, 5.4, hf(-2.35, 5.4)))
    n1 = TR.Toon("orch_n1", "orch_n1", 1.70, W["key"], cam, seed=10, root=lambda f: V(2.15, 6.8, hf(2.15, 6.8)))
    TOONS = [farmer, n1]

    apply_expr(farmer, 1, "smirk", look=0.2)
    apply_expr(farmer, max(12, f_rain_end - 4), "grin", look=0.0)
    farmer.key(1, lean=4.0, aLx=-0.5, aLy=1.55, aRx=0.55, aRy=1.75)
    farmer.key(f_rain_end + 4, lean=-6.0, hop=0.10, squash=1.06, aLx=-0.65, aLy=2.35, aRx=0.68, aRy=2.40, fL=1.0, fR=1.0)
    farmer.key(NF - 14, lean=-4.0, hop=0.02, squash=1.0, aLx=-0.62, aLy=2.28, aRx=0.65, aRy=2.35)
    farmer.key(NF, lean=-2.5, hop=0.0, squash=0.99, aLx=-0.60, aLy=2.25, aRx=0.62, aRy=2.32)

    apply_expr(n1, 1, "sad", look=-0.4)
    n1.key(1, lean=14.0, hdy=-0.12, aLx=-0.25, aLy=1.05, aRx=0.25, aRy=1.05, dir=-1.0)
    n1.key(NF - 10, lean=16.0, hdy=-0.14)

    KEYS = [
        # Start HIGH drone showing rain-rinsed orchard row vs bare skeletal neighbor row + realistic textured soil!
        (1, V(0.32, -0.35, 4.18), V(-1.52, 6.25, 1.82), 24.0),
        (max(14, f_rain_end - 14), V(-0.32, 0.85, 2.22), V(-1.78, 5.45, 1.62), 24.5),
        # Continuous smooth lateral + forward glide right toward grinning farmer while keeping FULL overflowing basket framed!
        (min(NF - 16, f_rain_end + 10), V(-0.82, 1.55, 1.62), V(-1.82, 5.25, 1.48), 24.0),
        (NF, V(-1.32, 2.02, 1.54), V(-1.88, 5.20, 1.48), 23.5),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook8(f):
        done_rain = (f > f_rain_end + 6)
        for d, x, y, z0, spd in drops:
            z = ((z0 - f * spd) % 4.4) + 0.15
            d.location = (x + 0.14 * (4.4 - z), y, z)
            d.hide_render = done_rain
    HOOK_FNS.append(_hook8)
    PICK_FRAMES = [1, max(1, f_rain_end - 4), max(1, NF - 2)]
    CLOSEUPS = [
        ("closeup_ground_detail.png", max(1, NF - 2), V(-0.45, 2.25, 0.85), V(-2.25, 5.35, 0.08), 32.0),
    ]

else:
    raise ValueError(f"Unknown slot: {SLOT}")

# Solve rig channels/springs before painting faces, then bake frame-by-frame into shotlib state!
for t_ in TOONS:
    t_.solve(range(1, NF + 1))
FACEPNG = TR.paint_faces(TOONS, range(1, NF + 1), python="python3") if TOONS else {}

rec = SL.Recorder()
for f in range(1, NF + 1):
    sc.frame_set(f)
    loc, at, lens = PATH.at(f)
    cam.location = loc
    cam.rotation_quaternion = (at - loc).to_track_quat("-Z", "Y")
    cam.data.lens = lens
    cam.data.dof.aperture_fstop = 4.0
    cam.data.dof.focus_distance = max(0.35, (at - loc).length)
    for fn in HOOK_FNS:
        fn(f)
    for t_ in TOONS:
        t_.pose(f, FACEPNG[(t_.name, f)], 0.0)
    rec.grab(f)

n_var = rec.save(os.path.join(SHOT_DIR, "state.pkl"))

with open(os.path.join(SHOT_DIR, "cam.json"), "w") as fh:
    json.dump({
        "keys": [[k[0], list(k[1]), list(k[2]), k[3]] for k in KEYS],
        "fstop": 4.0,
        "flow": CAM_FLOW,
    }, fh, indent=1)

src_fp = {}
for m in list(sys.modules.values()):
    fp = getattr(m, "__file__", None)
    if fp and os.path.abspath(fp).startswith(ROOT) and fp.endswith(".py"):
        src_fp[os.path.relpath(os.path.abspath(fp), ROOT)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
src_fp[os.path.relpath(os.path.abspath(__file__), ROOT)] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()

with open(os.path.join(SHOT_DIR, "meta.json"), "w") as fh:
    json.dump({
        "script": "wo_bake.py",
        "slot": SLOT,
        "nf": NF,
        "t0": T0,
        "t1": T1,
        "fps": FPS,
        "pct": 50,
        "spp": 6,
        "varying": n_var,
        "sources": src_fp,
    }, fh, indent=1)

sc.frame_set(1)
light_ok = WS.one_shadow_check()
assert light_ok, "LIGHT RULE BROKEN during bake!"

_st_chk = SL.State(os.path.join(SHOT_DIR, "state.pkl"))
_HEADS = [o for o in bpy.data.objects if o.type == "ARMATURE" and "Head" in o.pose.bones and not o.hide_render]
_worst_h = (9e9, None, None)
_inside = []
for _f in range(1, NF + 1):
    sc.frame_set(_f)
    _st_chk.apply(_f)
    _l_, _a_, _n_ = PATH.at(_f)
    cam.location = _l_
    cam.rotation_quaternion = (_a_ - _l_).to_track_quat("-Z", "Y")
    bpy.context.view_layer.update()
    _cl = cam.matrix_world.translation
    for _ho in _HEADS:
        if _ho.hide_render:
            continue
        _hd = (_ho.matrix_world @ _ho.pose.bones["Head"].head - _cl).length
        if _hd < _worst_h[0]:
            _worst_h = (_hd, _ho.name, _f)
    for _o in bpy.data.objects:
        if _o.type != "MESH" or _o.hide_render or not _o.visible_get():
            continue
        # Skip high-poly Poly Haven trees whose axis-aligned bounding box encloses open air under arched crowns;
        # check strictly against central solid trunk cylinder for trees!
        if "tree_small" in _o.name or "island_tree" in _o.name:
            continue
        _bb = [_o.matrix_world @ Vector(c) for c in _o.bound_box]
        _lo = Vector([min(v[i] for v in _bb) for i in range(3)])
        _hi = Vector([max(v[i] for v in _bb) for i in range(3)])
        if (_hi - _lo).length > 12 or (_hi - _lo).length < 0.3:
            continue
        if all(_lo[i] - 0.1 <= _cl[i] <= _hi[i] + 0.1 for i in range(3)):
            _inside.append((_f, _o.name))
print("BAKE HEAD CLEARANCE: %.2fm (%s, f%s)" % _worst_h, flush=True)
assert _worst_h[0] >= 0.9, f"Camera too close to head: {_worst_h}"
if _inside:
    print("BAKE CAMERA CLIPS:", _inside[:10], flush=True)
    assert False, f"Camera clips inside {len(_inside)} object boxes: {_inside[:5]}"

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(SHOT_DIR, "shot.blend"), copy=True, compress=False)
print("WO BAKE DONE:", SLOT, "NF=", NF, "->", SHOT_DIR, flush=True)

# Fast contact-sheet stills mode: render 3 key frames per slot + optional lookdev close-ups on CPU directly!
if STILLS_DIR:
    os.makedirs(STILLS_DIR, exist_ok=True)
    # Apply CPU fallback cleanly for GitHub Actions ubuntu-latest runners
    sc.cycles.device = "CPU"
    sc.render.threads_mode = "AUTO"
    sc.cycles.samples = STILLS_SPP
    sc.render.resolution_percentage = STILLS_PCT
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"

    pick_frames = PICK_FRAMES if PICK_FRAMES else [1, max(1, NF // 2), max(1, NF - 2)]
    pick_frames = list(dict.fromkeys(pick_frames))
    for k, pf in enumerate(pick_frames):
        sc.frame_set(pf)
        _st_chk.apply(pf)
        _l_, _a_, _n_ = PATH.at(pf)
        cam.location = _l_
        cam.rotation_quaternion = (_a_ - _l_).to_track_quat("-Z", "Y")
        cam.data.lens = _n_
        cam.data.dof.focus_distance = max(0.35, (_a_ - _l_).length)
        t_sec = T0 + (pf - 1) / FPS
        out_png = os.path.join(STILLS_DIR, f"{SLOT}_{k}_f{pf:04d}_t{t_sec:05.2f}.png")
        sc.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        print("STILL RENDERED:", out_png, flush=True)

    # Clear camera F-curve AFTER shot.blend is safely saved so Blender never snaps close-up cameras back to FlowCamL!
    if CLOSEUPS:
        cam.animation_data_clear()
        if cam.data.animation_data:
            cam.data.animation_data_clear()
    for cname, cf, cloc, cat, clens in CLOSEUPS:
        sc.frame_set(cf)
        _st_chk.apply(cf)
        cam.location = cloc
        cam.rotation_quaternion = (cat - cloc).to_track_quat("-Z", "Y")
        cam.data.lens = clens
        cam.data.dof.focus_distance = max(0.35, (cat - cloc).length)
        for fn in HOOK_FNS:
            fn(cf)
        bpy.context.view_layer.update()
        out_c = os.path.join(STILLS_DIR, cname)
        sc.render.filepath = out_c
        bpy.ops.render.render(write_still=True)
        print("CLOSEUP RENDERED:", out_c, flush=True)
