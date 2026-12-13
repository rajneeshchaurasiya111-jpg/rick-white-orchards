"""Bake 04-white-orchards 8 slots (slot1_hook .. slot8_payoff) into shots/<slot>/ for parallel shot_render.py.
Usage:
    python -I wo_bake.py --plan            -> computes exact slot frame ranges from audio/vo_words.json -> shots/slots.json
    blender -b -y --factory-startup -P wo_bake.py -- --slot slot1_hook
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


def place_row_trees(state_west="green", clay_west=0.0, state_east="green", clay_east=0.0):
    """Consistent spatial orchard grid: West row (X=-3.8) = His Farm; East row (X=+3.8) = Neighbor Farm."""
    west_trees, east_trees = [], []
    for k, y in enumerate((5.8, 10.6, 15.4, 20.2)):
        tw = WS.build_apple_tree(f"west_{k}", (-3.8, y, 0.0), state=state_west, clay_init=clay_west, scale=1.0, seed=10 + k)
        te = WS.build_apple_tree(f"east_{k}", (3.8, y, 0.0), state=state_east, clay_init=clay_east, scale=1.0, seed=40 + k)
        west_trees.append(tw)
        east_trees.append(te)
    return west_trees, east_trees


sc, cam = setup_scene()
TOONS = []
HOOK_FNS = []
CAM_FLOW = "FlowCamL"

# ============================================================== 8-SLOT CHOREOGRAPHY
if SLOT == "slot1_hook":
    # Bright Summer Orchard:
    # Framing 1 (0..1.8s): Heavy direct sprayer blast + clay puffs turning west row snow-white live!
    # Framing 2 (1.8..3.2s): Fast crane pull-out revealing chalk-white orchard row.
    # Framing 3 (3.2..5.2s): Fence whip -> Neighbors Double-Take & Belly-Laugh ("Snow in summer?").
    W = WS.build_orchard_world(mode="day", seed=11)
    west, east = place_row_trees(state_west="green", clay_west=0.0, state_east="green", clay_east=0.0)
    # Keyframe green -> white transition live across opening 2.4s!
    for idx, tw in enumerate(west):
        f0 = 4 + idx * 8
        WS.key_tree_clay(tw, [(1, 0.0), (f0, 0.0), (f0 + 18, 1.0), (NF, 1.0)])

    sprayer = WS.build_sprayer_rig("clay_rig", loc=(-2.05, 5.2, 0.0))
    WS.build_kaolin_sack("hook_sack1", (-1.5, 4.4, 0.0), rot_z=0.35, scale=0.85)
    WS.build_kaolin_sack("hook_sack2", (-1.1, 4.7, 0.0), rot_z=-0.25, scale=0.82)
    WS.build_sign_board("hook_sign", "orchard_sign.png", (-4.6, 2.8, 0.0), rot_z=-0.35)

    f_mock = f_of("Neighbors pointed", 0.62)
    f_snow = f_of("Snow in", 0.78)

    KEYS = [
        # Framing 1 (Frame 0 thumbnail): farmer blasting chalk jet into green leaves + apples!
        (1, V(-0.95, 1.65, 1.56), V(-2.85, 5.8, 1.72), 26.0),
        (22, V(-1.15, 2.25, 1.68), V(-3.15, 6.2, 2.05), 27.5),
        # Framing 2: Fast eased crane pull-out showing whole chalk-white row against green neighbors
        (max(36, f_mock - 26), V(-0.65, -0.55, 2.72), V(-1.95, 10.5, 2.15), 23.0),
        (max(44, f_mock - 18), V(-0.55, -0.35, 2.65), V(-1.65, 10.5, 2.12), 23.5),
        # Framing 3: Smooth swoop across split fence to laughing neighbors
        (min(NF - 10, f_mock + 16), V(0.78, 1.75, 1.64), V(2.45, 5.1, 1.48), 28.0),
        (NF, V(0.85, 1.85, 1.66), V(2.50, 5.1, 1.50), 28.5),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    farmer = TR.Toon("wfarmer", "wfarmer", 1.72, W["key"], cam, seed=1, root=lambda f: V(-2.25, 5.7, 0.0))
    n1 = TR.Toon("orch_n1", "orch_n1", 1.70, W["key"], cam, seed=2, root=lambda f: V(2.05, 5.1, 0.0))
    n2 = TR.Toon("orch_n2", "orch_n2", 1.74, W["key"], cam, seed=3, root=lambda f: V(3.05, 5.3, 0.0))
    TOONS = [farmer, n1, n2]

    # Heavy Anticipation + Sprayer Blast Recoil + Overlap!
    apply_expr(farmer, 1, "grin", look=-0.4)
    farmer.key(1, lean=8.0, squash=0.92, aLx=-0.4, aLy=1.45, aRx=0.6, aRy=1.85, fR=1.0, dir=-1.0)
    farmer.key(8, lean=-14.0, squash=1.08, aLx=-0.5, aLy=1.75, aRx=0.85, aRy=2.35, fR=1.0, dir=-1.0)
    farmer.key(24, lean=-6.0, squash=0.98, aLx=-0.45, aLy=1.65, aRx=0.78, aRy=2.25, fR=1.0)
    farmer.key(f_mock, lean=4.0, squash=1.0, aLx=-0.4, aLy=1.55, aRx=0.7, aRy=1.95)
    apply_expr(farmer, f_mock + 8, "sly")

    # Classic Double-Take -> Knee-Slap Belly Laugh!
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
        # Sweeping nozzle + billowing expanding white clay clouds toward West apple canopy
        sweep = math.sin(f * 0.28) * 0.35
        sprayer["wand"].rotation_euler = (0.38 + 0.14 * math.cos(f * 0.22), 0.0, 0.85 + sweep)
        hide_stream = (f > max(38, f_mock + 12))
        for k, pf in enumerate(sprayer["puffs"]):
            u = ((f * 0.11) + k / len(sprayer["puffs"])) % 1.0
            pf.location = (0.08 * math.sin(u * 8.0 + k), 0.95 + 2.65 * u, 0.25 * u)
            sc_ = 0.35 + 1.45 * u
            pf.scale = (sc_, sc_, sc_)
            pf.hide_render = hide_stream or (u > 0.92)
    HOOK_FNS.append(_hook1)


elif SLOT == "slot2_stakes":
    # Out-and-Back aerial over sunlit Green Neighbor Row -> Insect Sightlines & Glowing Apples!
    W = WS.build_orchard_world(mode="day", seed=22)
    place_row_trees(state_west="white", clay_west=1.0, state_east="green", clay_east=0.0)

    # 5 Cartoon moths & beetles circling above sunlit green canopy toward camera!
    bugs = [
        WS.build_bug("moth_a", (3.2, 12.0, 3.6), kind="moth", scale=1.35),
        WS.build_bug("moth_b", (4.5, 13.2, 3.9), kind="moth", scale=1.15),
        WS.build_bug("beetle_a", (2.6, 11.4, 3.3), kind="beetle", scale=1.20),
        WS.build_bug("moth_c", (3.8, 14.5, 3.7), kind="moth", scale=1.25),
        WS.build_bug("beetle_b", (4.8, 11.8, 3.2), kind="beetle", scale=1.10),
    ]
    f_spot = f_of("by spotting green", 0.52)
    KEYS = [
        (1, V(0.95, 1.55, 3.95), V(3.6, 9.2, 2.35), 22.0),
        (max(18, f_spot - 16), V(1.45, 2.35, 3.15), V(3.6, 8.8, 2.42), 25.0),
        (min(NF - 10, f_spot + 24), V(1.65, 2.95, 2.55), V(3.55, 6.2, 2.45), 34.0),  # Push onto bright green leaves & apples!
        (NF, V(1.75, 3.15, 2.48), V(3.60, 6.1, 2.42), 35.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook2(f):
        u = (f - 1) / max(1, NF - 1)
        for idx, b in enumerate(bugs):
            bx = 2.6 + (idx % 3) * 0.95 + 0.35 * math.sin(f * 0.14 + idx * 1.4)
            by = 12.6 - 6.4 * ease(u) + (idx * 0.55)
            bz = 3.6 - 0.95 * ease(u) + 0.18 * math.cos(f * 0.22 + idx)
            b["root"].location = (bx, by, bz)
            b["root"].rotation_euler = (-0.18, 0.12 * math.sin(f * 0.16 + idx), 0.15 * math.cos(f * 0.11 + idx))
            WS.anim_bug(b, f + idx * 4, wing_speed=1.35, eye_scale=1.22 if f >= f_spot else 1.0)
    HOOK_FNS.append(_hook2)


elif SLOT == "slot3_escalation":
    # Hot Amber Afternoon: Swarm tearing green neighbor farm + Grower holding BUG SPRAY bottle + scorched fruit
    W = WS.build_orchard_world(mode="amber", seed=33)
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0)
    WS.build_spray_bottle("chem_jug", (1.65, 5.1, 0.0), scale=1.25)
    WS.build_sign_board("esc_sign", "crate_sign.png", (5.1, 4.9, 0.0), rot_z=0.35, size=(1.35, 0.52))

    bugs = [WS.build_bug(f"esc_bug_{k}", (3.4, 6.2, 2.4), kind="moth" if k % 2 == 0 else "beetle", scale=1.15) for k in range(6)]
    g3 = TR.Toon("orch_g3", "orch_g3", 1.74, W["key"], cam, seed=5, root=lambda f: V(2.05, 5.2, 0.0))
    TOONS = [g3]

    f_sprays = f_of("harsh chemical sprays", 0.48)
    KEYS = [
        (1, V(1.10, 1.35, 2.35), V(3.7, 6.2, 2.30), 26.0),
        (max(18, f_sprays - 18), V(0.75, 1.65, 1.88), V(2.55, 5.5, 1.65), 27.0),
        (min(NF - 10, f_sprays + 26), V(0.85, 2.05, 1.72), V(3.05, 5.7, 1.85), 32.0),
        (NF, V(0.92, 2.15, 1.74), V(3.15, 5.8, 1.90), 33.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    apply_expr(g3, 1, "rage", look=0.4)
    g3.key(1, lean=10.0, aRx=0.65, aRy=1.95, fR=1.0, dir=1.0)
    g3.key(f_sprays, lean=-10.0, hop=0.08, aRx=0.75, aRy=2.35, aLx=-0.4, aLy=1.5)
    g3.key(NF - 8, lean=12.0, squash=0.92, aRx=0.55, aRy=1.75)

    def _hook3(f):
        for k, b in enumerate(bugs):
            ang = f * 0.24 + k * 1.05
            b["root"].location = (3.75 + 0.95 * math.cos(ang), 5.9 + 0.85 * math.sin(ang), 2.35 + 0.35 * math.sin(f * 0.31 + k))
            b["root"].rotation_euler = (0.05, 0.0, ang + math.pi / 2)
            WS.anim_bug(b, f + k * 3, wing_speed=1.55)
    HOOK_FNS.append(_hook3)


elif SLOT == "slot4_march":
    # Clouds race sunset divide! Mocking growers fold arms smugly as dark storm of moths races toward white trees!
    W = WS.build_orchard_world(mode="sunset", seed=44)
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0)

    bugs = [WS.build_bug(f"march_{k}", (1.5, 10.0, 3.2), kind="moth" if k < 5 else "beetle", scale=1.25) for k in range(8)]
    n1 = TR.Toon("orch_n1", "orch_n1", 1.70, W["key"], cam, seed=6, root=lambda f: V(1.65, 5.6, 0.0))
    g3 = TR.Toon("orch_g3", "orch_g3", 1.74, W["key"], cam, seed=7, root=lambda f: V(2.75, 5.8, 0.0))
    TOONS = [n1, g3]

    apply_expr(n1, 1, "smirk", look=-0.6)
    n1.key(1, lean=-4.0, aLx=0.18, aLy=1.55, aRx=-0.18, aRy=1.55, fL=1.0, fR=1.0, dir=-1.0)
    n1.key(NF - 10, lean=-6.0, aLx=0.22, aLy=1.58, aRx=-0.15, aRy=1.58)
    apply_expr(g3, 1, "smirk", look=-0.5)
    g3.key(1, lean=5.0, aLx=0.18, aLy=1.52, aRx=-0.18, aRy=1.52, fL=1.0, fR=1.0, dir=-1.0)
    g3.key(NF - 10, lean=3.0, aLx=0.20, aLy=1.55, aRx=-0.16, aRy=1.55)

    KEYS = [
        (1, V(0.85, 0.45, 1.92), V(0.45, 7.6, 2.05), 24.0),
        (int(NF * 0.45), V(0.55, 0.35, 2.05), V(-0.55, 8.2, 2.35), 24.0),
        (NF, V(0.35, 0.25, 2.15), V(-1.65, 8.8, 2.45), 23.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    # Time-lapse cloud race across sky background node!
    base_rot = WS.SKY["mp"].inputs["Rotation"].default_value[2] if WS.SKY["mp"] else 0.0
    def _hook4(f):
        u = (f - 1) / max(1, NF - 1)
        if WS.SKY["mp"]:
            WS.SKY["mp"].inputs["Rotation"].default_value = (0.0, 0.0, base_rot + ease(u) * math.radians(38.0))
        for k, b in enumerate(bugs):
            bx = 4.6 - 7.4 * ease(u) + (k % 3) * 0.65
            by = 7.4 + (k // 3) * 1.45
            bz = 3.25 + 0.32 * math.sin(f * 0.25 + k)
            b["root"].location = (bx, by, bz)
            b["root"].rotation_euler = (0.0, 0.12, math.pi / 2)
            WS.anim_bug(b, f + k * 2, wing_speed=1.65)
    HOOK_FNS.append(_hook4)


elif SLOT == "slot5_turn":
    # Eager moths dive straight down chalk-white aisle -> SLAM on midair brakes with huge comic eyes!
    W = WS.build_orchard_world(mode="sunset", seed=55)
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0)

    lead = WS.build_bug("lead_moth", (-2.0, 12.0, 2.8), kind="moth", scale=1.55)
    wingmen = [WS.build_bug(f"wing_{k}", (-2.5 + k * 0.6, 13.5, 3.0), kind="moth", scale=1.20) for k in range(4)]
    f_brake = f_of("then slammed", 0.56)

    KEYS = [
        (1, V(-1.85, 2.25, 2.15), V(-2.25, 8.8, 2.45), 28.0),
        (max(12, f_brake - 12), V(-1.85, 3.45, 2.25), V(-2.15, 7.2, 2.42), 34.0),
        (min(NF - 8, f_brake + 18), V(-1.85, 3.85, 2.22), V(-2.15, 6.2, 2.38), 38.0),
        (NF, V(-1.82, 3.92, 2.24), V(-2.15, 6.1, 2.38), 38.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook5(f):
        dive = smooth(1, max(8, f_brake - 4), f)
        skid = smooth(f_brake - 2, f_brake + 14, f)
        y_pos = 12.4 - 6.3 * dive + 0.35 * math.sin(skid * math.pi)
        pitch = -0.35 * (1.0 - skid) + 0.65 * skid
        sq = 1.0 - 0.24 * math.sin(skid * math.pi)
        ep = 1.0 + 0.95 * ease(skid)
        lead["root"].location = (-2.15 + 0.14 * math.sin(f * 0.45) * skid, y_pos, 2.55 - 0.25 * dive + 0.12 * skid)
        lead["root"].rotation_euler = (pitch, 0.28 * skid * math.sin(f * 0.5), 0.18 * skid)
        lead["root"].scale = (1.55 / math.sqrt(sq), 1.55 * sq, 1.55 / math.sqrt(sq))
        WS.anim_bug(lead, f, wing_speed=1.8 if f < f_brake else 2.4, eye_scale=ep)
        for k, wb in enumerate(wingmen):
            ox = -2.85 + k * 0.52
            wb["root"].location = (ox, y_pos + 1.1 + (k % 2) * 0.65, 2.85 + 0.2 * math.sin(f * 0.3 + k))
            wb["root"].rotation_euler = (pitch * 0.85, 0.15 * k * skid, 0.0)
            WS.anim_bug(wb, f + k * 5, wing_speed=1.7, eye_scale=ep * 0.9)
    HOOK_FNS.append(_hook5)


elif SLOT == "slot6_reveal_mask":
    # Cool Dusk Macro: Bugs confused by snow-white leaves + white clay clods glued onto bug feet -> frantic shake & flee!
    W = WS.build_orchard_world(mode="dusk", seed=66)
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0)

    b_panic1 = WS.build_bug("panic1", (-2.4, 5.8, 2.35), kind="moth", scale=1.55, clay_boots=True)
    b_panic2 = WS.build_bug("panic2", (-1.85, 6.2, 2.55), kind="beetle", scale=1.40, clay_boots=True)
    b_panic3 = WS.build_bug("panic3", (-2.65, 6.45, 2.15), kind="moth", scale=1.35, clay_boots=True)
    f_fled = f_of("panicked and fled", 0.68)

    KEYS = [
        (1, V(-1.45, 3.35, 2.25), V(-2.35, 6.0, 2.32), 36.0),
        (max(12, f_fled - 8), V(-1.55, 3.65, 2.30), V(-2.25, 6.05, 2.35), 40.0),
        (NF, V(-1.15, 2.65, 2.45), V(-2.15, 6.4, 2.55), 30.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook6(f):
        flee = smooth(max(16, f_fled - 4), NF, f)
        for k, b in enumerate((b_panic1, b_panic2, b_panic3)):
            bx0, by0, bz0 = [(-2.35, 5.8, 2.32), (-1.92, 6.1, 2.52), (-2.62, 6.35, 2.15)][k]
            bx = bx0 + flee * (3.5 if k % 2 else -3.8)
            by = by0 + flee * 4.5
            bz = bz0 + flee * 2.4 + 0.10 * math.sin(f * 0.45 + k)
            b["root"].location = (bx, by, bz)
            b["root"].rotation_euler = (0.15 - 0.35 * flee, 0.35 * math.sin(f * 0.6 + k) * (1.0 - flee), math.radians(150.0 * flee * (1 if k % 2 else -1)))
            WS.anim_bug(b, f + k * 3, wing_speed=2.2, eye_scale=1.65, boot_shake=1.2)
    HOOK_FNS.append(_hook6)


elif SLOT == "slot7_reveal_sun":
    # Bright Noon: Close comparison branch (roasting sun orange rays vs white clay apple deflecting gold rays cleanly!)
    W = WS.build_orchard_world(mode="day", seed=77)
    place_row_trees(state_west="white", clay_west=1.0, state_east="blistered", clay_east=0.0)
    ss = WS.build_sun_shield_pair(loc=(-0.65, 5.4, 1.85))
    WS.build_kaolin_sack("rev_sack", (-1.55, 5.9, 0.0), rot_z=0.2, scale=0.9)
    farmer = TR.Toon("wfarmer", "wfarmer", 1.72, W["key"], cam, seed=8, root=lambda f: V(-2.45, 6.5, 0.0))
    TOONS = [farmer]
    apply_expr(farmer, 1, "proud", look=0.3)
    farmer.key(1, lean=-3.0, aRx=0.6, aRy=2.1, fR=1.0)
    farmer.key(NF - 6, lean=3.0, aRx=0.55, aRy=2.0)

    KEYS = [
        (1, V(-0.65, 2.45, 2.02), V(-0.65, 5.4, 1.92), 34.0),
        (int(NF * 0.55), V(-0.65, 2.15, 2.05), V(-0.65, 5.4, 1.96), 38.0),
        (NF, V(-0.75, 2.25, 2.02), V(-0.68, 5.4, 1.94), 36.0),
    ]
    PATH = R4.FlowCamL(KEYS)
    PATH.key_camera(cam, range(1, NF + 1))

    def _hook7(f):
        # Animate downward scorching sun arrows hitting hot apple & reflected rays shooting skyward off white apple!
        pulse = (f * 0.08) % 1.0
        for dx, r_ in ss["rays_in"]:
            r_.location = (dx, -0.06, 0.92 - 0.42 * pulse)
        for dx, ang, r_ in ss["rays_out"]:
            r_.location = (dx + 0.32 * math.sin(ang) * pulse, -0.06, 0.52 + 0.48 * pulse)
    HOOK_FNS.append(_hook7)


elif SLOT == "slot8_payoff":
    # Rain Shower washes clay clean off West trees -> Golden Crimson Sunburst Reveal + 0.65s living hold!
    W = WS.build_orchard_world(mode="sunburst", seed=88)
    west, east = place_row_trees(state_west="rinsed", clay_west=1.0, state_east="bare", clay_east=0.0)

    f_rain_end = f_of("revealing crisp", 0.54)
    for tw in west:
        WS.key_tree_clay(tw, [(1, 1.0), (max(6, f_rain_end - 24), 0.85), (f_rain_end + 8, 0.0), (NF, 0.0)])

    drops = WS.build_rain_curtain(n=48, center=(-1.5, 6.5, 2.2), span=(8.0, 7.0, 4.4))
    WS.asset("wicker_basket_01", (-1.55, 5.2, 0.0), rot_z=0.4, height=0.55)
    WS.build_sign_board("payoff_sign", "crate_sign.png", (-4.4, 4.1, 0.0), rot_z=-0.28, size=(1.35, 0.52))

    farmer = TR.Toon("wfarmer", "wfarmer", 1.72, W["key"], cam, seed=9, root=lambda f: V(-2.35, 5.4, 0.0))
    n1 = TR.Toon("orch_n1", "orch_n1", 1.70, W["key"], cam, seed=10, root=lambda f: V(2.15, 6.8, 0.0))
    TOONS = [farmer, n1]

    apply_expr(farmer, 1, "smirk", look=0.2)
    apply_expr(farmer, max(12, f_rain_end - 4), "grin", look=0.0)
    farmer.key(1, lean=4.0, aLx=-0.5, aLy=1.55, aRx=0.55, aRy=1.75)
    farmer.key(f_rain_end + 4, lean=-6.0, hop=0.10, squash=1.06, aLx=-0.65, aLy=2.35, aRx=0.68, aRy=2.40, fL=1.0, fR=1.0)
    # 0.65s living hold right through final frame!
    farmer.key(NF - 14, lean=-4.0, hop=0.02, squash=1.0, aLx=-0.62, aLy=2.28, aRx=0.65, aRy=2.35)
    farmer.key(NF, lean=-2.5, hop=0.0, squash=0.99, aLx=-0.60, aLy=2.25, aRx=0.62, aRy=2.32)

    apply_expr(n1, 1, "sad", look=-0.4)
    n1.key(1, lean=14.0, hdy=-0.12, aLx=-0.25, aLy=1.05, aRx=0.25, aRy=1.05, dir=-1.0)
    n1.key(NF - 10, lean=16.0, hdy=-0.14)

    KEYS = [
        (1, V(0.15, 0.45, 2.05), V(-1.2, 6.4, 1.85), 24.0),
        (max(14, f_rain_end - 12), V(-0.65, 1.35, 1.75), V(-2.35, 5.7, 1.78), 26.0),
        (min(NF - 16, f_rain_end + 10), V(-1.05, 1.85, 1.62), V(-2.45, 5.6, 1.68), 31.0),
        (NF, V(-1.08, 1.88, 1.62), V(-2.45, 5.6, 1.68), 31.5),  # Subtle slow settle hold through end frame!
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
