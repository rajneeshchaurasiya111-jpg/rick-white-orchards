"""Live light for the flat painted cards (p172). Every card shades itself from the fire's real position:
N (its painted-roundness normal map) . L (direction to the 'fire_key' empty, through a Texture Coordinate node in that
empty's space) -> half-Lambert -> a soft lit-to-shadow ramp (warm lit side, cool shadow side), as emission, plus a matte
flat-normal Principled part so the real scene light still tints it and casts shadows on it. Move the fire, the people or the
camera and the light follows by itself; nothing is painted in.
Used by build_frame01.py (--kit2flat) and tests/flatshade_test.py."""
import bpy, os

DEFAULTS = dict(nrm=1.0, gam=2.0, lo=0.14, hi=1.30, emit=0.6, lit=0.35, rough=0.7, spec=0.1, side=0.9, gloss=0.10, across=0.0, gfrom=0.90, gto=0.985,
                shadow=(0.86, 0.85, 0.94), warm=(1.0, 0.91, 0.80))


def card_material(name, png, nrm_png, fire_obj, **kw):
    P = dict(DEFAULTS); P.update({k: v for k, v in kw.items() if v is not None})
    m = bpy.data.materials.new(name)
    if m.node_tree is None: m.use_nodes = True
    nt = m.node_tree; N = nt.nodes; L = nt.links.new
    b = N.get("Principled BSDF") or N.new("ShaderNodeBsdfPrincipled")
    out = N.get("Material Output") or N.new("ShaderNodeOutputMaterial")
    t = N.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(png, check_existing=True); t.interpolation = "Cubic"; t.extension = "CLIP"
    src = t.outputs["Color"]
    if P.get("sat", 1.0) != 1.0:   # optional vibrance lift on the painted colours (default off: other projects unchanged)
        hs = N.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = P["sat"]; hs.inputs["Value"].default_value = P.get("val", 1.0)
        L(t.outputs["Color"], hs.inputs["Color"]); src = hs.outputs["Color"]
    ac = N.new("ShaderNodeMapRange"); ac.inputs["From Min"].default_value = 0.35; ac.inputs["From Max"].default_value = 0.65; L(t.outputs["Alpha"], ac.inputs["Value"])
    nmap = N.new("ShaderNodeNormalMap"); nmap.inputs["Strength"].default_value = P["nrm"]
    if nrm_png and os.path.exists(nrm_png):
        tn = N.new("ShaderNodeTexImage"); tn.image = bpy.data.images.load(nrm_png, check_existing=True)
        tn.image.colorspace_settings.name = "Non-Color"; tn.interpolation = "Linear"; tn.extension = "EXTEND"
        L(tn.outputs["Color"], nmap.inputs["Color"])
    tc = N.new("ShaderNodeTexCoord"); tc.object = fire_obj
    neg = N.new("ShaderNodeVectorMath"); neg.operation = "SCALE"; neg.inputs["Scale"].default_value = -1.0; L(tc.outputs["Object"], neg.inputs[0])
    nz = N.new("ShaderNodeVectorMath"); nz.operation = "NORMALIZE"; L(neg.outputs[0], nz.inputs[0])
    # side bias: take most of the light's front-on part away (along the card's own facing normal = toward the lens), so a fire
    # in front-right still reads as light from the RIGHT: bright fire side fading into shadow on the far side
    geo = N.new("ShaderNodeNewGeometry")
    ld = N.new("ShaderNodeVectorMath"); ld.operation = "DOT_PRODUCT"; L(nz.outputs[0], ld.inputs[0]); L(geo.outputs["True Normal"], ld.inputs[1])
    lk = N.new("ShaderNodeMath"); lk.operation = "MULTIPLY"; lk.inputs[1].default_value = P["side"]; L(ld.outputs["Value"], lk.inputs[0])
    lp = N.new("ShaderNodeVectorMath"); lp.operation = "SCALE"; L(geo.outputs["True Normal"], lp.inputs[0]); L(lk.outputs[0], lp.inputs["Scale"])
    ls = N.new("ShaderNodeVectorMath"); ls.operation = "SUBTRACT"; L(nz.outputs[0], ls.inputs[0]); L(lp.outputs[0], ls.inputs[1])
    ln = N.new("ShaderNodeVectorMath"); ln.operation = "NORMALIZE"; L(ls.outputs[0], ln.inputs[0])
    dot = N.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"; L(nmap.outputs["Normal"], dot.inputs[0]); L(ln.outputs[0], dot.inputs[1])
    hl = N.new("ShaderNodeMapRange"); hl.inputs["From Min"].default_value = -1.0; hl.inputs["From Max"].default_value = 1.0; L(dot.outputs["Value"], hl.inputs["Value"])
    # p173e (user's daylight ref: 'a calm gradient' ACROSS the part): the card's own left->right position times how much the
    # fire sits to that side, so the whole picture fades from its fire side into shadow (still live: follows the fire_key)
    uv = N.new("ShaderNodeTexCoord"); sx = N.new("ShaderNodeSeparateXYZ"); L(uv.outputs["UV"], sx.inputs[0])
    uc = N.new("ShaderNodeMapRange"); uc.inputs["To Min"].default_value = -1.0; uc.inputs["To Max"].default_value = 1.0; L(sx.outputs["X"], uc.inputs["Value"])
    rv = N.new("ShaderNodeVectorTransform"); rv.vector_type = "VECTOR"; rv.convert_from = "OBJECT"; rv.convert_to = "WORLD"; rv.inputs["Vector"].default_value = (1, 0, 0)
    rn = N.new("ShaderNodeVectorMath"); rn.operation = "NORMALIZE"; L(rv.outputs[0], rn.inputs[0])
    lat = N.new("ShaderNodeVectorMath"); lat.operation = "DOT_PRODUCT"; L(ln.outputs[0], lat.inputs[0]); L(rn.outputs[0], lat.inputs[1])
    ax = N.new("ShaderNodeMath"); ax.operation = "MULTIPLY"; L(uc.outputs["Result"], ax.inputs[0]); L(lat.outputs["Value"], ax.inputs[1])
    ak = N.new("ShaderNodeMath"); ak.operation = "MULTIPLY"; ak.inputs[1].default_value = P["across"]; L(ax.outputs[0], ak.inputs[0])
    h2 = N.new("ShaderNodeMath"); h2.operation = "ADD"; h2.use_clamp = True; L(hl.outputs["Result"], h2.inputs[0]); L(ak.outputs[0], h2.inputs[1])
    gam = N.new("ShaderNodeMath"); gam.operation = "POWER"; gam.inputs[1].default_value = P["gam"]; L(h2.outputs[0], gam.inputs[0])
    ramp = N.new("ShaderNodeMapRange"); ramp.inputs["To Min"].default_value = P["lo"]; ramp.inputs["To Max"].default_value = P["hi"]; L(gam.outputs[0], ramp.inputs["Value"])
    tint = N.new("ShaderNodeMix"); tint.data_type = "RGBA"; L(gam.outputs[0], tint.inputs["Factor"])
    tint.inputs["A"].default_value = tuple(P["shadow"]) + (1,); tint.inputs["B"].default_value = tuple(P["warm"]) + (1,)
    m1 = N.new("ShaderNodeMix"); m1.data_type = "RGBA"; m1.blend_type = "MULTIPLY"; m1.inputs["Factor"].default_value = 1.0
    L(src, m1.inputs["A"]); L(tint.outputs["Result"], m1.inputs["B"])
    m2 = N.new("ShaderNodeVectorMath"); m2.operation = "SCALE"; L(m1.outputs["Result"], m2.inputs[0]); L(ramp.outputs["Result"], m2.inputs["Scale"])
    # a soft gloss on the lit edge (slightly shiny, 'reflective against the light'), follows the fire like the ramp
    gl = N.new("ShaderNodeMapRange"); gl.interpolation_type = "SMOOTHSTEP"; gl.inputs["From Min"].default_value = P["gfrom"]; gl.inputs["From Max"].default_value = P["gto"]   # p173 (his daylight ref): a narrow glossy band just inside the lit edge
    gl.inputs["To Min"].default_value = 0.0; gl.inputs["To Max"].default_value = P["gloss"]; L(h2.outputs[0], gl.inputs["Value"])
    ga = N.new("ShaderNodeVectorMath"); ga.operation = "ADD"; L(m2.outputs[0], ga.inputs[0])
    # p174 (user: the neckline is still there): a white gloss turned the black outline's outer half grey (a second line
    # under every chin). The sheen is now the part's OWN colour lifted (his daylight ref), so ink stays ink.
    gc = N.new("ShaderNodeCombineXYZ"); L(gl.outputs["Result"], gc.inputs[0]); L(gl.outputs["Result"], gc.inputs[1]); L(gl.outputs["Result"], gc.inputs[2])
    gt = N.new("ShaderNodeVectorMath"); gt.operation = "MULTIPLY_ADD"; L(src, gt.inputs[0]); gt.inputs[1].default_value = (1.6, 1.6, 1.6); gt.inputs[2].default_value = (0.04, 0.04, 0.04)
    gk = N.new("ShaderNodeVectorMath"); gk.operation = "MULTIPLY"; L(gc.outputs[0], gk.inputs[0]); L(gt.outputs[0], gk.inputs[1]); L(gk.outputs[0], ga.inputs[1])
    em = N.new("ShaderNodeEmission"); L(ga.outputs[0], em.inputs["Color"]); em.inputs["Strength"].default_value = P["emit"]
    bm = N.new("ShaderNodeMix"); bm.data_type = "RGBA"; bm.blend_type = "MULTIPLY"; bm.inputs["Factor"].default_value = 1.0
    L(src, bm.inputs["A"]); bm.inputs["B"].default_value = (P["lit"],) * 3 + (1,); L(bm.outputs["Result"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = P["rough"]; b.inputs["Specular IOR Level"].default_value = P["spec"]
    L(ac.outputs["Result"], b.inputs["Alpha"])
    ad = N.new("ShaderNodeAddShader"); L(b.outputs[0], ad.inputs[0]); L(em.outputs[0], ad.inputs[1])
    tr = N.new("ShaderNodeBsdfTransparent"); mx = N.new("ShaderNodeMixShader")
    L(ac.outputs["Result"], mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(ad.outputs[0], mx.inputs[2])
    L(mx.outputs[0], out.inputs["Surface"])
    m["dbg_shade"] = 0
    return m
