"""Per-file edits for compiled particle systems (.vpcf_c), run by build_abilities.recolor_all_particles right after
its palette pass (so these values are final), plus particle systems made by copying and editing another one.

Skill 1 (the grenade) bursts into mango juice (the art is in mango_burst_art.py):
  * explode_flek(_v2) / _snow_bits_v2: juice drops (mango_juice_drop) instead of ice flakes and snow, falling.
  * explode_snow_v2: the star sparkles go.
  * explode_wall_v2: the edge band becomes a crown of juice (mango_juice_crown) on the same ring.
  * explode_ground_proj: the puddle (now the whole area) is stronger and splashes out in the first moment.
  * Smokes and streaks turn orange instead of olive; the projectile's trail is thinner and its mist becomes drops
    falling off the mango (also while aiming).

Skill 2 (the ice path) becomes a "galho carregado", the top of a loaded mango branch (the art is in
mango_branch_art.py, the hanging mangoes in mango_hanging.py):
  * thinker_icicle: two clusters of mangoes hang under each piece of the path, near its edges, instead of up to 5
    icicles (still growing in over their first second).
  * thinker_crystal: 4-6 twigs with long alternate leaves stand out of the two edges, facing outwards and a little up.
  * thinker_smoke / ground_thinker_smoke, thinker_flek / _flek_burst: mango leaves falling off the edges, drifting
    and popping out when a piece is made, instead of mist and ice flakes; ground_thinker_frost: leaves lying on the
    ground under the path.
  * The rider: leaves kicked up at the feet, a green-to-cream streak and light beige dust.
  * Everything in the art's own colours (white particle colours, normal alpha blending, no glow).

Skill 3 (the beam) becomes a twisted jet of overripe mango juice:
  * kelvin_ice_beam_fat / _core: the juice art reads (stretched half as much, no darkening, the core is a warm glow
    instead of a laser), with an olive haze around it.
  * kelvin_ice_beam_mangos (new, copied from kelvin_ice_beam_rings): whole overripe mangoes with the 7K sticker,
    facing the camera and spinning, ride the beam from the hand to the target in 0.75 s, 5 per second.
  * kelvin_ice_beam_impact / _impact_ray: a mould "pof" (normal blending, no glow) with an orange glow and short juice
    splashes at the hit point.
  * ice_beam_dmg_frosty: cartoon fruit flies land on the enemy instead of ice bits, and fade out at the end.
  * Rings, sparks and the light turn warm.

Skill 4 (the ult, "Manga Gigante") is a double shell (mango_dome.py): the mango outside, an arena of mango trees
inside.
  * kelvin_ice_dome_particle_model: draws the double-shell model with its own two materials, when it was built
    (DOME_MODEL), instead of the sphere with ice_dome.vmat forced on both sides.
  * _frost: 16 small, faint juice drops on the shell instead of 40 big ones (4-8 m), so they don't cover the arena.
  * _light: a soft warm white instead of strong orange, which lit the floor and everyone inside orange.
  * _aoe_ring: the glowing band at the base a third less bright; _proj: the floor inside darkened half as much.
Nothing here changes damage, slow, hitboxes, range or timings.

Each edit looks its target up by class, field or texture rather than by position, and prints a warning instead of
failing when Valve has changed a file so that something is not found.
"""

from __future__ import annotations

import copy

import kv3_tool as K

KELVIN = "particles/abilities/kelvin/"
TEX = "materials/particle/abilities/kelvin/"
MANGOS_VPCF = KELVIN + "kelvin_ice_beam_mangos.vpcf"


def warn(msg: str) -> None:
    print(f"  [particle_tweaks] aviso: {msg}")


# ---- opening and saving --------------------------------------------------------------------------------------
class Vpcf:
    """A compiled resource opened for editing: its external references (RERL) and its DATA tree."""

    def __init__(self, data: bytes, name: str = ""):
        self.name = name
        self.hdr_ver, self.res_ver, self.blocks = K.parse_resource(data)
        self.refs: list[tuple[int, str]] | None = None
        self.fmt = self.root = None
        for bt, bd in self.blocks:
            if bt == "RERL":
                self.refs = K.parse_rerl(bd)
            elif bt == "DATA":
                self.fmt, _ver, _cm, self.root = K.decode_kv3(bd)
        if self.root is None or self.root.vtype != "object":
            raise ValueError(f"{name}: no DATA object")

    def to_bytes(self) -> bytes:
        blocks = []
        for bt, bd in self.blocks:
            if bt == "RERL":
                blocks.append(("RERL", K.build_rerl(self.refs or [])))
            elif bt == "DATA":
                blocks.append(("DATA", K.encode_kv3_v5(self.fmt, self.root, compress=True)))
            else:
                blocks.append((bt, bd))
        if self.refs and not any(bt == "RERL" for bt, _ in self.blocks):
            blocks.insert(0, ("RERL", K.build_rerl(self.refs)))
        return K.build_resource(self.hdr_ver, self.res_ver, blocks)

    # -- references
    def swap_refs(self, swaps: dict[str, str]) -> None:
        """Replace resource paths (exact, case-insensitive) in the RERL list and in the DATA strings."""
        low = {k.lower(): v for k, v in swaps.items()}
        if self.refs is not None:
            out = []
            for rid, path in self.refs:
                new = low.get(path.lower().replace("\\", "/"))
                out.append((rid_of(new), new) if new else (rid, path))
            self.refs = dedupe(out)
        K._replace_strings_recursive(self.root, swaps)

    def add_ref(self, path: str) -> None:
        refs = self.refs or []
        if all(p.lower() != path.lower() for _, p in refs):
            refs.append((rid_of(path), path))
        self.refs = sorted(refs, key=lambda r: r[1].lower())

    # -- tree access
    def section(self, key: str) -> list[K.KVValue]:
        kv = self.root.value.get(key)
        return kv.value if kv is not None and kv.vtype == "array" else []

    def items(self, key: str, cls: str) -> list[dict]:
        return [o.value for o in self.section(key) if o.vtype == "object" and _str(o.value.get("_class")) == cls]

    def init_float(self, field: int) -> dict | None:
        """The C_INIT_InitFloat writing `field` (its m_nOutputField defaults to 3, the radius)."""
        for o in self.items("m_Initializers", "C_INIT_InitFloat"):
            if _num(o.get("m_nOutputField"), 3) == field:
                return o
        warn(f"{self.name}: no C_INIT_InitFloat for field {field}")
        return None

    def renderer_with_texture(self, needle: str) -> dict | None:
        for o in self.section("m_Renderers"):
            if o.vtype != "object":
                continue
            for t in o.value.get("m_vecTexturesInput", K.KVValue("array", [])).value:
                if t.vtype == "object" and needle in _str(t.value.get("m_hTexture")).lower():
                    return o.value
        warn(f"{self.name}: no renderer with texture '{needle}'")
        return None

    def first(self, key: str, cls: str) -> dict | None:
        found = self.items(key, cls)
        if not found:
            warn(f"{self.name}: no {cls} in {key}")
        return found[0] if found else None


def rid_of(path: str) -> int:
    return K.murmurhash64b(path.lower().encode("utf-8"), 0xEDABCDEF)


def dedupe(refs):
    seen, out = set(), []
    for rid, p in refs:
        if p.lower() not in seen:
            seen.add(p.lower())
            out.append((rid, p))
    return out


# ---- value helpers ------------------------------------------------------------------------------------------
def _str(kv) -> str:
    return kv.value if kv is not None and kv.vtype == "str" else ""


def _num(kv, default=None):
    if kv is None:
        return default
    if kv.vtype in ("int16", "uint16", "int32", "uint32", "int64", "uint64", "float", "double"):
        return kv.value
    return default


def set_float(o: dict | None, key: str, val: float) -> None:
    """Set a float: a plain number, or the literal of a float-input object; added as a double when missing."""
    if o is None:
        return
    kv = o.get(key)
    if kv is None:
        o[key] = K.KVValue("double", float(val))
    elif kv.vtype == "object":
        p = kv.value
        p["m_flLiteralValue"] = K.KVValue("double", float(val))
        if _str(p.get("m_nType")) not in ("", "PF_TYPE_LITERAL"):
            p["m_nType"] = K.KVValue("str", "PF_TYPE_LITERAL")
    elif kv.vtype in ("float", "double"):
        o[key] = K.KVValue(kv.vtype, float(val), kv.flag)
    else:
        o[key] = K.KVValue("double", float(val), kv.flag)


def set_str(o: dict | None, key: str, val: str) -> None:
    if o is not None:
        o[key] = K.KVValue("str", val)


def set_int(o: dict | None, key: str, val: int) -> None:
    if o is not None:
        kv = o.get(key)
        o[key] = K.KVValue(kv.vtype if kv is not None and kv.vtype.startswith(("int", "uint")) else "int32", int(val))


def delete(o: dict | None, key: str) -> None:
    if o is not None:
        o.pop(key, None)


def set_rgb(arr: K.KVValue | None, rgb) -> None:
    """Set the first three entries of a colour array (0..255 ints, or 0..1 floats)."""
    if arr is None or arr.vtype != "array" or len(arr.value) < 3:
        return
    for i in range(3):
        old = arr.value[i]
        if old.vtype in ("float", "double"):
            arr.value[i] = K.KVValue(old.vtype, rgb[i] / 255.0 if max(rgb) > 1.5 else float(rgb[i]), old.flag)
        else:
            arr.value[i] = K.KVValue(old.vtype, int(round(rgb[i])), old.flag)


def set_colour(o: dict | None, key: str, rgb, alpha=255) -> None:
    """Set an RGB(A) colour key, creating it as int32s when missing."""
    if o is None:
        return
    kv = o.get(key)
    if kv is None or kv.vtype != "array":
        o[key] = K.KVValue("array", [K.KVValue("int32", int(c)) for c in (*rgb, alpha)])
    else:
        set_rgb(kv, rgb)


def set_colour_scale(rend: dict | None, key: str, rgb) -> None:
    """Set a renderer's literal colour input (m_vecColorScale, m_vecHeadColorScale, ...)."""
    if rend is None:
        return
    kv = rend.get(key)
    if kv is None or kv.vtype != "object":
        warn(f"no colour input {key}")
        return
    set_str(kv.value, "m_nType", "PVEC_TYPE_LITERAL_COLOR")
    set_colour(kv.value, "m_LiteralColor", rgb)


def set_random(o: dict | None, lo: float, hi: float, sign_flip: bool | None = None) -> None:
    """Set the random range of an initializer's m_InputValue (keeps its random type; literal ranges become uniform)."""
    if o is None:
        return
    p = o.get("m_InputValue")
    if p is None or p.vtype != "object":
        return
    p = p.value
    if _str(p.get("m_nType")) in ("", "PF_TYPE_LITERAL"):
        p["m_nType"] = K.KVValue("str", "PF_TYPE_RANDOM_UNIFORM")
    p["m_flRandomMin"] = K.KVValue("double", float(lo))
    p["m_flRandomMax"] = K.KVValue("double", float(hi))
    p["m_flLiteralValue"] = K.KVValue("double", float(lo))
    if sign_flip is not None:
        p["m_bHasRandomSignFlip"] = K.KVValue("bool", sign_flip)


def set_literal(o: dict | None, lit: float) -> None:
    """Make an initializer's m_InputValue a plain literal."""
    if o is None:
        return
    p = o.get("m_InputValue")
    if p is None or p.vtype != "object":
        return
    p.value["m_nType"] = K.KVValue("str", "PF_TYPE_LITERAL")
    p.value["m_flLiteralValue"] = K.KVValue("double", float(lit))


def gradient_stops(rend: dict | None) -> list[dict]:
    """Colour stops of the gradient textures (m_bReplaceTextureWithGradient) of a renderer."""
    out = []
    if rend is None:
        return out
    for t in rend.get("m_vecTexturesInput", K.KVValue("array", [])).value:
        flag = t.value.get("m_bReplaceTextureWithGradient") if t.vtype == "object" else None
        if flag is not None and flag.vtype == "bool" and flag.value:
            g = t.value.get("m_Gradient")
            if g is not None and g.vtype == "object":
                for s in g.value.get("m_Stops", K.KVValue("array", [])).value:
                    if s.vtype == "object":
                        out.append(s.value)
    return out


def profile(stops, pos: float):
    """Linear interpolation in [(position, (r, g, b)), ...]."""
    if pos <= stops[0][0]:
        return stops[0][1]
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if pos <= p1:
            t = (pos - p0) / max(p1 - p0, 1e-6)
            return tuple(a + (b - a) * t for a, b in zip(c0, c1))
    return stops[-1][1]


def new_object(**kv) -> K.KVValue:
    out = {}
    for k, v in kv.items():
        if isinstance(v, K.KVValue):
            out[k] = v
        elif isinstance(v, bool):
            out[k] = K.KVValue("bool", v)
        elif isinstance(v, int):
            out[k] = K.KVValue("int32", v)
        elif isinstance(v, float):
            out[k] = K.KVValue("double", v)
        else:
            out[k] = K.KVValue("str", str(v))
    return K.KVValue("object", out)


# ---- Skill 3 ---------------------------------------------------------------------------------------------
JUICE_BEAM = TEX + "rotten_mango_beam.vtex"
SURFER = TEX + "rotten_mango_surfer.vtex"
FRUIT_FLY = TEX + "rotten_mango_fruit_fly.vtex"
JUICE_STREAK = TEX + "rotten_mango_juice_streak.vtex"

# warm core profile across the core rope (position, colour); dark edges, amber middle
WARM_CORE = [(0.0, (0, 0, 0)), (0.033592, (0, 0, 0)), (0.167959, (40, 26, 8)), (0.418605, (255, 200, 110)),
             (0.625323, (255, 200, 110)), (0.826873, (30, 20, 6)), (0.97416, (0, 0, 0)), (1.0, (0, 0, 0))]
OLIVE_HAZE = (150, 160, 70)


def beam_fat(v: Vpcf) -> None:
    juice = v.renderer_with_texture("rotten_mango_beam")
    set_float(juice, "m_flTextureVWorldSize", 100.0)  # the art is stretched half as much
    set_colour_scale(juice, "m_vecColorScale", (255, 246, 232))  # no more darkening: the juice keeps its colours
    haze = v.renderer_with_texture("noise_voronoi")
    set_colour_scale(haze, "m_vecColorScale", (120, 132, 60))
    for s in gradient_stops(haze):
        if any(c.value > 8 for c in s.get("m_Color", K.KVValue("array", [])).value[:3]):
            set_rgb(s.get("m_Color"), OLIVE_HAZE)


def beam_core(v: Vpcf) -> None:
    core = v.renderer_with_texture("rotten_mango_beam")
    set_float(core, "m_flOverbrightFactor", 2.0)  # a warm glow, not a laser
    for s in gradient_stops(core):
        set_rgb(s.get("m_Color"), profile(WARM_CORE, _num(s.get("m_flPosition"), 0.5)))


def beam_light(v: Vpcf) -> None:
    set_colour(v.root.value, "m_ConstantColor", (255, 170, 60))


def beam_flek(v: Vpcf) -> None:
    set_colour(v.root.value, "m_ConstantColor", (230, 180, 64))
    for o in v.items("m_Initializers", "C_INIT_RandomColor"):
        set_colour(o, "m_ColorMin", (214, 150, 40))
        set_colour(o, "m_ColorMax", (240, 210, 90))


def beam_rings(v: Vpcf) -> None:
    set_colour(v.root.value, "m_ConstantColor", (196, 176, 70))
    for o in v.items("m_Operators", "C_OP_ColorInterpolate"):
        set_colour(o, "m_ColorFade", (31, 22, 8))
    rend = v.renderer_with_texture("particle_ring_wave")
    set_float(rend, "m_flOverbrightFactor", 2.0)


def beam_impact(v: Vpcf) -> None:
    set_random(v.init_float(4), -0.4, 0.4, sign_flip=False)  # the pof stays upright
    puff = v.renderer_with_texture("rotten_mango_chunks")
    flare = v.renderer_with_texture("rotten_mango_flare")
    if puff is not None:
        delete(puff, "m_nOutputBlendMode")  # default: normal alpha blending
        set_float(puff, "m_flAddSelfAmount", 0.0)
        set_float(puff, "m_flOverbrightFactor", 1.0)
        set_float(puff, "m_flRadiusScale", 1.3)
        set_colour_scale(puff, "m_vecColorScale", (255, 255, 255))
        if "m_flSelfIllumAmount" not in puff:
            src = flare.get("m_flSelfIllumAmount") if flare is not None else None
            puff["m_flSelfIllumAmount"] = copy.deepcopy(src) if src is not None else K.KVValue("double", 1.0)
            set_float(puff, "m_flSelfIllumAmount", 1.0)
    if flare is not None:
        set_float(flare, "m_flRadiusScale", 1.56)
        set_colour_scale(flare, "m_vecColorScale", (255, 190, 70))


def beam_impact_ray(v: Vpcf) -> None:
    v.swap_refs({"materials/particle/lightrays/lightray_branches.vtex": JUICE_STREAK})
    set_random(v.init_float(3), 2.25, 3.0)  # thinner: juice drops, not lightning
    rend = v.first("m_Renderers", "C_OP_RenderTrails")
    if rend is None:
        return
    delete(rend, "m_nOutputBlendMode")
    set_float(rend, "m_flOverbrightFactor", 1.0)
    set_float(rend, "m_flMaxLength", 30.0)
    set_colour_scale(rend, "m_vecHeadColorScale", (255, 236, 200))
    set_colour_scale(rend, "m_vecTailColorScale", (255, 220, 170))
    for t in rend.get("m_vecTexturesInput", K.KVValue("array", [])).value:
        ctl = t.value.get("m_TextureControls") if t.vtype == "object" else None
        if ctl is not None and ctl.vtype == "object" and "m_flFinalTextureScaleV" in ctl.value:
            set_float(ctl.value, "m_flFinalTextureScaleV", 1.0)  # the drop's round end at the head


def beam_dmg_frosty(v: Vpcf) -> None:
    v.swap_refs({TEX + "rotten_mango_chunks.vtex": FRUIT_FLY, "materials/particle/ice/ice_bits.vtex": FRUIT_FLY})
    for o in v.items("m_Initializers", "C_INIT_RandomColor"):
        set_colour(o, "m_ColorMin", (255, 255, 255))
        set_colour(o, "m_ColorMax", (255, 255, 255))
    set_random(v.init_float(4), -0.5, 0.5, sign_flip=False)  # flies stay roughly upright
    set_random(v.init_float(7), 0.95, 1.0)
    set_random(v.init_float(3), 5.5, 7.0)
    rend = v.first("m_Renderers", "C_OP_RenderSprites")
    set_float(rend, "m_flAddSelfAmount", 0.0)
    delete(rend, "m_nPerParticleAlphaReference")  # no ice "melting" dissolve on the flies
    # the age curve that drove the dissolve now fades the flies out over the last 30% of their life
    for o in v.items("m_Operators", "C_OP_SetFloat"):
        p = o.get("m_InputValue")
        if _num(o.get("m_nOutputField")) == 39 and p is not None and \
                _str(p.value.get("m_nType")) == "PF_TYPE_PARTICLE_AGE_NORMALIZED":
            p = p.value
            p["m_nMapType"] = K.KVValue("str", "PF_MAP_TYPE_REMAP")
            p["m_nInputMode"] = K.KVValue("str", "PF_INPUT_MODE_CLAMPED")
            p["m_flInput0"], p["m_flInput1"] = K.KVValue("double", 0.7), K.KVValue("double", 1.0)
            p["m_flOutput0"], p["m_flOutput1"] = K.KVValue("double", 1.0), K.KVValue("double", 0.0)
            set_int(o, "m_nOutputField", 7)
            set_str(o, "m_nSetMethod", "PARTICLE_SET_SCALE_INITIAL_VALUE")
            set_str(o, "m_nOpEndCapState", "PARTICLE_ENDCAP_ENDCAP_OFF")


def beam_parent(v: Vpcf) -> None:
    """Hang the surfing mangoes on the beam: one more child and its reference."""
    kids = v.root.value.get("m_Children")
    if kids is None or kids.vtype != "array" or not kids.value:
        warn(f"{v.name}: no m_Children, the mangoes will not show")
        return
    if any(_str(c.value.get("m_ChildRef")).lower() == MANGOS_VPCF for c in kids.value if c.vtype == "object"):
        return
    entry = copy.deepcopy(kids.value[-1])
    for k in list(entry.value):
        if k != "m_ChildRef":
            del entry.value[k]  # no delay / end cap / group flags copied from the last child
    ref = entry.value["m_ChildRef"]
    entry.value["m_ChildRef"] = K.KVValue(ref.vtype, MANGOS_VPCF, ref.flag)
    kids.value.append(entry)
    v.add_ref(MANGOS_VPCF)


def mangos_from_rings(rings: Vpcf) -> Vpcf:
    """kelvin_ice_beam_mangos: the rings' path, timing and spin, drawn as camera-facing whole mangoes."""
    v = copy.deepcopy(rings)
    v.name = "kelvin_ice_beam_mangos"
    v.swap_refs({"materials/particle/particle_ring_wave.vtex": SURFER})
    root = v.root.value
    set_colour(root, "m_ConstantColor", (255, 255, 255))
    for em in v.items("m_Emitters", "C_OP_ContinuousEmitter"):
        set_float(em, "m_flEmitRate", 5.0)  # 3 to 5 a second, or it turns into a mango rain
    set_literal(v.init_float(1), 0.85)  # lifetime: gone just after reaching the target (travel time 0.75 s)
    set_random(v.init_float(3), 15.0, 19.0)
    set_random(v.init_float(7), 1.0, 1.0)  # solid, the rings were 40-50%
    for o in v.items("m_Operators", "C_OP_InterpolateRadius"):
        set_float(o, "m_flStartScale", 0.45)
        set_float(o, "m_flEndTime", 0.35)  # full size by a third of the way
    for o in v.items("m_Operators", "C_OP_ColorInterpolate"):
        set_colour(o, "m_ColorFade", (255, 255, 255))  # do not darken
    for o in v.items("m_Operators", "C_OP_DistanceToTransform"):
        set_float(o, "m_flInputMin", 30.0)  # fade only in the last ~4 m before the target
        set_float(o, "m_flInputMax", 150.0)
    ops = root.get("m_Operators")
    if ops is not None and ops.vtype == "array" and not v.items("m_Operators", "C_OP_Decay"):
        ops.value.insert(0, new_object(_class="C_OP_Decay"))
    rend = v.renderer_with_texture("rotten_mango_surfer")
    if rend is not None:
        delete(rend, "m_nOutputBlendMode")  # default: normal alpha blending
        delete(rend, "m_nOrientationType")  # default: facing the camera
        set_float(rend, "m_flAddSelfAmount", 0.0)
        set_float(rend, "m_flOverbrightFactor", 1.0)
    return v


SKILL3 = {
    "kelvin_ice_beam.vpcf_c": beam_parent,
    "kelvin_ice_beam_fat.vpcf_c": beam_fat,
    "kelvin_ice_beam_core.vpcf_c": beam_core,
    "kelvin_ice_beam_light.vpcf_c": beam_light,
    "kelvin_ice_beam_flek.vpcf_c": beam_flek,
    "kelvin_ice_beam_rings.vpcf_c": beam_rings,
    "kelvin_ice_beam_impact.vpcf_c": beam_impact,
    "kelvin_ice_beam_impact_ray.vpcf_c": beam_impact_ray,
    "ice_beam_dmg_frosty.vpcf_c": beam_dmg_frosty,
}


# ---- Skill 1 ---------------------------------------------------------------------------------------------
DROP = TEX + "mango_juice_drop.vtex"
CROWN = TEX + "mango_juice_crown.vtex"
DROP_TINT = ((255, 228, 200), (255, 255, 255))  # near white: the drop art keeps its colours, with a little variety


def quiet_init_float(v: Vpcf, field: int) -> dict | None:
    for o in v.items("m_Initializers", "C_INIT_InitFloat"):
        if _num(o.get("m_nOutputField"), 3) == field:
            return o
    return None


def set_vec_literal(o: dict | None, key: str, xyz) -> None:
    """Set a vector (m_Gravity, ...): a plain [x, y, z], or a vector input object's m_vLiteralValue."""
    kv = o.get(key) if o is not None else None
    if kv is not None and kv.vtype == "array" and len(kv.value) == 3:
        for i in range(3):
            old = kv.value[i]
            kv.value[i] = K.KVValue(old.vtype if old.vtype in ("float", "double") else "double", float(xyz[i]), old.flag)
        return
    if kv is None or kv.vtype != "object":
        warn(f"no vector input {key}")
        return
    set_str(kv.value, "m_nType", "PVEC_TYPE_LITERAL")
    lit = kv.value.get("m_vLiteralValue")
    if lit is not None and lit.vtype == "array" and len(lit.value) == 3:
        for i in range(3):
            lit.value[i] = K.KVValue(lit.value[i].vtype if lit.value[i].vtype in ("float", "double") else "double",
                                     float(xyz[i]), lit.value[i].flag)
    else:
        kv.value["m_vLiteralValue"] = K.KVValue("array", [K.KVValue("double", float(c)) for c in xyz])


def set_emit_count(v: Vpcf, n: float) -> None:
    for em in v.items("m_Emitters", "C_OP_InstantaneousEmitter"):
        p = em.get("m_nParticlesToEmit")
        if p is not None and p.vtype == "object":
            p.value["m_nType"] = K.KVValue("str", "PF_TYPE_LITERAL")
            p.value["m_flLiteralValue"] = K.KVValue("double", float(n))
        else:
            em["m_nParticlesToEmit"] = K.KVValue("int32", int(n))


def ensure_float_input(rend: dict | None, key: str, val: float) -> None:
    """Set a renderer float input; when it is missing, make it from a copy of another float input of the same
    renderer, so it has the full input layout (falls back to a plain number)."""
    if rend is None:
        return
    if key not in rend:
        for src in ("m_flAddSelfAmount", "m_flOverbrightFactor", "m_flSelfIllumAmount", "m_flRadiusScale",
                    "m_flAlphaScale"):
            s = rend.get(src)
            if s is not None and s.vtype == "object":
                rend[key] = copy.deepcopy(s)
                break
    set_float(rend, key, val)


def gradient_vec_stops(o: dict | None) -> list[dict]:
    """Colour stops of a C_OP_SetVec gradient input."""
    p = o.get("m_InputValue") if o is not None else None
    g = p.value.get("m_Gradient") if p is not None and p.vtype == "object" else None
    if g is None or g.vtype != "object":
        return []
    return [s.value for s in g.value.get("m_Stops", K.KVValue("array", [])).value if s.vtype == "object"]


def recolour_stops(stops: list[dict], prof) -> None:
    for s in stops:
        set_rgb(s.get("m_Color"), profile(prof, _num(s.get("m_flPosition"), 0.5)))


def juice_drops(v: Vpcf, alpha=None, radius=None, life=None) -> None:
    """Sprites that now draw the juice drop: one frame, near-white particle colours, upright (the highlight stays
    up), normal alpha blending with only a touch of glow."""
    for o in v.items("m_Initializers", "C_INIT_RandomSequence"):
        set_int(o, "m_nSequenceMax", 0)
        if "m_nSequenceMin" in o:
            set_int(o, "m_nSequenceMin", 0)
    for o in v.items("m_Initializers", "C_INIT_RandomColor"):
        set_colour(o, "m_ColorMin", DROP_TINT[0])
        set_colour(o, "m_ColorMax", DROP_TINT[1])
    roll = quiet_init_float(v, 4)
    if roll is not None:
        set_literal(roll, 0.0)
    spin = quiet_init_float(v, 5)
    if spin is not None:
        set_literal(spin, 0.0)
    for o in v.items("m_Operators", "C_OP_RampScalarSpline"):
        if _num(o.get("m_nField"), -1) == 4:
            set_float(o, "m_RateMin", 0.0)
            set_float(o, "m_RateMax", 0.0)
    for o in v.items("m_Operators", "C_OP_ColorInterpolate"):
        set_colour(o, "m_ColorFade", (236, 190, 150))  # a little deeper as they fall, not olive
    if alpha:
        set_random(v.init_float(7), *alpha)
    if radius:
        set_random(v.init_float(3), *radius)
    if life:
        set_random(v.init_float(1), *life)
    rend = v.first("m_Renderers", "C_OP_RenderSprites")
    delete(rend, "m_nOutputBlendMode")  # default: normal alpha blending
    ensure_float_input(rend, "m_flAddSelfAmount", 0.1)
    ensure_float_input(rend, "m_flOverbrightFactor", 1.0)
    ensure_float_input(rend, "m_flSelfIllumAmount", 0.85)


def grenade_flek(v: Vpcf) -> None:
    """The burst's flying bits: juice drops instead of ice flakes (same launch, gravity and fade)."""
    v.swap_refs({"materials/particle/impact/fleks3.vtex": DROP})
    juice_drops(v, radius=(4.0, 7.0))


def grenade_snow_bits(v: Vpcf) -> None:
    """The small bits that hang in the air: little drops that fall (gravity -150 -> -600)."""
    v.swap_refs({"materials/particles/environment/snow_1.vtex": DROP})
    juice_drops(v, radius=(2.0, 3.5))
    set_vec_literal(v.first("m_Operators", "C_OP_BasicMovement"), "m_Gravity", (0.0, 0.0, -600.0))


def grenade_snow(v: Vpcf) -> None:
    """The star sparkles go (a juice burst has no snow)."""
    set_emit_count(v, 0)


def grenade_wall(v: Vpcf) -> None:
    """The edge band: a crown of juice (mango_juice_crown) on the same ring, solid, in the art's own colours,
    rising from 30% to its full height in the first moment."""
    v.swap_refs({"materials/particle/noise/noise_voronoi_large_trans.vtex": CROWN})
    rend = v.renderer_with_texture("mango_juice_crown")
    if rend is None:
        return
    layers = rend.get("m_vecTexturesInput")
    if layers is not None and layers.vtype == "array" and layers.value:
        first = layers.value[0]
        if first.vtype == "object":
            first.value.pop("m_TextureControls", None)  # no scrolling: the crown would slide off the band
            first.value.pop("m_nTextureBlendMode", None)
        layers.value[:] = [first]  # no second voronoi (ice noise) and no gradient mask: the art has its own edges
    set_colour(v.root.value, "m_ConstantColor", (255, 255, 255))
    delete(v.root.value, "m_nConstantSequenceNumber")
    set_float(rend, "m_flOverbrightFactor", 1.2)
    set_random(v.init_float(7), 0.92, 1.0)
    grow_in(v, 0.06, 0.3)  # the band is centred on the ground, so a wider rope = a taller crown: it splashes up


def grow_in(v: Vpcf, end: float, start_scale: float) -> None:
    """Adds a radius ramp (start_scale -> 1 over the first `end` of each particle's life) right after Decay,
    unless the system already has one."""
    ops = v.root.value.get("m_Operators")
    if ops is None or ops.vtype != "array" or v.items("m_Operators", "C_OP_InterpolateRadius"):
        return
    ramp = new_object(_class="C_OP_InterpolateRadius", m_flStartTime=0.0, m_flEndTime=end, m_flStartScale=start_scale,
                      m_flEndScale=1.0, m_bEaseInAndOut=True)
    at = next((i + 1 for i, o in enumerate(ops.value) if o.vtype == "object" and _str(o.value.get("_class")) == "C_OP_Decay"), 0)
    ops.value.insert(at, ramp)


def grenade_ground_proj(v: Vpcf) -> None:
    """The puddle decal: stronger (the new art is the whole area and has its own transparency) and it splashes out
    from 40% to the full area in the first moment."""
    set_random(v.init_float(7), 0.82, 0.92)
    grow_in(v, 0.07, 0.4)


def _random_colour(v: Vpcf, lo, hi) -> None:
    for o in v.items("m_Initializers", "C_INIT_RandomColor"):
        set_colour(o, "m_ColorMin", lo)
        set_colour(o, "m_ColorMax", hi)


def grenade_smoke(v: Vpcf) -> None:
    _random_colour(v, (255, 178, 86), (240, 140, 46))  # orange, not olive
    for s in gradient_stops(v.first("m_Renderers", "C_OP_RenderSprites")):
        if _num(s.get("m_flPosition"), 1.0) < 0.5:
            set_rgb(s.get("m_Color"), (255, 206, 150))


def grenade_healing_smoke(v: Vpcf) -> None:
    _random_colour(v, (255, 214, 140), (255, 192, 104))
    for s in gradient_stops(v.first("m_Renderers", "C_OP_RenderSprites")):
        if _num(s.get("m_flPosition"), 1.0) < 0.5:
            set_rgb(s.get("m_Color"), (255, 226, 170))


def grenade_atmospheric(v: Vpcf) -> None:
    _random_colour(v, (255, 214, 120), (255, 150, 40))
    for o in v.items("m_Operators", "C_OP_ColorInterpolate"):
        set_colour(o, "m_ColorFade", (235, 120, 25))


def grenade_trail(v: Vpcf) -> None:
    """The projectile's trail: thinner (20 -> 12) and juice orange from end to end."""
    set_float(v.root.value, "m_flConstantRadius", 12.0)
    for o in v.items("m_Operators", "C_OP_SetVec"):
        recolour_stops(gradient_vec_stops(o), [(0.0, (255, 222, 150)), (0.49, (255, 150, 30)), (1.0, (215, 85, 10))])


def grenade_trail_erode(v: Vpcf) -> None:
    for o in v.items("m_Operators", "C_OP_SetVec"):
        recolour_stops(gradient_vec_stops(o), [(0.0, (255, 200, 110)), (0.74, (150, 60, 8)), (1.0, (60, 22, 3))])


def grenade_mist(v: Vpcf) -> None:
    """The mist behind the projectile becomes drops of juice falling off the mango (gravity -10 -> -400)."""
    v.swap_refs({"materials/particle/smoke1/smoke1.vtex": DROP})
    juice_drops(v, alpha=(0.85, 1.0), radius=(1.8, 3.0), life=(0.55, 0.8))
    set_vec_literal(v.first("m_Operators", "C_OP_BasicMovement"), "m_Gravity", (0.0, 0.0, -400.0))
    for em in v.items("m_Emitters", "C_OP_ContinuousEmitter"):
        set_float(em, "m_flEmitRate", 30.0)


def grenade_preview_mist(v: Vpcf) -> None:
    """While aiming: a few drops dripping off the mango in the hand."""
    v.swap_refs({"materials/particle/smoke1/smoke1.vtex": DROP})
    juice_drops(v, alpha=(0.85, 1.0), radius=(1.4, 2.2), life=(0.6, 0.8))
    set_vec_literal(v.first("m_Operators", "C_OP_BasicMovement"), "m_Gravity", (0.0, 0.0, -400.0))
    for em in v.items("m_Emitters", "C_OP_ContinuousEmitter"):
        set_float(em, "m_flEmitRate", 5.0)


SKILL1 = {
    "kelvin_ice_grenade_explode_flek_v2.vpcf_c": grenade_flek,
    "kelvin_ice_grenade_explode_flek.vpcf_c": grenade_flek,
    "kelvin_ice_grenade_explode_snow_bits_v2.vpcf_c": grenade_snow_bits,
    "kelvin_ice_grenade_explode_snow_v2.vpcf_c": grenade_snow,
    "kelvin_ice_grenade_explode_wall_v2.vpcf_c": grenade_wall,
    "kelvin_ice_grenade_explode_ground_proj.vpcf_c": grenade_ground_proj,
    "kelvin_ice_grenade_explode_smoke.vpcf_c": grenade_smoke,
    "kelvin_ice_grenade_explode_healing_smoke.vpcf_c": grenade_healing_smoke,
    "kelvin_ice_grenade_explode_atmospheric.vpcf_c": grenade_atmospheric,
    "kelvin_ice_grenade_explode_atmospheric_downwards.vpcf_c": grenade_atmospheric,
    "kelvin_ice_grenade_projectile_trail.vpcf_c": grenade_trail,
    "kelvin_ice_grenade_projectile_trail_erode.vpcf_c": grenade_trail_erode,
    "kelvin_ice_grenade_projectile_mist.vpcf_c": grenade_mist,
    "kelvin_ice_grenade_preview_mist.vpcf_c": grenade_preview_mist,
}
# ---- Skill 2 ---------------------------------------------------------------------------------------------
TWIG = TEX + "mango_leaf_sheet.vtex"  # frame 0 a green twig, frame 1 a twig with young copper leaves
LEAF = TEX + "mango_leaf_fall.vtex"  # frame 0 a green mango leaf, frame 1 one going yellow
HANGING = "models/abilities/kelvin_hanging_mango.vmdl"
SMOKE = "materials/particle/smoke1/smoke1.vtex"
FLEKS = "materials/particle/impact/fleks3.vtex"
WHITE = (255, 255, 255)
LEAF_FADE = [(0.0, 0.0), (0.1, 1.0), (0.78, 1.0), (1.0, 0.0)]  # quick in, hold, out at the end
EDGES = (0.2, 1.0, 0.0)  # spawn bias in the piece's own frame: mostly sideways, so on the two edges of the path


def _float_inputs(o: dict, skip: str = ""):
    return [v for k, v in o.items() if k != skip and v.vtype == "object" and _str(v.value.get("m_nType")).startswith("PF_TYPE")]


def set_cp_float(o: dict | None, key: str, mult: float, cp: int = 1, comp: int = 0) -> None:
    """Make a float input read CP<cp> component <comp> times `mult` (CP1 x is the path's width). A missing key is made
    from a copy of another float input of the same object, so it has the full input layout."""
    if o is None:
        return
    kv = o.get(key)
    if kv is None or kv.vtype != "object":
        src = _float_inputs(o, key)
        if not src:
            warn(f"no float input to copy for {key}")
            return
        kv = copy.deepcopy(src[0])
        o[key] = kv
    p = kv.value
    p["m_nType"] = K.KVValue("str", "PF_TYPE_CONTROL_POINT_COMPONENT")
    p["m_nMapType"] = K.KVValue("str", "PF_MAP_TYPE_MULT")
    set_int(p, "m_nControlPoint", cp)
    set_int(p, "m_nVectorComponent", comp)
    p["m_flMultFactor"] = K.KVValue("double", float(mult))


def set_float_lit(o: dict | None, key: str, val: float) -> None:
    """Set a float input to a literal; a missing key is made from a copy of another float input of the object."""
    if o is None:
        return
    if key not in o:
        src = _float_inputs(o, key)
        if src:
            o[key] = copy.deepcopy(src[0])
    set_float(o, key, val)
    kv = o.get(key)
    if kv is not None and kv.vtype == "object":
        kv.value["m_nMapType"] = K.KVValue("str", "PF_MAP_TYPE_DIRECT")


def set_uniform(o: dict | None, lo: float, hi: float, sign_flip: bool | None = None) -> None:
    """An initializer's m_InputValue becomes a plain uniform random range (no bias)."""
    p = o.get("m_InputValue") if o is not None else None
    if p is None or p.vtype != "object":
        return
    p.value["m_nType"] = K.KVValue("str", "PF_TYPE_RANDOM_UNIFORM")
    set_random(o, lo, hi, sign_flip)


def set_curve(o: dict | None, pts) -> None:
    """Replace the curve of a C_OP_SetFloat (age -> value) with straight segments through [(x, y), ...]: linear
    tangents, each slope that of the segment it belongs to (as Valve's files store linear keys), so no overshoot."""
    p = o.get("m_InputValue") if o is not None else None
    curve = p.value.get("m_Curve") if p is not None and p.vtype == "object" else None
    if curve is None or curve.vtype != "object":
        warn("no curve to replace")
        return
    spl, tan = curve.value.get("m_spline"), curve.value.get("m_tangents")
    if spl is None or not spl.value or tan is None or not tan.value:
        warn("empty curve")
        return
    seg = [(y1 - y0) / max(x1 - x0, 1e-6) for (x0, y0), (x1, y1) in zip(pts, pts[1:])]
    tpl_pt, tpl_tan = spl.value[0], tan.value[0]
    new_pts, new_tan = [], []
    for i, (x, y) in enumerate(pts):
        pt = copy.deepcopy(tpl_pt)
        s_in = seg[i - 1] if i > 0 else 0.0
        s_out = seg[i] if i < len(seg) else 0.0
        for key, val in (("x", x), ("y", y), ("m_flSlopeIncoming", s_in), ("m_flSlopeOutgoing", s_out)):
            pt.value[key] = K.KVValue("double", float(val))
        tg = copy.deepcopy(tpl_tan)
        tg.value["m_nIncomingTangent"] = K.KVValue("str", "CURVE_TANGENT_LINEAR")
        tg.value["m_nOutgoingTangent"] = K.KVValue("str", "CURVE_TANGENT_LINEAR")
        new_pts.append(pt)
        new_tan.append(tg)
    spl.value[:] = new_pts
    tan.value[:] = new_tan
    dmax = curve.value.get("m_vDomainMaxs")
    if dmax is not None and dmax.vtype == "array" and len(dmax.value) == 2:
        dmax.value[1] = K.KVValue("double", float(max(1.0, max(y for _, y in pts))))


def age_curve(v: Vpcf, field: int) -> dict | None:
    """The C_OP_SetFloat that drives `field` from the particle's normalised age."""
    for o in v.items("m_Operators", "C_OP_SetFloat"):
        p = o.get("m_InputValue")
        if _num(o.get("m_nOutputField"), 3) == field and p is not None and p.vtype == "object" and \
                _str(p.value.get("m_nType")) == "PF_TYPE_PARTICLE_AGE_NORMALIZED":
            return o
    return None


def drop_radius_growth(v: Vpcf) -> None:
    """Delete the age -> radius curves (smoke puffs grow; leaves keep their size)."""
    ops = v.root.value.get("m_Operators")
    if ops is None or ops.vtype != "array":
        return
    ops.value[:] = [o for o in ops.value if not (
        o.vtype == "object" and _str(o.value.get("_class")) == "C_OP_SetFloat" and _num(o.value.get("m_nOutputField"), 3) == 3
        and _str(o.value.get("m_InputValue", K.KVValue("object", {})).value.get("m_nType")) == "PF_TYPE_PARTICLE_AGE_NORMALIZED")]


def set_emit_range(v: Vpcf, lo: int, hi: int) -> None:
    """A random count for the instantaneous emitters (a plain number becomes a uniform range)."""
    for em in v.items("m_Emitters", "C_OP_InstantaneousEmitter"):
        p = em.get("m_nParticlesToEmit")
        if p is not None and p.vtype == "object":
            p.value["m_nType"] = K.KVValue("str", "PF_TYPE_RANDOM_UNIFORM")
            p.value["m_flRandomMin"] = K.KVValue("double", float(lo))
            p.value["m_flRandomMax"] = K.KVValue("double", float(hi))
            p.value["m_flLiteralValue"] = K.KVValue("double", float(lo))
        else:
            em["m_nParticlesToEmit"] = K.KVValue("int32", int(round((lo + hi) / 2)))


def sphere(v: Vpcf) -> dict | None:
    return v.first("m_Initializers", "C_INIT_CreateWithinSphereTransform")


def on_edges(sph: dict | None, r_min: float, r_max: float) -> None:
    """Spawn on the two edges of the piece: a ring of CP1 x [r_min, r_max] squashed along the path, in the piece's
    own frame (the path's direction)."""
    set_cp_float(sph, "m_fRadiusMin", r_min)
    set_cp_float(sph, "m_fRadiusMax", r_max)
    set_vec_literal(sph, "m_vecDistanceBias", EDGES)
    if sph is not None:
        sph["m_bLocalCoords"] = K.KVValue("bool", True)


def leaf_particles(v: Vpcf, radius, spin=None, alpha=1.0) -> None:
    """Particles that now draw a leaf or a twig: one of the 2 frames, white (the art keeps its colours), a size,
    any roll, solid."""
    for o in v.items("m_Initializers", "C_INIT_RandomSequence"):
        if "m_nSequenceMin" in o:
            set_int(o, "m_nSequenceMin", 0)
        set_int(o, "m_nSequenceMax", 1)
    _random_colour(v, WHITE, WHITE)
    if "m_ConstantColor" in v.root.value:
        set_colour(v.root.value, "m_ConstantColor", WHITE)
    set_uniform(v.init_float(3), *radius)
    a = quiet_init_float(v, 7)
    if a is not None:
        set_literal(a, alpha)
    roll = quiet_init_float(v, 4)
    if roll is not None:
        set_uniform(roll, 0.0, 360.0)
    s = quiet_init_float(v, 5)
    if s is not None and spin is not None:
        set_uniform(s, *spin, sign_flip=True)


def leaf_renderer(rend: dict | None, selfillum: float | None = None) -> None:
    """A sprite renderer drawing the leaf art as it is: its first texture only (no smoke channel mix, gradient or
    noise layers), normal alpha blending, no added glow, no extra size."""
    if rend is None:
        return
    layers = rend.get("m_vecTexturesInput")
    if layers is not None and layers.vtype == "array" and layers.value:
        first = layers.value[0]
        if first.vtype == "object":
            for key in ("m_nTextureChannels", "m_nTextureBlendMode", "m_nTextureType", "m_TextureControls"):
                first.value.pop(key, None)
        layers.value[:] = [first]
    delete(rend, "m_nOutputBlendMode")  # default: normal alpha blending
    for key, val in (("m_flAddSelfAmount", 0.0), ("m_flOverbrightFactor", 1.0), ("m_flRadiusScale", 1.0),
                     ("m_flAnimationRate", 0.0)):
        if key in rend:
            set_float(rend, key, val)
    if selfillum is not None:
        ensure_float_input(rend, "m_flSelfIllumAmount", selfillum)


def path_hanging_mangoes(v: Vpcf) -> None:
    """thinker_icicle: two clusters of hanging mangoes (mango_hanging.py) under each piece, near its edges, instead
    of up to 5 icicles; they still grow in over their first second and shrink away at the end."""
    v.swap_refs({"models/abilities/ice_path_icicle.vmdl": HANGING})
    set_int(v.root.value, "m_nMaxParticles", 2)
    sph = sphere(v)
    set_cp_float(sph, "m_fRadiusMin", 0.45)
    set_cp_float(sph, "m_fRadiusMax", 0.85)
    set_vec_literal(sph, "m_vecDistanceBias", (0.35, 1.0, 0.0))  # toward the edges, so they show from the side
    set_uniform(v.init_float(3), 0.85, 1.1)  # the model's scale (the icicles went 0.5 to 2)
    _random_colour(v, WHITE, WHITE)
    rend = v.first("m_Renderers", "C_OP_RenderModels")
    delete(rend, "m_nSubModelField")  # one model, no icicle variants
    delete(rend, "m_MaterialVars")  # the icicles' alpha-test fade: the mango's material is solid


def path_twig_tufts(v: Vpcf) -> None:
    """thinker_crystal: 4-6 twigs (mango_leaf_sheet) standing out of the two edges of each piece, facing outwards and
    a little up. Their facing comes from the spawn's outward speed plus the existing upward noise (nothing moves:
    the system has no movement operator)."""
    set_emit_range(v, 4, 6)  # 2-4 crystals -> 4-6 twigs: the branch looks loaded
    sph = sphere(v)
    on_edges(sph, 0.85, 1.05)
    set_float_lit(sph, "m_fSpeedMin", 40.0)
    set_float_lit(sph, "m_fSpeedMax", 40.0)
    noise = v.first("m_Initializers", "C_INIT_InitialVelocityNoise")
    set_vec_literal(noise, "m_vecOutputMin", (-14.0, -14.0, 10.0))
    set_vec_literal(noise, "m_vecOutputMax", (14.0, 14.0, 26.0))
    leaf_particles(v, radius=(13.0, 17.0))  # x2 over the piece's first second (the size curve stays)
    leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.12)


def path_falling_leaves(v: Vpcf) -> None:
    """thinker_smoke: mango leaves falling off the two edges (the mist's own gravity and drag), tumbling."""
    v.swap_refs({SMOKE: LEAF})
    on_edges(sphere(v), 0.85, 1.02)
    leaf_particles(v, radius=(4.0, 7.0), spin=(60.0, 180.0))
    drop_radius_growth(v)
    set_curve(age_curve(v, 7), LEAF_FADE)
    leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.15)


def ground_swept_leaves(v: Vpcf) -> None:
    """ground_thinker_smoke: a few leaves swept along the ground under the path (the mist's slow drift and rise)."""
    v.swap_refs({SMOKE: LEAF})
    leaf_particles(v, radius=(3.5, 6.0), spin=(90.0, 240.0))
    drop_radius_growth(v)
    set_curve(age_curve(v, 7), [(0.0, 0.0), (0.12, 1.0), (0.75, 1.0), (1.0, 0.0)])
    leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.12)


def path_drifting_leaves(v: Vpcf) -> None:
    """thinker_flek: leaves drifting off the path on the existing curl noise, falling slowly (gravity -300 -> -60)."""
    v.swap_refs({FLEKS: LEAF})
    leaf_particles(v, radius=(3.5, 5.5))
    set_vec_literal(v.first("m_Operators", "C_OP_BasicMovement"), "m_Gravity", (0.0, 0.0, -60.0))
    leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.2)


def path_leaf_burst(v: Vpcf) -> None:
    """thinker_flek_burst: a handful of leaves popping out when a piece is made (20 flakes -> 14 leaves)."""
    v.swap_refs({FLEKS: LEAF})
    set_emit_count(v, 14)
    leaf_particles(v, radius=(4.0, 6.5))
    leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.25)


def ground_leaf_litter(v: Vpcf) -> None:
    """ground_thinker_frost: leaves lying on the ground under the path instead of frost (6 instead of 4, smaller),
    without the snowflake normal map and the noise layer."""
    v.swap_refs({TWIG: LEAF, "materials/particle/snowflake/snowflake_color.vtex": LEAF})
    set_emit_count(v, 6)
    for o in v.items("m_Initializers", "C_INIT_InitFloat"):
        p = o.get("m_InputValue")
        if _num(o.get("m_nOutputField"), 3) == 3 and _str(o.get("m_nSetMethod")) == "PARTICLE_SET_SCALE_INITIAL_VALUE" \
                and p is not None and p.vtype == "object":
            p.value["m_flMultFactor"] = K.KVValue("double", 0.22)  # CP1 x 0.5 -> x 0.22: leaf size, not frost
    leaf_particles(v, radius=(0.6, 1.0))  # times the width above
    _random_colour(v, (226, 226, 226), WHITE)
    leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.1)


def feet_leaves(v: Vpcf) -> None:
    """buff_smoke_ground: leaves kicked up at the rider's feet instead of dust (30 -> 12 a second), arcing down."""
    v.swap_refs({SMOKE: LEAF})
    for em in v.items("m_Emitters", "C_OP_ContinuousEmitter"):
        set_float(em, "m_flEmitRate", 12.0)
    leaf_particles(v, radius=(3.0, 4.5), spin=(90.0, 240.0))
    drop_radius_growth(v)
    set_curve(age_curve(v, 7), [(0.0, 0.0), (0.06, 1.0), (0.7, 1.0), (1.0, 0.0)])
    set_vec_literal(v.first("m_Operators", "C_OP_BasicMovement"), "m_Gravity", (0.0, 0.0, -250.0))
    leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.2)


def rider_leaf_bits(swapped: str, radius):
    def fn(v: Vpcf) -> None:
        v.swap_refs({swapped: LEAF})
        leaf_particles(v, radius=radius)
        leaf_renderer(v.first("m_Renderers", "C_OP_RenderSprites"), selfillum=0.2)
    fn.__doc__ = f"Leaves instead of {swapped.rsplit('/', 1)[-1]} (radius {radius[0]}-{radius[1]})."
    return fn


def rider_streak(v: Vpcf) -> None:
    """buff_streak: the speed lines go leaf green to cream."""
    _random_colour(v, (120, 190, 80), (236, 200, 110))
    for o in v.items("m_Operators", "C_OP_ColorInterpolate"):
        set_colour(o, "m_ColorFade", (196, 168, 100))


def beige_dust(alpha):
    def fn(v: Vpcf) -> None:
        if "m_ConstantColor" in v.root.value:
            set_colour(v.root.value, "m_ConstantColor", (240, 230, 206))
        _random_colour(v, (226, 214, 188), (210, 196, 168))
        for o in v.items("m_Operators", "C_OP_ColorInterpolate"):
            set_colour(o, "m_ColorFade", (222, 208, 180))
        set_random(quiet_init_float(v, 7), *alpha)
    fn.__doc__ = f"Light beige dust at about half its opacity (alpha {alpha[0]}-{alpha[1]})."
    return fn


def path_body_tint(v: Vpcf) -> None:
    """thinker_model / buff_model (the path's body): near white, so the bark keeps its colours."""
    _random_colour(v, (240, 232, 220), WHITE)


def path_decal(v: Vpcf) -> None:
    """thinker_proj: the soft blob on the piece in a light warm tone instead of green."""
    set_colour(v.root.value, "m_ConstantColor", (255, 240, 220))


def ground_decal(v: Vpcf) -> None:
    """ground_thinker_proj: the branch's shade on the ground, dark brown-olive."""
    set_colour(v.root.value, "m_ConstantColor", (255, 240, 220))
    _random_colour(v, (96, 84, 60), (84, 74, 54))


def path_twinkle(v: Vpcf) -> None:
    """thinker_crystal_twinkle: warm sun glints instead of green ones."""
    _random_colour(v, (255, 210, 120), (255, 226, 150))


SKILL2 = {
    "kelvin_ice_path_thinker_icicle.vpcf_c": path_hanging_mangoes,
    "kelvin_ice_path_thinker_crystal.vpcf_c": path_twig_tufts,
    "kelvin_ice_path_thinker_smoke.vpcf_c": path_falling_leaves,
    "kelvin_ice_path_ground_thinker_smoke.vpcf_c": ground_swept_leaves,
    "kelvin_ice_path_thinker_flek.vpcf_c": path_drifting_leaves,
    "kelvin_ice_path_thinker_flek_burst.vpcf_c": path_leaf_burst,
    "kelvin_ice_path_ground_thinker_frost.vpcf_c": ground_leaf_litter,
    "kelvin_ice_path_buff_smoke_ground.vpcf_c": feet_leaves,
    "kelvin_ice_path_buff_chunks.vpcf_c": rider_leaf_bits(FLEKS, (3.0, 4.5)),
    "kelvin_ice_path_buff_snow.vpcf_c": rider_leaf_bits(FLEKS, (3.0, 5.0)),
    "kelvin_ice_path_buff_ice.vpcf_c": rider_leaf_bits("materials/particle/crystal/crystal.vtex", (4.0, 6.0)),
    "kelvin_ice_path_buff_streak.vpcf_c": rider_streak,
    "kelvin_ice_path_buff_smoke.vpcf_c": beige_dust((0.4, 0.5)),
    "kelvin_ice_path_thinker_smoke_start.vpcf_c": beige_dust((0.06, 0.16)),
    "kelvin_ice_path_thinker_model.vpcf_c": path_body_tint,
    "kelvin_ice_path_buff_model.vpcf_c": path_body_tint,
    "kelvin_ice_path_thinker_proj.vpcf_c": path_decal,
    "kelvin_ice_path_ground_thinker_proj.vpcf_c": ground_decal,
    "kelvin_ice_path_thinker_crystal_twinkle.vpcf_c": path_twinkle,
}
# ---- Skill 4: the ult ----------------------------------------------------------------------------------------
DOME_MODEL: str | None = None  # set by build_abilities.build_skill_4 when the double shell (mango_dome.py) is built
SPHERE = "models/particle/aligned_sphere_fx_model.vmdl"


def dome_model(v: Vpcf) -> None:
    """kelvin_ice_dome_particle_model: the double-shell model, each shell with its own material (the mango skin
    outside, the arena of mango trees inside), instead of the sphere with ice_dome.vmat forced on it."""
    if not DOME_MODEL:
        return
    v.swap_refs({SPHERE: DOME_MODEL})
    rend = v.first("m_Renderers", "C_OP_RenderModels")
    if rend is not None and "m_hOverrideMaterial" not in rend:
        warn(f"{v.name}: no m_hOverrideMaterial to remove")
    delete(rend, "m_hOverrideMaterial")


def dome_frost(v: Vpcf) -> None:
    """kelvin_ice_dome_particle_frost: 16 small, faint juice drops on the shell instead of 40 big ones."""
    set_int(v.root.value, "m_nMaxParticles", 16)
    set_emit_count(v, 16)
    set_uniform(v.init_float(3), 25.0, 45.0)  # was 75-150 (4-8 m across)
    set_random(v.init_float(7), 0.04, 0.10)  # was 0.2-0.59


def dome_light(v: Vpcf) -> None:
    """kelvin_ice_dome_particle_light: a soft warm white, a little weaker, instead of strong orange."""
    set_colour(v.root.value, "m_ConstantColor", (255, 214, 160))
    set_float(v.first("m_Renderers", "C_OP_RenderStandardLight"), "m_flIntensity", 3.0)


def dome_band(v: Vpcf) -> None:
    """kelvin_ice_dome_particle_aoe_ring: the glowing band at the base stays, a third less bright."""
    set_float(v.first("m_Renderers", "C_OP_RenderRopes"), "m_flOverbrightFactor", 6.5)


def dome_darken(v: Vpcf) -> None:
    """kelvin_ice_dome_particle_proj: the floor inside the dome is darkened half as much."""
    set_literal(v.init_float(7), 0.08)


SKILL4 = {
    "kelvin_ice_dome_particle_model.vpcf_c": dome_model,
    "kelvin_ice_dome_particle_frost.vpcf_c": dome_frost,
    "kelvin_ice_dome_particle_light.vpcf_c": dome_light,
    "kelvin_ice_dome_particle_aoe_ring.vpcf_c": dome_band,
    "kelvin_ice_dome_particle_proj.vpcf_c": dome_darken,
}

EDITS = {**SKILL1, **SKILL2, **SKILL3, **SKILL4}


def apply(name: str, data: bytes) -> tuple[bytes, list[tuple[str, bytes]]]:
    """Edit one recoloured particle system. Returns its new bytes and any extra files [(path, bytes)] made from it."""
    name = name.lower()
    extra: list[tuple[str, bytes]] = []
    fn = EDITS.get(name)
    if fn is None:
        return data, extra
    v = Vpcf(data, name)
    if name == "kelvin_ice_beam_rings.vpcf_c":
        extra.append((MANGOS_VPCF + "_c", mangos_from_rings(v).to_bytes()))
    fn(v)
    return v.to_bytes(), extra
