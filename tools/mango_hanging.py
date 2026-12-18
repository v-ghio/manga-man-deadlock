"""Skill 2's "galho carregado": the icicles under the ice path become mangoes hanging from the branch.

kelvin_ice_path_thinker_icicle draws up to 5 icicles under each piece of the path (C_OP_RenderModels, upright with a
random turn, grown in over their first second). particle_tweaks points it at this model instead, two per piece, near
the edges: a woody stalk from the underside of the path, a pair of leaves at its knot and two mangoes hanging from it,
one big and ripe and one a little smaller. The mesh is kept light (about 2,000 triangles), as there are dozens along
a long path.

The model is built like the grenade (mango_grenade.py): the same old-style one-mesh model file, a copy of
kelvin_fx_bomb_model.vmdl_c with the mesh swapped and a new name, and the same material and texture (the backpack's
UV layout, so the skin, stalk and leaves come from the grenade's colour map). Its origin is the top of the stalk,
where it hangs from the path, and it hangs down -z; 1 unit = 2.54 cm.
"""

from __future__ import annotations

import numpy as np

import mango_grenade
import mango_pack_geom as mg

MODEL = "models/abilities/kelvin_hanging_mango.vmdl"
MATERIAL = mango_grenade.MATERIAL

STALK = [(0.0, 0.0, 0.8), (0.15, 0.1, -3.8), (0.45, 0.25, -7.8), (0.55, 0.3, -11.0)]  # into the path at the top
STALK_RADII = (0.50, 0.36)
KNOT = np.array(STALK[-1])
FRUITS = [  # (offset of the stalk end from the knot, length)
    ((-1.6, 0.7, -2.5), 14.5),
    ((2.0, -0.8, -3.0), 12.0),
]
LEAVES = [  # (base offset from the knot, direction, length, width, which leaf patch)
    ((0.2, 0.1, 1.0), (0.85, 0.35, -0.40), 10.5, 2.3, 0),
    ((-0.2, -0.15, 1.8), (-0.75, -0.55, -0.32), 9.6, 2.15, 1),
]
DETAIL = dict(rings=20, sides=22, stalk_sides=7, stalk_n=3, leaf_rows=9, leaf_cols=4)


def _n(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def build_parts() -> dict:
    mesh = mg._Mesh()
    pts = mg._catmull([np.array(p, np.float64) for p in STALK], DETAIL["stalk_n"])
    radii = np.linspace(*STALK_RADII, len(pts))
    _, tng, ns, bs = mg._tube(mesh, pts, radii, DETAIL["stalk_sides"], mg.STALK_RECT, "stalk", along_x=False)
    mg._cap(mesh, pts[0], -tng[0], ns[0], bs[0], radii[0], DETAIL["stalk_sides"], mg.CAP_RECT, "cap")
    for off, length in FRUITS:
        top = KNOT + np.array(off)
        hang = _n((top - KNOT) * 0.45 + np.array([0.0, 0.0, -1.0]))
        belly = _n(np.cross(hang, np.array([0.3, 1.0, 0.0])))
        fr = mg.Fruit(top=top, hang=hang, belly=belly, length=length, plump=1.0, flat=0.86)
        mg._fruit_mesh(mesh, fr, DETAIL["rings"], DETAIL["sides"])
        ped = mg._catmull([KNOT + np.array([0.0, 0.0, 0.4]), KNOT + (top - KNOT) * 0.55 + np.array([0.0, 0.0, 0.25]),
                           top + hang * 0.45], 3)
        pr = np.linspace(0.34, 0.26, len(ped))
        mg._tube(mesh, ped, pr, DETAIL["stalk_sides"], mg.STALK_RECT, "stalk", along_x=False)
    for off, d, length, width, k in LEAVES:
        base = KNOT + np.array(off)
        mg._leaf(mesh, base, _n(d), np.array([0.0, 0.0, 1.0]), length, width, mg.LEAF_RECTS[k], f"leaf{k}",
                 DETAIL["leaf_rows"], DETAIL["leaf_cols"], droop=0.55, fold=0.25)
    pos = np.vstack(mesh.pos)
    nrm = np.vstack(mesh.nrm)
    uv = np.vstack(mesh.uv)
    tris = np.vstack(mesh.tris)
    part = np.array(mesh.part)
    tan, tw = mg._tangents(pos, uv, tris, nrm)
    return {"pos": pos, "nrm": nrm, "tan": tan, "tan_w": tw, "uv": uv, "tris": tris, "part": part}


def write_model(bomb_raw_path: str, out_path: str) -> dict:
    """The hanging mangoes as a new model file, made from the vanilla bomb model's file."""
    return mango_grenade.write_model(bomb_raw_path, out_path, MATERIAL, parts=build_parts(), name=MODEL)
