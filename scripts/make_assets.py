"""Procedural GLB generation for the chess scene (no secrets). Units: metres, Z-up, origin at base centre / board centre.

Writes ``assets/chess_board.glb``, the per-colour King/Rook/Pawn meshes, and the
three single-colour board parts (``board_frame``, ``board_light``,
``board_dark``). Cyberwave renders one flat colour per twin, so the live board
is spawned as those three parts rather than the combined ``chess_board.glb``.

    pip install trimesh numpy
    python scripts/make_assets.py
"""
import numpy as np, trimesh
from trimesh.creation import revolve, box
from trimesh.visual.material import PBRMaterial
S=0.025
IVORY=[0.95,0.94,0.90,1.0]; OBS=[0.14,0.15,0.18,1.0]
CREAM=[0.92,0.88,0.78,1.0]; WALNUT=[0.24,0.18,0.14,1.0]; FRAME=[0.10,0.07,0.05,1.0]
def col(m,c):
    m.visual=trimesh.visual.ColorVisuals(mesh=m,face_colors=(np.array(c)*255).astype(np.uint8)); return m
def lathe(profile,sections=48):
    m=revolve(np.array(profile,dtype=float),sections=sections); return m
R=0.009
def pawn_profile():
    # grip zone: straight R=9mm from z=4..18mm ; round knob head
    p=[(0,0),(0.0100,0),(0.0100,0.003),(R,0.005),(R,0.016),(0.0065,0.0185),(0.0070,0.0195),(0.0075,0.0205)]
    import math
    # knob: sphere radius 6.5mm centred z=0.0235
    cz=0.0215; r=0.0068
    for a in np.linspace(-60,90,10): p.append((r*math.cos(math.radians(a)) if a<90 else 0,cz+r*math.sin(math.radians(a))))
    p[-1]=(0,cz+r); return p
def rook_mesh():
    body=lathe([(0,0),(0.0105,0),(0.0105,0.003),(R,0.005),(R,0.020),(0.0105,0.0225),(0.0105,0.030),(0,0.030)])
    # crenellations: 4 merlons on top
    parts=[body]
    for i in range(4):
        a=np.pi/2*i+np.pi/4
        m=box(extents=[0.0045,0.0045,0.004]); m.apply_translation([0.0075*np.cos(a),0.0075*np.sin(a),0.032]); parts.append(m)
    return trimesh.util.concatenate(parts)
def king_mesh():
    body=lathe([(0,0),(0.0105,0),(0.0105,0.003),(R,0.005),(R,0.022),(0.0105,0.0245),(0.0105,0.027),(0.0075,0.029),(0.0075,0.031),(0.0095,0.033),(0,0.033)])
    cross_v=box(extents=[0.0030,0.0030,0.0090]); cross_v.apply_translation([0,0,0.0375])
    cross_h=box(extents=[0.0085,0.0030,0.0030]); cross_h.apply_translation([0,0,0.0385])
    return trimesh.util.concatenate([body,cross_v,cross_h])
def pawn_mesh(): return lathe(pawn_profile())
def piece(kind,color):
    m={"king":king_mesh,"rook":rook_mesh,"pawn":pawn_mesh}[kind]()
    m.fix_normals(); col(m,color)
    m.visual.material=PBRMaterial(baseColorFactor=color,metallicFactor=0.0,roughnessFactor=0.55)
    return m
def board():
    T=0.004  # square slab thickness; top surface z=0.004
    parts=[]
    # frame 220x220 with 10 mm border, 6mm tall, as 4 rails + base plate under squares
    for ext,pos in [((0.22,0.010,0.004),(0,0.105)),((0.22,0.010,0.004),(0,-0.105)),((0.010,0.20,0.004),(0.105,0)),((0.010,0.20,0.004),(-0.105,0))]:
        m=box(extents=ext); m.apply_translation([pos[0],pos[1],0.002]); parts.append(col(m,FRAME))
    for f in range(8):
        for r in range(8):
            light=(f+r)%2==1   # a1 (f=0,r=0) is dark
            m=box(extents=[S,S,T]); m.apply_translation([(f-3.5)*S,(r-3.5)*S,T/2]); parts.append(col(m,CREAM if light else WALNUT))
    return trimesh.util.concatenate(parts)
if __name__=="__main__":
    import os
    from pathlib import Path
    os.chdir(Path(__file__).resolve().parents[1])  # repo root, so assets/ is always the repo's
    os.makedirs("assets",exist_ok=True)
    b=board(); b.export("assets/chess_board.glb")
    for k in ["king","rook","pawn"]:
        for cn,c in [("white",IVORY),("black",OBS)]:
            m=piece(k,c); m.export(f"assets/{cn}_{k}.glb"); print(k,cn,m.bounds.round(4).tolist(),m.is_watertight,round(m.convex_hull.volume*1e6,2),"cm3 hull")
    print("board",b.bounds.round(4).tolist())

def board_parts():
    T=0.004; frame=[];light=[];dark=[]
    for ext,pos in [((0.22,0.010,T),(0,0.105)),((0.22,0.010,T),(0,-0.105)),((0.010,0.20,T),(0.105,0)),((0.010,0.20,T),(-0.105,0))]:
        m=box(extents=ext); m.apply_translation([pos[0],pos[1],T/2]); frame.append(m)
    for f in range(8):
        for r in range(8):
            m=box(extents=[S-0.0004,S-0.0004,T]); m.apply_translation([(f-3.5)*S,(r-3.5)*S,T/2])
            ((light if (f+r)%2==1 else dark)).append(m)
    return {"board_frame":(trimesh.util.concatenate(frame),FRAME),"board_light":(trimesh.util.concatenate(light),CREAM),"board_dark":(trimesh.util.concatenate(dark),WALNUT)}
if __name__=="__main__":
    for n,(m,c) in board_parts().items():
        col(m,c); m.visual.material=PBRMaterial(baseColorFactor=c,metallicFactor=0.0,roughnessFactor=0.7); m.export(f"assets/{n}.glb"); print(n,m.bounds.round(4).tolist())
