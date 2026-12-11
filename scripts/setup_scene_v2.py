#!/usr/bin/env python3
"""Spawn the refined chess scene (v2) inside the environment in config/scene_config.json.

Board: three fixed single-colour GLB twins (frame, light squares, dark
squares), top surface z = 0.004 m. Pieces: custom King / Rook / Pawn GLBs
with an 18 mm grip band, spawned at z = 0.0043 m.

Reads ``CYBERWAVE_API_KEY``. The custom assets must already be uploaded
(``python scripts/upload_assets.py``). Without ``--replace`` the script
refuses to run when the environment already holds the v2 board, so it
does not pile up duplicate boards. It prints the new twin ids and writes
them to ``artifacts/scene_v2_ids.json``; it never edits
``config/scene_config.json``.
"""

from __future__ import annotations

import json
import sys

from cw_common import ARTIFACTS_DIR, client, load_scene

S = 0.025
PAN = (0.0208, -0.0231)
NEAR = 0.08
BOARD_C = (0.0208, -0.2031)
BOARD_TOP = 0.004
PIECE_Z = BOARD_TOP + 0.0003
IVORY = [0.95, 0.94, 0.90, 1.0]
OBS = [0.14, 0.15, 0.18, 1.0]
BOARD_PARTS = {
    "board_frame": [0.10, 0.07, 0.05, 1.0],
    "board_light": [0.92, 0.88, 0.78, 1.0],
    "board_dark": [0.24, 0.18, 0.14, 1.0],
}
PIECES = {
    "e1": "white_king",
    "h1": "white_rook",
    "e2": "white_pawn",
    "e8": "black_king",
    "h8": "black_rook",
    "e7": "black_pawn",
}
HEIGHT = {"king": 0.042, "rook": 0.034, "pawn": 0.0283}


def square(name: str) -> tuple[float, float]:
    f = "abcdefgh".index(name[0])
    r = int(name[1]) - 1
    return (PAN[0] + (f - 3.5) * S, PAN[1] - (NEAR + (r + 0.5) * S))


def patch_piece(cw, twin_id: str, color, kind: str = "pawn") -> None:
    h = HEIGHT[kind]
    m = 0.022
    r = 0.0095
    ixx = m * (3 * r * r + h * h) / 12
    izz = m * r * r / 2
    patch = cw.twins.patch_universal_schema
    patch(twin_id, "/links/0/mass", m, "replace")
    patch(twin_id, "/links/0/inertia", {"ixx": ixx, "ixy": 0.0, "ixz": 0.0, "iyy": ixx, "iyz": 0.0, "izz": izz}, "replace")
    patch(twin_id, "/links/0/center_of_mass", {"x": 0.0, "y": 0.0, "z": h * 0.4}, "replace")
    patch(twin_id, "/links/0/visuals/0/material/color", color, "replace")
    for key, value in (("mu_static", 1.2), ("mu_dynamic", 1.0)):
        try:
            patch(twin_id, f"/links/0/collisions/0/{key}", value, "add")
        except Exception:
            patch(twin_id, f"/links/0/collisions/0/{key}", value, "replace")


def main(argv: list[str]) -> int:
    cfg = load_scene()
    env_id = cfg["environment_id"]
    cw = client()
    cw.config.environment_id = env_id
    workspace_slug = cfg.get("workspace_name", "").lower().replace("'", "").replace(" ", "-")

    def registry(name: str) -> str:
        return cfg.get("custom_assets", {}).get(name) or f"{workspace_slug}/chess_{name}"

    if cfg.get("scene_version") == 2 and "--replace" not in argv:
        print(
            "config/scene_config.json already describes the refined v2 scene. "
            "Pass --replace only if you deleted the old board and piece twins first.",
            file=sys.stderr,
        )
        return 1

    out = {"board_twin_ids": {}, "piece_twin_ids": {}}
    for part, color in BOARD_PARTS.items():
        twin = cw.twin(
            registry(part),
            environment_id=env_id,
            name=part.replace("_", " ").title(),
            position_x=BOARD_C[0],
            position_y=BOARD_C[1],
            position_z=0.0,
            fixed_base=True,
            supported_simulation_backends=["playground", "mujoco"],
        )
        cw.twins.patch_universal_schema(str(twin.uuid), "/links/0/visuals/0/material/color", color, "replace")
        out["board_twin_ids"][part] = str(twin.uuid)
        print(part, twin.uuid)

    for sq, name in PIECES.items():
        x, y = square(sq)
        twin = cw.twin(
            registry(name),
            environment_id=env_id,
            name=f"{name}_{sq}",
            position_x=x,
            position_y=y,
            position_z=PIECE_Z,
            fixed_base=False,
            supported_simulation_backends=["playground", "mujoco"],
        )
        try:
            patch_piece(cw, str(twin.uuid), IVORY if name.startswith("white") else OBS, name.split("_")[1])
        except Exception as exc:  # physics still works with defaults; report and continue
            print("patch err", name, str(exc)[:150])
        out["piece_twin_ids"][sq] = {"twin_id": str(twin.uuid), "piece": name}
        print(name, twin.uuid)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    (ARTIFACTS_DIR / "scene_v2_ids.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
