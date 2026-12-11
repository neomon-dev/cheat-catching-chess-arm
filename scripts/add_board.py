#!/usr/bin/env python3
"""Add only the three board twins (frame, light squares, dark squares) to the scene.

Useful when the pieces are already spawned and only the board is missing.
Reads ``CYBERWAVE_API_KEY``. Writes ``artifacts/board_twin_ids.json``.
"""

from __future__ import annotations

import json

from cw_common import ARTIFACTS_DIR, client, load_scene
from setup_scene_v2 import BOARD_C, BOARD_PARTS


def main() -> int:
    cfg = load_scene()
    env_id = cfg["environment_id"]
    cw = client()
    cw.config.environment_id = env_id
    ids = {}
    for part, color in BOARD_PARTS.items():
        twin = cw.twin(
            cfg["custom_assets"][part],
            environment_id=env_id,
            name=part.replace("_", " ").title(),
            position_x=BOARD_C[0],
            position_y=BOARD_C[1],
            position_z=0.0,
            fixed_base=True,
            supported_simulation_backends=["playground", "mujoco"],
        )
        cw.twins.patch_universal_schema(str(twin.uuid), "/links/0/visuals/0/material/color", color, "replace")
        ids[part] = str(twin.uuid)
        print(part, twin.uuid, flush=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    (ARTIFACTS_DIR / "board_twin_ids.json").write_text(json.dumps(ids, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
