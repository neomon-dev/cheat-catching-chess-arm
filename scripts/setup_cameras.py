#!/usr/bin/env python3
"""Raise the overhead camera to 0.50 m and add the angled hero camera.

Reads ``CYBERWAVE_API_KEY``. If ``hero_camera_twin_id`` is already in
``config/scene_config.json`` the hero camera is only re-aimed, not
duplicated. New ids go to ``artifacts/hero_cam.json``.
"""

from __future__ import annotations

import json
import math

from cw_common import ARTIFACTS_DIR, client, load_scene

BOARD_C = (0.0208, -0.2031)
OVERHEAD_Z = 0.50
HERO_POS = (0.25, -0.47, 0.21)
HERO_TARGET = (0.03, -0.14, 0.01)


def main() -> int:
    cfg = load_scene()
    env_id = cfg["environment_id"]
    cw = client()
    cw.config.environment_id = env_id

    over = cw.twin("cyberwave/standard-cam", environment_id=env_id, twin_id=cfg["camera_twin_id"])
    over.edit_position(x=BOARD_C[0], y=BOARD_C[1], z=OVERHEAD_Z)
    over.edit_rotation(roll=0, pitch=90, yaw=0)

    d = [HERO_TARGET[i] - HERO_POS[i] for i in range(3)]
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
    if cfg.get("hero_camera_twin_id"):
        hero = cw.twin("cyberwave/standard-cam", environment_id=env_id, twin_id=cfg["hero_camera_twin_id"])
        hero.edit_position(x=HERO_POS[0], y=HERO_POS[1], z=HERO_POS[2])
    else:
        hero = cw.twin(
            "cyberwave/standard-cam",
            environment_id=env_id,
            name="Hero Camera",
            position_x=HERO_POS[0],
            position_y=HERO_POS[1],
            position_z=HERO_POS[2],
            fixed_base=True,
        )
    hero.edit_rotation(roll=0, pitch=pitch, yaw=yaw)
    out = {"hero_camera_twin_id": str(hero.uuid), "hero_pos": list(HERO_POS), "hero_yaw_deg": yaw, "hero_pitch_deg": pitch}
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    (ARTIFACTS_DIR / "hero_cam.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
