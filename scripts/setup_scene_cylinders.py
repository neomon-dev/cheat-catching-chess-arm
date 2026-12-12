#!/usr/bin/env python3
"""Recreate the chess-arm MuJoCo scene in the caller's Cyberwave account.

Reads ``CYBERWAVE_API_KEY`` from the environment. Does not take a workspace
id on ``Cyberwave()`` — that argument made the SO-101 catalog asset fail
to resolve. The project and environment are created (or reused by name)
in whatever workspace the token already belongs to.

Prints the new twin ids as JSON on stdout. It does not write
``config/scene_config.json``, which records one specific live scene.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_arm.robot import open_cyberwave_client

PROJECT_NAME = "Cheat-Catching Chess Arm"
ENV_NAME = "Cheat-Catching Chess Arm"
START_FEN = "4k2r/4p3/8/8/8/8/4P3/4K2R w - - 0 1"
PAN_M = (0.0208, -0.0231)
PITCH_M = 0.025
NEAR_M = 0.08
PIECES = {
    "e1": "white_king",
    "h1": "white_rook",
    "e2": "white_pawn",
    "e8": "black_king",
    "h8": "black_rook",
    "e7": "black_pawn",
}


def square_metres(square: str) -> tuple[float, float]:
    file_index = "abcdefgh".index(square[0])
    rank_index = int(square[1]) - 1
    x_m = PAN_M[0] + (file_index - 3.5) * PITCH_M
    y_m = PAN_M[1] - (NEAR_M + (rank_index + 0.5) * PITCH_M)
    return x_m, y_m


def _by_name(items, name: str):
    for item in items:
        if getattr(item, "name", None) == name:
            return item
    return None


def main() -> int:
    if not os.environ.get("CYBERWAVE_API_KEY"):
        print("Set CYBERWAVE_API_KEY before creating the scene.", file=sys.stderr)
        return 1
    client = open_cyberwave_client()
    workspaces = list(client.workspaces.list())
    if not workspaces:
        print("This token has no workspace to create a project in.", file=sys.stderr)
        return 1
    workspace_id = str(workspaces[0].uuid)

    project = _by_name(client.projects.list(), PROJECT_NAME)
    if project is None:
        project = client.projects.create(
            name=PROJECT_NAME,
            workspace_id=workspace_id,
            description="SO-101 chess arm that catches cheating on a 200 mm board.",
        )
    project_id = str(project.uuid)
    environment = _by_name(client.environments.list(project_id=project_id), ENV_NAME)
    if environment is None:
        environment = client.environments.create(
            name=ENV_NAME,
            project_id=project_id,
            description="8x8 board (25 mm squares), SO-101, overhead camera, cylinder pieces.",
        )
    environment_id = str(environment.uuid)

    arm = client.twin(
        "the-robot-studio/so101",
        environment_id=environment_id,
        name="SO-101 Chess Arm",
        position_x=0.0,
        position_y=0.0,
        position_z=0.0,
        fixed_base=True,
    )
    centre_x, centre_y = PAN_M[0], PAN_M[1] - (NEAR_M + 4 * PITCH_M)
    camera = client.twin(
        "cyberwave/standard-cam",
        environment_id=environment_id,
        name="Overhead Camera",
        position_x=centre_x,
        position_y=centre_y,
        position_z=0.42,
        fixed_base=True,
    )
    camera.edit_rotation(roll=0, pitch=90, yaw=0)

    piece_ids = {}
    for square, piece_name in PIECES.items():
        x_m, y_m = square_metres(square)
        twin = client.twin(
            "cyberwave/cylinder",
            environment_id=environment_id,
            name=f"{piece_name}_{square}",
            position_x=x_m,
            position_y=y_m,
            position_z=0.002,
            scale_x=0.009,
            scale_y=0.009,
            scale_z=0.015,
            fixed_base=False,
            supported_simulation_backends=["playground", "mujoco"],
        )
        piece_ids[square] = {"twin_id": str(twin.uuid), "piece": piece_name}

    summary = {
        "workspace_id": workspace_id,
        "project_id": project_id,
        "environment_id": environment_id,
        "arm_twin_id": str(arm.uuid),
        "camera_twin_id": str(camera.uuid),
        "piece_twin_ids": piece_ids,
        "fen": START_FEN,
        "board": {
            "square_pitch_mm": 25,
            "board_size_mm": 200,
            "near_edge_from_pan_axis_mm": 80,
            "pan_axis_xy_m": list(PAN_M),
            "a1_center_m": list(square_metres("a1")),
            "h8_center_m": list(square_metres("h8")),
            "board_center_m": [centre_x, centre_y],
            "axes": "arm forward = world -y; files a->h increase toward +x",
        },
        "camera_pose_m": [centre_x, centre_y, 0.42],
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
