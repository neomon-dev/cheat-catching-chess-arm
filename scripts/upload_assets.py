#!/usr/bin/env python3
"""Create the custom chess assets in your Cyberwave workspace and upload the GLBs.

Reads ``CYBERWAVE_API_KEY`` from the environment. Assets are created in the
first workspace the key belongs to. Upload state is cached in
``artifacts/asset_ids.json`` (git-ignored) so re-runs skip finished uploads.

    python scripts/upload_assets.py                 # all board parts and pieces
    python scripts/upload_assets.py white_king      # a subset
"""

from __future__ import annotations

import json
import sys

from cw_common import ARTIFACTS_DIR, ASSETS_DIR, client

ALL_ASSETS = [
    "board_frame",
    "board_light",
    "board_dark",
    "white_king",
    "black_king",
    "white_rook",
    "black_rook",
    "white_pawn",
    "black_pawn",
]


def main(argv: list[str]) -> int:
    names = argv or ALL_ASSETS
    cw = client()
    workspaces = list(cw.workspaces.list())
    if not workspaces:
        print("This key has no workspace.", file=sys.stderr)
        return 1
    workspace_id = str(workspaces[0].uuid)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    cache = ARTIFACTS_DIR / "asset_ids.json"
    ids = json.loads(cache.read_text()) if cache.exists() else {}

    for name in names:
        glb = ASSETS_DIR / f"{name}.glb"
        if not glb.exists():
            print(f"missing {glb}; run python scripts/make_assets.py first", file=sys.stderr)
            return 1
        if name not in ids:
            asset = cw.assets.create(
                name=f"chess_{name}",
                description=f"Procedural chess asset {name} (Cheat-Catching Chess Arm)",
                visibility="private",
                workspace_uuid=workspace_id,
                fixed_base=name.startswith("board"),
                supported_simulation_backends=["playground", "mujoco"],
            )
            ids[name] = {"asset_id": str(asset.uuid), "glb_uploaded": False}
        if ids[name]["glb_uploaded"]:
            print("have", name)
            continue
        result = cw.assets.api.src_app_api_assets_upload_glb(
            ids[name]["asset_id"], file=(glb.name, glb.read_bytes())
        )
        ids[name]["glb_uploaded"] = True
        ids[name]["registry_id"] = getattr(result, "registry_id", None)
        cache.write_text(json.dumps(ids, indent=1))
        print(name, ids[name])
    cache.write_text(json.dumps(ids, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
