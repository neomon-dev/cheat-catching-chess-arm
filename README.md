# Cheat-Catching Robot Chess Arm

<p align="center">
  <img src="docs/images/hero_frame_refined.png" alt="Hero camera: SO-101 arm beside the checkered chessboard with ivory and obsidian King, Rook and Pawn pieces" width="49%">
  <img src="docs/images/overhead_frame_refined.png" alt="Overhead camera: parked SO-101 beside the 8x8 checkered board and six chess pieces" width="49%">
</p>

*Live MuJoCo frames from the Cyberwave twin: angled `hero-cam` (left) and the overhead camera with the arm parked (right).*

An overhead camera watches a compact 8×8 board. After a human moves, the arm decides whether the position is a legal move, an illegal move, a stolen piece, or a piece shoved off its square. Legal moves get a Stockfish reply. The other three are alerted and undone. A second camera frame has to agree before the turn is accepted. One miss is retried once; a second miss raises an alert.

The offline demo and the tests never call Cyberwave. The live path is `scripts/run_live_mujoco.py`, which starts a billable MuJoCo run and stops it on the way out.

## Architecture

```mermaid
flowchart TD
  frame["Overhead frame<br/>synthetic camera or twin.capture_frame"] --> homo["Planar homography<br/>pixels to board millimetres"]
  homo --> occ["Per-square colour and centroid"]
  eng["python-chess<br/>Stockfish or minimax"] --> diff["Diff against the expected position"]
  occ --> diff
  diff -->|legal move| reply["Engine reply"]
  diff -->|illegal, stolen, or displaced| fix["Restore, spare-tray recovery, or re-centre"]
  reply --> ik["SO-101 analytic IK<br/>joints 1 to 6"]
  fix --> ik
  ik --> ramp["Ramped pick, lift, carry, release"]
  ramp --> arm["MockRobotBackend or CyberwaveRobotBackend"]
  arm --> look["Second look"]
  look -->|grasp slip, first time| ramp
  look -->|cheat or a second failure| alert["twin.alerts.create"]
```

| Module | Role |
| --- | --- |
| `board.py` | Algebraic squares, grid indices, and table millimetres. Graveyard and spare-tray slots sit just off the board. |
| `engine.py` | python-chess, with Stockfish when a binary is installed and a deterministic minimax otherwise. |
| `vision.py` | Homography, a synthetic overhead renderer, and occupancy plus centroid offset from real pixels. |
| `sabotage.py` | Legal move, illegal move, stolen piece, displaced piece. |
| `kinematics.py` / `so101_kin.py` | Catalog SO-101 chain IK, URDF joint limits, workspace report, parked pose. |
| `planner.py` | Pick-lift-carry-release ramps, captures into the graveyard, castling as two transfers. |
| `robot.py` | `RobotBackend`, the offline mock (including grasp-slip injection), and the Cyberwave adapter. |
| `controller.py` | Look, classify, act, second look, one retry. |
| `metrics.py` | JSON and Markdown trial summary. |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Stockfish is optional. On Debian or Ubuntu it lands at `/usr/games/stockfish`, which the engine checks even when that directory is not on `PATH`. You can also set `STOCKFISH_PATH`. With no binary, the engine plays minimax (material, alpha-beta, depth 2) and the demo still runs.

```bash
# optional
sudo apt install stockfish
```

## Quickstart

Offline, no account and no credits:

```bash
python scripts/demo_offline.py
```

Live MuJoCo, from a laptop that can reach `mqtt.cyberwave.com:8883`. This starts a billable simulation and stops it before the process exits:

```bash
export CYBERWAVE_API_KEY=your_key_here
# Leave CYBERWAVE_WORKSPACE_ID unset. Passing a workspace id makes the SO-101
# catalog asset resolve as "not found".
python scripts/run_live_mujoco.py --check-motion
```

`--check-motion` parks the arm, moves to a hover and the published e4 pose, opens and closes the gripper, reads the encoders back, grabs one overhead frame, and stops the sim. `--demo` runs the closed loop (legal move, illegal shove, nudge, stolen pawn) against the twins in `config/scene_config.json`.

To build the same layout in your own account instead of reusing those twin ids:

```bash
export CYBERWAVE_API_KEY=your_key_here
python scripts/setup_scene.py
```

## Offline demo

```bash
python scripts/demo_offline.py
```

The script plays a king-and-pawn position (`4k3/8/8/8/8/8/4P3/4K3 w - - 0 1`):

1. Human plays `e2e4`. Stockfish replies (the black king). The arm executes it and the second frame matches.
2. The white pawn is shoved to `c4`. That is not a legal move. Alert `cheating_detected`, and the pawn is put back on `e4`.
3. The black king is nudged 7.5 mm off centre. Alert `piece_displaced`, then a re-centring pick-and-place.
4. The white pawn is removed. Alert `piece_missing`, and a spare white pawn is brought in from the south tray.

A clean run prints `100%` for move success, cheat detection, and recovery, with retry count 0. Exit code 0 means those three rates are 1.

A custom position is the same stack with another FEN. Castling, en passant, promotion, and captures are tracked by python-chess; the classifier matches the colour map those moves produce (a promotion is assumed to be a queen, because the camera only sees colour).

```python
from chess_arm.controller import build_offline_cell

cell = build_offline_cell("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
cell.robot.relocate("e5", "d6")  # en passant, as a human would play it
result = cell.controller.settle_human_turn()
```

## Board and reach

Default geometry matches `config/scene_config.json`: a 200×200 mm board, 25 mm squares. Rank 1 is nearest the arm and ranks run along world `-y`. Files `a`→`h` run along `+x`. The near edge is 80 mm in front of the pan axis at `(20.8, -23.1)` mm, so `a1` is at `(-66.7, -115.6)` mm and `h8` is at `(108.3, -290.6)` mm. Grasp height is 15 mm and transit is 55 mm above the surface the pieces stand on. The refined MuJoCo scene adds a 4 mm board slab (top at `z = 0.004 m`), so `geometry_from_scene` reads `board.top_surface_z_m` and lifts those heights to 19 mm and 59 mm. The grasp then sits in the middle of the pieces' 18 mm grip band, and all 64 squares stay reachable. `--demo` places pieces at `board.piece_base_z_m` (0.0043 m).

The arm model is the catalog `so101_new_calib` chain (`src/chess_arm/so101_kin.py`): upper arm 116 mm, forearm 135 mm, shoulder-lift joint 149 mm above the table, grasp point 10 mm back and 85 mm below the gripper origin. The IK is the checked least-squares objective (position weight 10, tool-axis weight 0.3). At e4, 60 mm above the table, it returns `_1=-4.33°`, `_2=-1.58°`, `_3=28.43°`, `_4=63.15°`, `_5=0`.

Catalog stops, degrees: `_1 [-110, 110]`, `_2 [-100, 100]`, `_3 [-100, 90]`, `_4 [-95, 95]`, `_5 [-160, 160]`, `_6 [-10, 100]`. Every square `a1`–`h8` solves inside those stops (worst error about 0.7 mm, worst tilt about 6.3°). A fresh simulated twin has an empty follower calibration, so these stops are what the arm uses until a real calibration arrives. A loaded calibration keeps a 3° margin inside its own ranges.

```text
Reachable squares: 64/64
   a b c d e f g h
8  O O O O O O O O
7  O O O O O O O O
6  O O O O O O O O
5  O O O O O O O O
4  O O O O O O O O
3  O O O O O O O O
2  O O O O O O O O
1  O O O O O O O O
```

The graveyard is past the h-file (`+x`). The spare tray is past the a-file (`-x`). If the spare tray has no piece of the missing colour and type, the controller alerts `piece_missing` and stops for a person.

The all-zero pose extends along `-y` at about 260 mm height and sits in the overhead camera's view. Before a frame, the live backend parks at pan `-90°` so the arm is off to `+x`, beside the base.

## Tests

```bash
pytest
```

The suite covers square geometry (including the scene-config centres), homography, occupancy and centroid offset on rendered frames, all three sabotage classes plus castling, en passant, promotion, and captures, Stockfish and the minimax fallback, catalog IK with all 64 squares reachable, grasp-slip retry, and the Cyberwave adapter: empty-calibration fallback, parked capture, a 404 frame retry, 640×360 frames, and stopping the simulation. None of the tests open a network connection.

## Phase 2 — MuJoCo twin

Phase 1 does not spend credits. Connecting the adapter does.

`CyberwaveRobotBackend.connect()` builds `Cyberwave()` (it reads `CYBERWAVE_API_KEY`), fetches the twin, and calls `cw.affect("simulation")`. That profile auto-starts a MuJoCo instance for the twin's environment. The first-AI-loop notes bill that instance at about 0.6 credits per hour. Stop it when you are done:

```python
cw.environments.simulations.get_active(cw.config.environment_id).stop()
```

`affect("playground")` is the free kinematic simulator and does not start a plant. Use it while you are only checking joint commands. Use `"simulation"` when the overhead camera, the pieces, and contact need to be in MuJoCo. `"live"` is the physical arm; keep a hand on the power switch.

```python
import os
from chess_arm.robot import CyberwaveRobotBackend

backend = CyberwaveRobotBackend(
    twin_id=os.environ["CHESS_ARM_TWIN_UUID"],
    camera_twin_id=os.environ.get("CHESS_CAM_TWIN_UUID"),  # optional; defaults to the arm twin
    runtime_mode="simulation",  # billable MuJoCo
)
backend.connect()
```

What `connect` and `execute` actually call:

| Step | Call | Why |
| --- | --- | --- |
| Client | `Cyberwave()` with no `workspace_id` | Reads `CYBERWAVE_API_KEY` only. Do not set `CYBERWAVE_WORKSPACE_ID`; passing a workspace id made the SO-101 asset lookup fail. |
| Twin | `cw.twin(twin_id=...)` or `cw.twin(asset_key="the-robot-studio/so101")` | Existing twin, or the SO-101 asset in the quickstart environment. |
| Runtime | `cw.affect("simulation")` | Commands go to MuJoCo. This starts the billable instance. |
| Names | `controllable_joint_names(robot)` from `cyberwave.twin.capabilities`, else `robot.get_controllable_joint_names()` | Canonical `"1"`..`"6"` are mapped onto the twin's names (`"_1"`..`"_6"` on some SO-101 twins). A name the twin does not have is a silent no-op. |
| Limits | `robot.joints.calibration.get(robot_type="follower")`, else `robot.get_calibration(robot_type="follower")` | Ranges come back in radians. An empty calibration (a fresh sim twin) keeps the catalog URDF stops. A non-empty one is converted to degrees with a 3° margin. |
| Motion | `robot.joints.set(sdk_name, angle, degrees=True)` | Degrees are passed explicitly. One SDK build treats a bare number as radians, so `30` would otherwise go out as 30 radians. |
| Readback | `joints.get()` when it returns `{name: radians}`, else `joints.get_all()` or `joints.get(name)` | Compared in degrees, 5° tolerance. Missing telemetry raises. An empty reading is not treated as success. |
| Frame | `capture_frame("numpy")`, else `get_frame("numpy")`, else `camera.read()` | The arm is parked first. A 404 / "no frame available" is retried. MuJoCo frames are 640×360 BGR and are swapped to RGB. |
| Alert | `robot.alerts.create(name=..., description=..., alert_type=..., severity=..., category=..., source_type=...)` | There is no `message` argument. Details go in `description`. Cheat types are `cheating_detected`, `piece_missing`, and `piece_displaced`. A failed retry is `manipulation_failed`. |

After `connect()`, print a fresh reach map. Squares that fall outside the follower's stops will not be played; the controller skips an engine move it cannot reach and takes the next legal move that it can.

```python
from chess_arm.kinematics import format_reach_map, workspace_report
from chess_arm.board import BoardGeometry

print(format_reach_map(workspace_report(BoardGeometry(), backend.limits)))
```

The same controller runs against the adapter. Pass `backend` where the offline cell passes `MockRobotBackend`, and pass a homography measured from the real overhead camera (four board corners) instead of `robot.camera.homography`. Mount the camera rigidly above the table. A homography assumes the board is a plane and the camera does not move.

Before a live game, confirm the gripper alone: on this arm 0° is shut and higher is more open, which is the opposite of a signed arm joint. The planner closes to 12° and opens to 50°. Re-measure both on the follower before trusting them near a piece.

## Refined 3D scene (scene v2)

The live scene uses custom procedural GLB meshes instead of plain cylinders:

| Asset | File | Notes |
| --- | --- | --- |
| Checkered board | `assets/board_frame.glb`, `assets/board_light.glb`, `assets/board_dark.glb` | 220×220 mm including a 10 mm dark frame, 25 mm squares, a1 dark, top surface 4 mm. Split into three twins because Cyberwave renders one flat colour per twin. `assets/chess_board.glb` is the combined preview mesh. |
| King | `assets/white_king.glb`, `assets/black_king.glb` | 42 mm tall, cross on top. |
| Rook | `assets/white_rook.glb`, `assets/black_rook.glb` | 34 mm tall, crenellated top. |
| Pawn | `assets/white_pawn.glb`, `assets/black_pawn.glb` | 28.3 mm tall, round head. |

Every piece has a straight 18 mm grip band from 5 to 20 mm above its base and a 20–21 mm base. Pieces are ivory or obsidian, 22 g, with high friction (`mu_static` 1.2).

Scene scripts (all read `CYBERWAVE_API_KEY` from the environment and write scratch ids to the git-ignored `artifacts/` folder):

```bash
pip install trimesh
python scripts/make_assets.py          # regenerate the GLB meshes into assets/
python scripts/upload_assets.py        # create + upload the custom assets to your workspace
python scripts/setup_scene_v2.py       # spawn board + pieces in the scene (refuses if v2 already exists)
python scripts/add_board.py            # add only the three board twins
python scripts/setup_cameras.py        # overhead camera at 0.50 m, plus the angled hero-cam
```

`scripts/setup_scene.py` still builds the simpler v1 layout (cylinder pieces, no board slab) in a fresh account.
