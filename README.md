# Cheat-Catching Robot Chess Arm

An SO-101 robot arm that plays chess against you in Cyberwave's MuJoCo sim and calls you out when you cheat. An overhead camera reads the board after every move. If the position is a legal chess move, the engine replies and the arm plays it. If a piece was moved illegally, knocked off its square, or stolen, the arm raises an alert and puts things back.

![Hero view of the table: two players, the SO-101 arm between them, camera on a boom](images/hero.png)

<p align="center">
  <img src="images/side_view.png" alt="Side view over one player's shoulder" width="49%">
  <img src="images/overhead_vision.png" alt="Overhead camera with the detected squares and pieces marked" width="49%">
</p>

*Left: side view from behind one of the players. Right: what the overhead camera sees at the start and after the four demo scenarios, with the detector's board grid and piece labels drawn on.*

## How it works

1. **Look.** The overhead camera grabs a 640×360 frame. The camera sits on an L-shaped boom next to the arm base, so it never moves relative to the board.
2. **Read the board.** A homography maps pixels to board millimetres using the four board corners, which were measured on a real MuJoCo frame. For each of the 64 squares the detector decides if it's empty, white or black, and finds the piece's centre. That's how it notices a piece that's been pushed a few mm off its square. If the arm is in the way of the board, the frame is thrown out.
3. **Compare.** The observed board is diffed against the position the game expects (python-chess, with Stockfish if it's installed, otherwise a small minimax). The result is one of four things:
   - legal move: the engine picks a reply and the arm plays it
   - illegal move: `cheating_detected` alert, piece moved back
   - displaced piece: `piece_displaced` alert, piece re-centred on its square
   - missing piece: `piece_missing` alert, a spare of the same colour brought in from the tray
4. **Move.** The arm does inverse kinematics for the SO-101, then pick, lift, carry, release. After the move it takes a second look. If the grasp slipped it retries once; if it fails again it raises `manipulation_failed`.

The scene is a chess table with two players sitting across from each other, the arm on the side between them, a chess clock, trays for captured and spare pieces, and the camera boom.

## Quick start

Python 3.10+.

**Linux / macOS**

```bash
git clone https://github.com/neomon-dev/cheat-catching-chess-arm.git
cd cheat-catching-chess-arm
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/neomon-dev/cheat-catching-chess-arm.git
cd cheat-catching-chess-arm
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Stockfish is optional (`sudo apt install stockfish`, or set `STOCKFISH_PATH`). Without it the engine falls back to its own minimax and everything still runs.

### Offline demo

No Cyberwave account needed, no credits used. It renders its own overhead frames and drives a mock arm through a legal move plus the three cheat cases:

```bash
python scripts/demo_offline.py
pytest
```

### Live MuJoCo

Needs a Cyberwave API key and a network that allows outbound `mqtt.cyberwave.com:8883`. Both commands start a **billable** MuJoCo simulation and stop it when they exit.

```powershell
$env:CYBERWAVE_API_KEY = "your_key_here"
python scripts/run_live_mujoco.py --check-motion
python scripts/run_live_mujoco.py --demo
```

On Linux/macOS use `export CYBERWAVE_API_KEY=your_key_here` instead.

- `--check-motion` parks the arm, hovers over e4, opens and closes the gripper, reads the joint encoders back, grabs one overhead frame and stops.
- `--demo` checks the start position from the camera, then runs the four scenarios: legal `e2e4` with an engine reply, illegal `e4c4`, a nudged king, and a stolen pawn.

## Project layout

```
src/chess_arm/
  board.py        square names, grid indices, board millimetres, tray slots
  vision.py       homography, square occupancy and piece centres
  engine.py       python-chess + Stockfish or minimax
  sabotage.py     sorts the observed board into legal / illegal / displaced / missing
  kinematics.py   IK, joint limits, reach check
  so101_kin.py    SO-101 link lengths from the catalog model
  planner.py      pick-lift-carry-release moves, captures, castling
  robot.py        mock arm for offline runs, Cyberwave adapter for the live twin
  controller.py   look, decide, act, look again, retry once
  metrics.py      summary of a run
scripts/
  demo_offline.py       offline demo
  run_live_mujoco.py    live check and demo in MuJoCo
  make_assets.py        builds the board and piece GLBs in assets/
  upload_assets.py      uploads those assets to Cyberwave
  setup_scene.py        older v1 scene (cylinders as pieces)
  setup_scene_v2.py     current scene: board, pieces, table, players, props
  add_board.py          adds just the board to a scene
  setup_cameras.py      overhead camera and hero camera
  cw_common.py          shared Cyberwave helpers for the scripts
assets/                 GLB meshes for the board and pieces
config/scene_config.json  twin ids, board geometry, camera corners
images/                 screenshots used above
tests/                  pytest suite, plus a saved MuJoCo overhead frame
```

## Notes / known quirks

- MQTT port 8883 has to be reachable from your machine. On some networks or campus Wi-Fi it's blocked, and the arm then won't get joint commands.
- Don't set `CYBERWAVE_WORKSPACE_ID`. With a workspace id set, the SO-101 catalog asset came back as "not found".
- MuJoCo can take a minute or two to start, especially right after a previous run shut down. The live script waits up to 240 s.
- The sim is stopped automatically when the script exits, including on errors, so it doesn't keep using credits.
- The arm spawns at all-zero joints, which lays it flat across the board. Its parked pose is saved before the sim starts so it comes up out of the camera's way.
- The camera only sees piece colour, not piece type, so a promotion is assumed to be a queen.
- `setup_scene_v2.py` refuses to run if that scene already exists in the account, so you don't end up with duplicate twins.
- Built for Cyberwave Builders Cohort 3.
