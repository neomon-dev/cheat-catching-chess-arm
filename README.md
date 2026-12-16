# Cheat-Catching Robot Chess Arm

An SO-101 arm that plays chess against you in Cyberwave's MuJoCo simulation and catches you when you cheat. An overhead camera reads the board, python-chess decides whether what changed is a legal move, and the arm either plays its reply or puts the board back the way it was.

![The table: two players, the SO-101 arm on the green mat, the overhead camera on its boom](images/hero.png)

![What the overhead camera sees, with the detected grid and pieces drawn on](images/overhead_vision.png)

## How it works

```
overhead camera -> board reader -> python-chess referee -> 6-DOF IK planner -> SO-101 arm
      ^                                                                            |
      +------------------------------ second look ---------------------------------+
```

1. **Look.** The overhead camera returns a 640x360 frame. It is mounted on a boom that does not move relative to the board.
2. **Read the board.** A homography measured on a real MuJoCo frame maps pixels to board millimetres. For each of the 64 squares the reader decides empty, white or black, and finds where the piece's centre is. A frame where the arm blocks the board is discarded.
3. **Referee.** The reading is compared with the position python-chess expects (Stockfish if installed, otherwise a small built-in minimax). The camera only sees colour, so the referee works out which piece moved from the colour changes:

   | Ruling | What happened | What the arm does |
   |---|---|---|
   | LEGAL | a legal move | engine picks a reply, arm plays it |
   | ILLEGAL | a piece moved where it can't go (including an illegal capture), or two pieces swapped squares | `cheating_detected` alert, pieces put back, a captured piece returned to its square |
   | PHANTOM | a piece appeared from nowhere | alert, piece removed to the capture tray |
   | MISSING | a piece disappeared without a capture | `piece_missing` alert, a spare of the same colour and kind brought in from the tray, or the arm stops and waits if there is none |
   | DISPLACED | a piece is pushed off its square centre | `piece_displaced` alert, piece re-centred |
   | MULTI-CHANGE | several changes at once, for example two pieces moved | `cheating_detected` alert; stray pieces go back to the nearest square of their colour that is missing a piece (or to the graveyard), and squares still empty are refilled from the tray. More than six moves' worth of mess and the arm stops and asks for a person instead |

4. **Move.** The gripper follows straight lines: down to the piece, up, level across the board, down to the drop. Corners are rounded so the arm only stops where the jaws close or open, and each stretch has one speed profile that eases in and out. IK for the SO-101 turns every point into joint angles, 35 times a second, and pieces near a low gripper are held upright so a passing jaw cannot knock them over. After every move the camera checks the board again; a slipped grasp is retried once, and a second failure raises `manipulation_failed`.

## Quick start

Python 3.10+.

**Windows (PowerShell)**

```powershell
git clone https://github.com/neomon-dev/cheat-catching-chess-arm.git
cd cheat-catching-chess-arm
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**Linux / macOS**

```bash
git clone https://github.com/neomon-dev/cheat-catching-chess-arm.git
cd cheat-catching-chess-arm
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Stockfish is optional (`sudo apt install stockfish`, or set `STOCKFISH_PATH`).

### Offline

No Cyberwave account and no credits. The demo renders its own overhead frames and drives a mock arm through a legal move and three cheats:

```bash
python scripts/demo_offline.py
pytest
```

### Live in MuJoCo

You need a Cyberwave API key and a network that allows outbound `mqtt.cyberwave.com:8883`. Every mode below starts a **billable** MuJoCo simulation and stops it when the script exits, including on errors and Ctrl+C.

```powershell
$env:CYBERWAVE_API_KEY = "your_key_here"
python scripts/run_live_mujoco.py --demo
python scripts/run_live_mujoco.py --interactive
python scripts/run_live_mujoco.py --watch
```

On Linux/macOS use `export CYBERWAVE_API_KEY=your_key_here`.

- `--check-motion` parks the arm, hovers over e4, opens and closes the gripper, reads the encoders back and grabs one frame.
- `--demo` checks the start position from the camera, then runs five turns: legal `e2e4` with an engine reply, illegal `e4c4`, an illegal capture by that pawn, a nudged king, and a stolen pawn.
- `--interactive` lets you cheat yourself, by command or by moving pieces in the Cyberwave viewer and pressing Enter.
- `--watch` polls the camera every 1.5 s. Move, add or remove a piece in the Cyberwave viewer and the arm reacts on its own once the board has read the same twice in a row, so it doesn't fire while you are still dragging. Ctrl+C stops it after the current step.

Watch options: `--poll-interval 2.0` (seconds between reads), `--stable-reads 3` (matching reads before acting), `--overlay-path my_overlay.png`.

### Interactive commands

| Command | Effect |
|---|---|
| Enter | you moved pieces in the viewer; referee the board now |
| `move e2 e4` | move a piece (legal or not) |
| `nudge e8` | push a piece off its square centre |
| `remove e4` | take a piece off the board |
| `add d4`, `add d4 black` | sneak a spare pawn onto an empty square (white unless you name the colour) |
| `illegal` | a pawn of the side to move jumps sideways or diagonally |
| `phantom` | the spare pawn appears on an empty centre square |
| `theft` | a piece vanishes; the arm brings in a spare of the same colour and kind, or stops if there isn't one |
| `swap` | a white and a black piece trade squares; the arm swaps them back through a free square |
| `double` | two pieces of the side to move jump illegally at the same time; the arm puts the whole position back |
| `watch` | switch to watch mode; Ctrl+C brings you back to the prompt |
| `board`, `reset`, `help`, `quit` | |

The one-word cheats pick their squares from the current position, so they keep working as the game goes on.

After every turn the terminal prints the board as the camera saw it next to the board as it is now, with the changed squares in brackets, the side to move, the detected change and the ruling. The output is plain ASCII, so it looks the same in Windows PowerShell 5.1.

```
   CAMERA SAW                         BOARD NOW
     a  b  c  d  e  f  g  h             a  b  c  d  e  f  g  h
   +------------------------+         +------------------------+
 8 | .  .  .  .  k  .  .  r | 8     8 | .  .  .  .  k  .  .  r | 8
 7 | .  .  .  .  p  .  .  . | 7     7 | .  .  .  .  p  .  .  . | 7
 ...
 2 | .  .  . [P][.] .  .  . | 2     2 | .  .  .  .  P  .  .  . | 2
 1 | .  .  .  .  K  .  .  R | 1     1 | .  .  .  .  K  .  .  R | 1
   +------------------------+         +------------------------+
 side to move : white
 detected     : e2 -> d2
 ruling       : ILLEGAL
 result       : OK  (retries 0)
```

Each detection also rewrites `artifacts/live_vision_overlay.png`: the overhead frame with the 64-square grid, the pieces it found, the changed squares and an arrow for the move, under a coloured banner with the ruling. Numbered before/after frames for every turn go to `artifacts/live_frames/`.

## Project layout

```
src/chess_arm/
  board.py        square names, board millimetres, tray slots
  vision.py       homography, square occupancy, piece centres, annotated frames
  engine.py       python-chess with Stockfish or minimax
  sabotage.py     the referee: legal / illegal / swap / phantom / missing / displaced
  kinematics.py   IK, joint limits, reach check
  so101_kin.py    SO-101 link lengths from the catalog model
  planner.py      pick-lift-carry-release trajectories, cosine easing
  motion.py       straight gripper paths and their speed profiles
  robot.py        mock arm for offline runs, Cyberwave adapter for the live twin
  controller.py   look, decide, act, look again, retry once
  watch.py        camera polling with a stability check
  presets.py      the one-word cheats
  hud.py          ASCII board, rulings, vision overlay
  metrics.py      run summary
scripts/
  demo_offline.py           offline demo
  run_live_mujoco.py        live check, demo, interactive and watch modes
  make_assets.py            builds the board and piece GLBs in assets/
  upload_assets.py          uploads them to Cyberwave
  setup_scene.py            board and pieces for the current scene
  setup_scene_cylinders.py  first scene, with cylinders as pieces
  setup_cameras.py          overhead and hero cameras
  cw_common.py              shared Cyberwave helpers
config/scene_config.json    twin ids, board geometry, camera corners
tests/                      pytest suite, plus a saved MuJoCo overhead frame
```

## Notes

- Port 8883 must be reachable. Some campus and office networks block it, and then the arm gets no joint commands.
- Don't set `CYBERWAVE_WORKSPACE_ID`. With it set, the SO-101 catalog asset comes back as "not found".
- MuJoCo can take a minute or two to start, especially right after a previous run. The script waits up to 240 s.
- The arm would spawn lying across the board, so its parked pose is saved before the simulation starts.
- The camera can't tell piece types apart, so a promotion is assumed to be a queen, and swapping two pieces of the same colour is invisible to it. The `swap` cheat always swaps a white piece with a black one.
- In this scene the SO-101's jaws do not collide with the chess pieces (closing them on a pawn goes straight through it), and a piece cannot be moved over MQTT, only by the teleport call, which takes about 0.6 s. So from the moment the jaws close until they open, the held piece is streamed: about 20 teleports a second, several in flight at once, each aimed at where the planned gripper will be when it lands. The piece rides within a couple of centimetres of the jaws, but MuJoCo still pulls it down a little between two landings, so it can bob slightly on the way. It is always stood upright where it is set down.
- The spare tray holds one white and one black pawn. A stolen king or rook can't be replaced, so the arm stops and asks for it.
- A piece someone drags off the board in the Cyberwave viewer can't be fetched back: the SDK has no call that reports where a simulated piece is. A spare is used instead, if the tray has the right one.
- An illegal capture (for example `move e2 e7`, a pawn taking the pawn in front of it) is undone in two steps: the arm puts the mover back, then brings the captured piece back to its square. The `move` command sets a captured piece down in a free spare-tray slot, where a player would put it and where the arm can reach it, so the arm returns the real piece. If the captured piece left the table and no spare of the same colour and kind is in the tray, the arm stops after the first step and asks for it to be put back by hand. Tested live with a captured pawn (`move e2 e7`) and a captured rook (`move e2 h8`).
- `setup_scene.py` refuses to run if the scene already exists, so you don't end up with duplicate twins.

Built for Cyberwave Builders Cohort 3.
