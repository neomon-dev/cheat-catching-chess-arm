"""Watch the overhead camera and react when the board settles into a new state.

BoardWatcher polls a camera every few seconds. A reading that differs
from the engine position has to repeat stable_reads times in a row (the
same occupancy and the same off-centre squares) before it counts, so a
piece that is still being dragged does not set the arm off. When the
handler reports failure for a change (an unexplained change, an empty
spare tray) that same board state is not handled again until it changes,
so the arm does not loop on it.

sync_tracked_positions brings the simulation grasp assist's record of
piece positions in line with what the camera sees, for pieces a person
moved in the Cyberwave viewer rather than through this program.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from chess_arm.vision import BoardObservation


def board_signature(observation: BoardObservation, offset_threshold_mm: float = 6.0) -> tuple:
    """Occupancy plus the set of off-centre squares, comparable between frames."""
    occupancy = tuple(sorted(observation.occupancy_map().items()))
    displaced = []
    for square, sighting in observation.squares.items():
        if sighting.occupancy == "empty":
            continue
        dx, dy = sighting.offset_mm
        if math.hypot(dx, dy) > offset_threshold_mm:
            displaced.append(square)
    return occupancy, tuple(sorted(displaced))


def expected_signature(expected: dict[str, str]) -> tuple:
    return tuple(sorted(expected.items())), ()


@dataclass
class WatchStats:
    polls: int = 0
    handled: int = 0
    ignored_unstable: int = 0
    results: list[Any] = field(default_factory=list)


class BoardWatcher:
    """Poll observe() and call handle(observation) once per stable board change.

    expected() returns the engine's square -> colour map and is re-read
    every poll, so it follows the game. handle() acts on the change and
    returns an object with an ok attribute. should_stop() is checked
    between polls and during the wait, so Ctrl+C never cuts an arm motion
    in half.
    """

    def __init__(
        self,
        observe: Callable[[], BoardObservation],
        expected: Callable[[], dict[str, str]],
        handle: Callable[[BoardObservation], Any],
        *,
        poll_interval_s: float = 1.5,
        stable_reads: int = 2,
        offset_threshold_mm: float = 6.0,
        sleep: Callable[[float], None] = time.sleep,
        should_stop: Callable[[], bool] = lambda: False,
        log: Callable[[str], None] = print,
    ) -> None:
        if stable_reads < 1:
            raise ValueError("stable_reads must be at least 1")
        self.observe = observe
        self.expected = expected
        self.handle = handle
        self.poll_interval_s = max(0.0, float(poll_interval_s))
        self.stable_reads = stable_reads
        self.offset_threshold_mm = offset_threshold_mm
        self.sleep = sleep
        self.should_stop = should_stop
        self.log = log
        self.stats = WatchStats()
        self._candidate: tuple | None = None
        self._count = 0
        self._blocked: tuple | None = None

    def poll_once(self) -> Any:
        """One camera read. Returns the handler's result when it fired, else None."""
        observation = self.observe()
        self.stats.polls += 1
        signature = board_signature(observation, self.offset_threshold_mm)
        if signature == expected_signature(self.expected()):
            self._candidate, self._count, self._blocked = None, 0, None
            return None
        if self._blocked is not None and signature == self._blocked:
            return None
        if signature == self._candidate:
            self._count += 1
        else:
            if self._candidate is not None:
                self.stats.ignored_unstable += 1
            self._candidate, self._count = signature, 1
        if self._count < self.stable_reads:
            return None
        self._candidate, self._count = None, 0
        result = self.handle(observation)
        self.stats.handled += 1
        self.stats.results.append(result)
        if result is not None and not getattr(result, "ok", True):
            self._blocked = signature
            self.log("waiting: fix the board by hand (or reset); this state will not be handled again")
        else:
            self._blocked = None
        return result

    def run(self, max_polls: int | None = None) -> WatchStats:
        """Poll until should_stop() or max_polls. Returns the stats."""
        while not self.should_stop():
            if max_polls is not None and self.stats.polls >= max_polls:
                break
            self.poll_once()
            self._wait()
        return self.stats

    def _wait(self) -> None:
        remaining = self.poll_interval_s
        while remaining > 1e-9 and not self.should_stop():
            step = min(0.1, remaining)
            self.sleep(step)
            remaining -= step


class StopFlag:
    """Ctrl+C latch: the first SIGINT asks the watcher to stop after the current action."""

    def __init__(self) -> None:
        self.requested = False

    def __call__(self) -> bool:
        return self.requested


def sync_tracked_positions(
    positions: dict[str, tuple[float, float]],
    twin_colors: dict[str, str],
    geometry: Any,
    observation: BoardObservation,
    *,
    on_board: Callable[[float, float], bool],
    off_board_spot: tuple[float, float] = (300.0, -40.0),
) -> list[str]:
    """Update positions (twin id -> world mm) to match the camera. Returns change notes.

    A tracked piece whose square now reads empty or the other colour has
    left it. Each occupied square with no tracked piece of its colour gets
    the closest piece of that colour that left a square, or failing that
    one tracked off the board (a spare or an earlier stolen piece). Pieces
    that left and arrived nowhere are booked at off_board_spot.
    """
    seen = observation.occupancy_map()
    on_square: dict[str, list[str]] = {}
    for twin_id, (x, y) in positions.items():
        if on_board(x, y):
            square = geometry.mm_to_square(x, y)
            if square is not None:
                on_square.setdefault(square, []).append(twin_id)
    left: list[str] = []
    claimed: set[str] = set()
    for square, twins in on_square.items():
        keep = None
        for twin_id in twins:
            if keep is None and seen.get(square) == twin_colors.get(twin_id):
                keep = twin_id
            else:
                left.append(twin_id)
        if keep is not None:
            claimed.add(square)
            cx, cy, _z = geometry.square_center_mm(square)
            dx, dy = observation.offset_mm(square)
            positions[keep] = (cx + dx, cy + dy)
    off_board = [t for t, (x, y) in positions.items() if not on_board(x, y)]
    notes: list[str] = []
    for square in sorted(seen):
        color = seen[square]
        if color == "empty" or square in claimed:
            continue
        cx, cy, _z = geometry.square_center_mm(square)
        pool = [t for t in left if twin_colors.get(t) == color]
        pool.sort(key=lambda t: math.hypot(positions[t][0] - cx, positions[t][1] - cy))
        if not pool:
            pool = [t for t in off_board if twin_colors.get(t) == color]
        if not pool:
            notes.append(f"{square}: {color} piece seen but no tracked twin of that colour is free")
            continue
        twin_id = pool[0]
        if twin_id in left:
            left.remove(twin_id)
        if twin_id in off_board:
            off_board.remove(twin_id)
        x0, y0 = positions[twin_id]
        before = geometry.mm_to_square(x0, y0) if on_board(x0, y0) else "off board"
        dx, dy = observation.offset_mm(square)
        positions[twin_id] = (cx + dx, cy + dy)
        notes.append(f"tracked {color} piece {before} -> {square}")
    for index, twin_id in enumerate(left):
        before = geometry.mm_to_square(*positions[twin_id])
        positions[twin_id] = (off_board_spot[0] + 25.0 * index, off_board_spot[1])
        notes.append(f"tracked {twin_colors.get(twin_id, '?')} piece {before} -> off board")
    return notes
