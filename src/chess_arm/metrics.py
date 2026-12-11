"""Trial metrics for one offline (or, later, simulated) session.

Rates are fractions in ``0 .. 1``. A rate whose denominator is zero is
reported as ``None`` in JSON and as ``n/a`` in Markdown, so an empty
session does not look like a perfect score.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _format_rate(rate: float | None, numerator: int, denominator: int) -> str:
    if rate is None:
        return "n/a (0/0)"
    return f"{rate * 100:.0f}% ({numerator}/{denominator})"


@dataclass
class TrialMetrics:
    """Counters for engine moves, cheat detection, recovery, retries, and time."""

    engine_moves: int = 0
    engine_move_successes: int = 0
    cheat_cases: int = 0
    cheat_correct: int = 0
    classification_cases: int = 0
    classification_correct: int = 0
    recoveries: int = 0
    recovery_successes: int = 0
    retries: int = 0
    alerts: list[dict[str, Any]] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)
    started_s: float = field(default_factory=time.perf_counter)

    def record_engine_move(self, success: bool) -> None:
        self.engine_moves += 1
        if success:
            self.engine_move_successes += 1

    def record_recovery(self, success: bool) -> None:
        self.recoveries += 1
        if success:
            self.recovery_successes += 1

    def record_retry(self) -> None:
        self.retries += 1

    def record_alert(self, alert: dict[str, Any]) -> None:
        self.alerts.append(dict(alert))

    def record_classification(self, expected: str, detected: str) -> None:
        self.classification_cases += 1
        if expected == detected:
            self.classification_correct += 1

    def record_cheat(self, expected: str, detected: str) -> None:
        """Score one injected sabotage against the kind the controller reported."""
        self.cheat_cases += 1
        if expected == detected:
            self.cheat_correct += 1

    def record_turn(
        self,
        *,
        kind: str,
        ok: bool,
        retries: int,
        elapsed_s: float,
        trace: list[str],
    ) -> None:
        self.turns.append(
            {
                "kind": kind,
                "ok": ok,
                "retries": retries,
                "elapsed_s": round(elapsed_s, 4),
                "trace": list(trace),
            }
        )

    @property
    def move_success_rate(self) -> float | None:
        return _rate(self.engine_move_successes, self.engine_moves)

    @property
    def cheat_detection_accuracy(self) -> float | None:
        return _rate(self.cheat_correct, self.cheat_cases)

    @property
    def recovery_rate(self) -> float | None:
        return _rate(self.recovery_successes, self.recoveries)

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "move_success_rate": self.move_success_rate,
            "cheat_detection_accuracy": self.cheat_detection_accuracy,
            "recovery_rate": self.recovery_rate,
            "retry_count": self.retries,
            "engine_moves": self.engine_moves,
            "engine_move_successes": self.engine_move_successes,
            "cheat_cases": self.cheat_cases,
            "cheat_correct": self.cheat_correct,
            "classification_cases": self.classification_cases,
            "classification_correct": self.classification_correct,
            "recoveries": self.recoveries,
            "recovery_successes": self.recovery_successes,
            "alerts": self.alerts,
            "elapsed_s": round(self.elapsed_s, 4),
            "turns": self.turns,
        }

    def to_markdown(self) -> str:
        lines = [
            "### Trial metrics",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Move success rate | {_format_rate(self.move_success_rate, self.engine_move_successes, self.engine_moves)} |",
            f"| Cheat-detection accuracy | {_format_rate(self.cheat_detection_accuracy, self.cheat_correct, self.cheat_cases)} |",
            f"| Recovery rate | {_format_rate(self.recovery_rate, self.recovery_successes, self.recoveries)} |",
            f"| Retry count | {self.retries} |",
            f"| Alerts | {len(self.alerts)} |",
            f"| Elapsed | {self.elapsed_s:.2f} s |",
            "",
        ]
        return "\n".join(lines)

    def write_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    def write_markdown(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_markdown(), encoding="utf-8")
