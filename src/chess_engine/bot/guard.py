"""A blunder guard: the bot blunders only as often as real players of its rating.

The model picks moves the way players of a rating do, but the small laptop model blunders more than the players it
imitates (scripts/accuracy_match.py: 9.1 blunders per 100 moves imitating 2200+ players, who make 1.4). Before the
bot plays, Stockfish judges each move it might play (one search for the best value, one limited to those moves), and
the review's classes are applied: losing at least 20 win-% points is a mistake, at least 30 a blunder. A mistake
keeps ``keep_mistake`` of its chance and a blunder ``keep_blunder`` (an inaccuracy, 10 points, ``keep_inaccuracy``);
every other move keeps all of it, and the
chances are renormalized. ``keep_*`` are fitted per rating so the bot makes as many mistakes and blunders per 100
moves as real players of that rating (scripts/fit_guard.py). When every candidate is a blunder (a lost position),
the weights cancel out and the bot plays as the model says.

    weights = guard_weights(best_cp, {"e2e4": 30, "d1h5": -600}, GuardSettings(keep_blunder=0.2))
    probs = guarded_probabilities(ucis, probs, best_cp, values, settings)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from chess_engine.config import ReviewConfig
from chess_engine.review.classify import MoveClass, classify
from chess_engine.review.scoring import win_percent


@dataclass(frozen=True)
class GuardSettings:
    """How much of its chance a mistake and a blunder keep (1 = no guard), and Stockfish's search depth."""

    keep_mistake: float = 1.0
    keep_blunder: float = 1.0
    depth: int = 10
    keep_inaccuracy: float = 1.0

    def __post_init__(self) -> None:
        for name in ("keep_mistake", "keep_blunder", "keep_inaccuracy"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.depth < 1:
            raise ValueError("depth must be at least 1")

    @property
    def off(self) -> bool:
        return self.keep_mistake == 1 and self.keep_blunder == 1 and self.keep_inaccuracy == 1


def move_class(best_cp: int, cp: int, review: ReviewConfig | None = None) -> MoveClass:
    """The review's class of a move worth ``cp`` where the best is worth ``best_cp`` (the mover's view)."""
    review = review or ReviewConfig()
    lost = win_percent(best_cp) - win_percent(min(cp, best_cp))
    return classify(lost, cp >= best_cp, review)


def guard_weights(best_cp: int, values: Mapping[str, int], settings: GuardSettings,
                  review: ReviewConfig | None = None) -> dict[str, float]:
    """Each judged move's weight: ``keep_mistake`` for a mistake, ``keep_blunder`` for a blunder, else 1."""
    weights = {}
    for uci, cp in values.items():
        cls = move_class(best_cp, cp, review)
        weights[uci] = (settings.keep_blunder if cls is MoveClass.BLUNDER
                        else settings.keep_mistake if cls is MoveClass.MISTAKE
                        else settings.keep_inaccuracy if cls is MoveClass.INACCURACY else 1.0)
    return weights


def guarded_probabilities(ucis: Sequence[str], probs: np.ndarray, best_cp: int, values: Mapping[str, int],
                          settings: GuardSettings, review: ReviewConfig | None = None) -> np.ndarray:
    """The bot's chances after the guard (same order as ``ucis``). Moves without a judged value keep theirs; if the
    guard would leave nothing (every chance on moves it weighs 0), the chances are returned unchanged."""
    p = np.asarray(probs, dtype=np.float64)
    if settings.off:
        return p / p.sum()
    weights = guard_weights(best_cp, values, settings, review)
    guarded = p * np.array([weights.get(u, 1.0) for u in ucis])
    total = guarded.sum()
    return guarded / total if total > 0 else p / p.sum()
