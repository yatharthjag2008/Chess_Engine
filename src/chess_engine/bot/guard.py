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

import json
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np

from chess_engine.bot.sampling import SamplingSettings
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


# --------------------------------------------------------------------------- the fitted settings per rating


@dataclass(frozen=True)
class RatingSettings:
    """How a bot of one rating picks its moves: carefulness and guard, from the fitted dial, and ``input``: the
    rating the model is told to imitate (a calibrated dial's label is a measured strength, which can differ)."""

    sampling: SamplingSettings
    guard: GuardSettings
    input: int | None = None


class GuardedDial:
    """The fitted dial (site/data/dial.json from scripts/fit_guard.py): settings for any rating, interpolated between
    the fitted ratings exactly as the website's dial.js does (the end settings beyond them)."""

    def __init__(self, data: dict) -> None:
        if data.get("kind") != "guarded" or len(data.get("points", [])) < 2:
            raise ValueError("not a guarded dial (make one with scripts/fit_guard.py)")
        self.points = sorted(data["points"], key=lambda p: p["label"])
        self.depth = int(data.get("depth", 10))
        self.min, self.max = int(data["min"]), int(data["max"])

    @classmethod
    def load(cls, path: str | Path) -> GuardedDial:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def settings_for(self, rating: float) -> RatingSettings:
        labels = [p["label"] for p in self.points]
        if rating <= labels[0]:
            i, t = 0, 0.0
        elif rating >= labels[-1]:
            i, t = len(labels) - 2, 1.0
        else:
            j = next(k for k, label in enumerate(labels) if label >= rating)
            i, t = (j - 1, 1.0) if labels[j] == rating else (j - 1, (rating - labels[j - 1]) / (labels[j] - labels[j - 1]))
        a, b = self.points[i], self.points[i + 1]

        def mix(key: str, default: float = 1.0) -> float:
            x, y = a.get(key, default), b.get(key, default)
            return y if t >= 1 else x if t <= 0 else x + t * (y - x)

        imitated = a.get("input", a["label"]), b.get("input", b["label"])
        return RatingSettings(SamplingSettings(temperature=mix("temperature"), min_prob=mix("min_prob")),
                              GuardSettings(keep_mistake=mix("keep_mistake"), keep_blunder=mix("keep_blunder"),
                                            depth=self.depth, keep_inaccuracy=mix("keep_inaccuracy")),
                              round(imitated[1] if t >= 1 else imitated[0] if t <= 0
                                    else imitated[0] + t * (imitated[1] - imitated[0])))


class GuardJudge:
    """A Stockfish judge for the guard that several threads can share (the API serves games in parallel)."""

    def __init__(self, analyzer) -> None:
        self.analyzer = analyzer
        self._lock = threading.Lock()

    def move_values(self, board: chess.Board, moves: Sequence[chess.Move]) -> tuple[int, dict[str, int]]:
        with self._lock:
            return self.analyzer.move_values(board, moves)

    def close(self) -> None:
        with self._lock:
            if hasattr(self.analyzer, "close"):
                self.analyzer.close()


@dataclass
class Guard:
    """The dial and the judge: what a bot needs to play with the guard."""

    dial: GuardedDial
    judge: object

    def settings_for(self, rating: float) -> RatingSettings:
        return self.dial.settings_for(rating)

    def close(self) -> None:
        if hasattr(self.judge, "close"):
            self.judge.close()


def guard_from_config(cfg, log=None) -> Guard | None:
    """The guard the config asks for (bot.guard, bot.guard_dial), or None (switched off, no fitted dial, or no
    Stockfish; ``log`` is told why, once)."""
    say = log or (lambda message: None)
    if not cfg.bot.guard:
        return None
    try:
        dial = GuardedDial.load(cfg.bot.guard_dial)
    except (OSError, ValueError) as exc:
        say(f"no blunder guard: {exc}")
        return None
    from chess_engine.review.engine import StockfishAnalyzer
    from chess_engine.stockfish import StockfishError, find_stockfish

    try:
        command = str(find_stockfish(cfg.stockfish.path))
    except StockfishError:
        say("no blunder guard: Stockfish not found (the bot plays without it)")
        return None
    return Guard(dial, GuardJudge(StockfishAnalyzer(command, depth=dial.depth, multipv=1,
                                                     threads=cfg.stockfish.threads, hash_mb=cfg.stockfish.hash_mb)))

