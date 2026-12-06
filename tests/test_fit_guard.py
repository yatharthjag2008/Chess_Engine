"""scripts/fit_guard.py: its grid arithmetic is the blunder guard's (chess_engine.bot.guard)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from chess_engine.bot.guard import GuardSettings, guarded_probabilities
from chess_engine.bot.sampling import SamplingSettings, adjust_probabilities

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("fit_guard", ROOT / "scripts" / "fit_guard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


POSITIONS = [
    {"moves": ["a", "b", "c", "d"], "probs": [0.5, 0.3, 0.15, 0.05], "best": 0, "played": "b",
     "values": {"a": 0, "b": -130, "c": -250, "d": -700}},
    {"moves": ["a", "b"], "probs": [0.6, 0.4], "best": 50, "played": "a", "values": {"a": -800, "b": -900}},     # all blunders
    {"moves": ["a", "b", "c"], "probs": [0.4, 0.4, 0.2], "best": 9999, "played": "a", "values": {"a": 9999, "b": 0, "c": 20}},
]


def test_the_grid_matches_the_guard_move_by_move() -> None:
    script = _script()
    base = (0.7, 0.04)
    guard = GuardSettings(keep_mistake=0.3, keep_blunder=0.1, keep_inaccuracy=0.6)
    expected = np.zeros(5)
    for p in POSITIONS:
        play = adjust_probabilities(np.array(p["probs"]), SamplingSettings(temperature=base[0], min_prob=base[1]))
        play = guarded_probabilities(p["moves"], play, p["best"], p["values"], guard)
        expected += sum(q * script.measures(p["best"], p["values"][u]) for u, q in zip(p["moves"], play) if q > 0)
    expected /= len(POSITIONS)
    assert np.allclose(script.bot(POSITIONS, base, guard), expected)


def test_a_fit_finds_a_guard_that_matches() -> None:
    script = _script()
    fit = script.fit_band(POSITIONS)
    assert fit["bot"]["blunders"] <= fit["bot_without_guard"]["blunders"]
    assert {"temperature", "min_prob", "keep_inaccuracy", "keep_mistake", "keep_blunder"} <= set(fit)
