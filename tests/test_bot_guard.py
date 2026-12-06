"""The blunder guard (chess_engine.bot.guard) and the bot with it."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from bot_helpers import small_predictor
from chess_engine.bot.guard import GuardSettings, guard_weights, guarded_probabilities, move_class
from chess_engine.bot.player import BotPlayer
from chess_engine.review.classify import MoveClass


def test_classes_follow_the_review() -> None:
    assert move_class(0, 0) is MoveClass.BEST
    assert move_class(0, -60) is MoveClass.GOOD            # about 5.5 win-% points
    assert move_class(0, -250) is MoveClass.MISTAKE        # about 21 points
    assert move_class(0, -600) is MoveClass.BLUNDER
    assert move_class(9999, 0) is MoveClass.BLUNDER, "missing a mate in one"


def test_weights_and_probabilities() -> None:
    s = GuardSettings(keep_mistake=0.5, keep_blunder=0.1)
    values = {"a": 0, "b": -250, "c": -600}
    assert guard_weights(0, values, s) == {"a": 1.0, "b": 0.5, "c": 0.1}
    p = guarded_probabilities(["a", "b", "c", "d"], np.array([0.4, 0.2, 0.3, 0.1]), 0, values, s)
    expected = np.array([0.4, 0.1, 0.03, 0.1]) / 0.63
    assert np.allclose(p, expected), "an unjudged move keeps its chance"
    lost = guarded_probabilities(["a", "b"], np.array([0.5, 0.5]), 0, {"a": -900, "b": -900}, GuardSettings(0, 0))
    assert np.allclose(lost, [0.5, 0.5]), "everything a blunder: the model's chances stay"
    assert GuardSettings().off and not s.off
    small = GuardSettings(keep_inaccuracy=0.5)
    assert guard_weights(0, {"a": 0, "i": -130}, small) == {"a": 1.0, "i": 0.5}, "an inaccuracy (about 11 points)"
    assert not small.off
    with pytest.raises(ValueError):
        GuardSettings(keep_blunder=1.5)


class _Judge:
    """Says the model's favourite is a blunder and every other move is fine."""

    def __init__(self, bad: str) -> None:
        self.bad, self.calls = bad, 0

    def move_values(self, board, moves):
        self.calls += 1
        return 0, {m.uci(): (-900 if m.uci() == self.bad else 0) for m in moves}


def test_the_guarded_bot_avoids_blunders_it_judges() -> None:
    from chess_engine.bot.sampling import SamplingSettings

    predictor = small_predictor()
    board = chess.Board()
    favourite = predictor.predict(board, 1500).moves[0].move.uci()
    judge = _Judge(favourite)
    bot = BotPlayer(predictor, 1500, SamplingSettings(temperature=0), seed=1)
    assert bot.choose_move(board).move.uci() == favourite, "greedy, no guard"
    guarded = BotPlayer(predictor, 1500, SamplingSettings(min_prob=0.0), seed=1,
                        guard=GuardSettings(keep_blunder=0.0), judge=judge)
    picks = {guarded.choose_move(board).move.uci() for _ in range(30)}
    assert favourite not in picks and judge.calls == 30
