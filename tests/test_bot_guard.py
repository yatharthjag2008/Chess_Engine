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


# --------------------------------------------------------------------------- the fitted dial, in the Python bots


def _dial():
    from chess_engine.bot.guard import GuardedDial

    return GuardedDial({"kind": "guarded", "depth": 10, "min": 900, "max": 2300, "points": [
        {"label": 900, "temperature": 1.0, "min_prob": 0.02, "keep_inaccuracy": 1.0, "keep_mistake": 0.5, "keep_blunder": 0.4},
        {"label": 2300, "temperature": 0.5, "min_prob": 0.05, "keep_inaccuracy": 0.2, "keep_mistake": 0.1, "keep_blunder": 0.0}]})


def test_dial_settings_interpolate_as_the_website_does() -> None:
    dial = _dial()
    mid = dial.settings_for(1600)
    assert mid.sampling.temperature == pytest.approx(0.75) and mid.sampling.min_prob == pytest.approx(0.035)
    assert mid.guard.keep_blunder == pytest.approx(0.2) and mid.guard.keep_inaccuracy == pytest.approx(0.6)
    assert dial.settings_for(2300).guard.keep_mistake == 0.1, "exact at the ends"
    assert dial.settings_for(400).sampling.temperature == 1.0 and dial.settings_for(3000).guard.keep_blunder == 0.0
    from chess_engine.bot.guard import GuardedDial

    with pytest.raises(ValueError, match="guarded"):
        GuardedDial({"kind": "ladder", "points": []})


def test_the_committed_dial_loads() -> None:
    from pathlib import Path

    from chess_engine.bot.guard import GuardedDial

    dial = GuardedDial.load(Path(__file__).resolve().parents[1] / "site" / "data" / "dial.json")
    assert 800 <= dial.min < 1500 and 2300 <= dial.max <= 2400, "the measured range (it depends on the model)"
    assert dial.settings_for(2300).guard.keep_blunder <= dial.settings_for(900).guard.keep_blunder


def test_guard_from_config_says_why_it_is_off(default_config, tmp_path, monkeypatch) -> None:
    from chess_engine.bot import guard as guard_module

    said = []
    off = default_config.model_copy(update={"bot": default_config.bot.model_copy(update={"guard": False})})
    assert guard_module.guard_from_config(off, said.append) is None and said == []
    missing = default_config.model_copy(update={"bot": default_config.bot.model_copy(
        update={"guard_dial": tmp_path / "none.json"})})
    assert guard_module.guard_from_config(missing, said.append) is None and said[-1].startswith("no blunder guard")

    from chess_engine import stockfish as stockfish_module

    def no_stockfish(path=None):
        raise stockfish_module.StockfishError("not installed")

    monkeypatch.setattr(stockfish_module, "find_stockfish", no_stockfish)
    assert guard_module.guard_from_config(default_config, said.append) is None
    assert said[-1] == "no blunder guard: Stockfish not found (the bot plays without it)"


def test_a_guarded_bot_follows_its_current_rating_and_keeps_a_chosen_sampling() -> None:
    from chess_engine.bot.guard import Guard
    from chess_engine.bot.player import make_bot
    from chess_engine.bot.sampling import SamplingSettings

    predictor = small_predictor()
    guard = Guard(_dial(), _Judge("none"))
    bot = make_bot(predictor, 900, SamplingSettings(), guard, seed=1)
    assert bot.current_settings()[0].temperature == 1.0
    bot.rating = 2300                                       # live adaptive difficulty moved it
    sampling, settings, judge = bot.current_settings()
    assert sampling.temperature == 0.5 and settings.keep_blunder == 0.0 and judge is guard.judge
    chosen = make_bot(predictor, 2300, SamplingSettings(temperature=0.9), guard, explicit_sampling=True)
    assert chosen.current_settings()[0].temperature == 0.9 and chosen.current_settings()[1].keep_blunder == 0.0
    bot.choose_move(chess.Board())
    assert guard.judge.calls == 1


@pytest.mark.stockfish
def test_a_guarded_bot_with_real_stockfish(default_config, stockfish) -> None:
    from chess_engine.bot.guard import guard_from_config
    from chess_engine.bot.player import make_bot
    from chess_engine.bot.sampling import SamplingSettings

    guard = guard_from_config(default_config)
    assert guard is not None
    try:
        bot = make_bot(small_predictor(), 2300, SamplingSettings(), guard, seed=3)
        board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        assert bot.choose_move(board).move in board.legal_moves
    finally:
        guard.close()


def test_a_calibrated_dial_maps_a_strength_to_the_rating_imitated() -> None:
    """A calibrated dial's label is a measured strength; its points say which rating the model imitates for it."""
    from chess_engine.bot.guard import Guard, GuardedDial
    from chess_engine.bot.player import make_bot
    from chess_engine.bot.sampling import SamplingSettings

    dial = GuardedDial({"kind": "guarded", "depth": 10, "min": 800, "max": 2000, "points": [
        {"label": 800, "input": 900, "temperature": 1.0, "min_prob": 0.02, "keep_mistake": 1, "keep_blunder": 1},
        {"label": 2000, "input": 2300, "temperature": 0.2, "min_prob": 0.05, "keep_mistake": 0, "keep_blunder": 0}]})
    assert [dial.settings_for(r).input for r in (500, 800, 1400, 2000, 2500)] == [900, 900, 1600, 2300, 2300]
    assert _dial().settings_for(1600).input == 1600, "without inputs a label is the rating imitated"

    asked = []
    predictor = small_predictor()
    predict = predictor.predict

    def spy(board, rating, **kwargs):
        asked.append((rating, kwargs["opp_ratings"]))
        return predict(board, rating, **kwargs)

    predictor.predict = spy
    bot = make_bot(predictor, 1400, SamplingSettings(), Guard(dial, _Judge("none")), seed=1)
    assert bot.model_rating == 1600 and bot.rating == 1400
    bot.choose_move(chess.Board())
    assert asked == [(1600, 1600)]
    assert make_bot(small_predictor(), 1400, SamplingSettings()).model_rating == 1400
