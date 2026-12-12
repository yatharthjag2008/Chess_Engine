"""scripts/calibrate_dial.py: the strength path, the games still to play, and the dial built from measurements."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from chess_engine.eval.dial import calibrate

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("calibrate_dial", ROOT / "scripts" / "calibrate_dial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fitted() -> dict:
    return json.loads((ROOT / "reports" / "accuracy" / "laptop_64x6" / "fitted_dial.json").read_text(encoding="utf-8"))


def test_the_path_runs_from_loose_to_strict_through_the_fitted_settings() -> None:
    script = _script()
    fitted = _fitted()
    path = script.build_path(fitted)
    for p in fitted["points"]:                      # the fitted settings, exactly, at their own ratings
        s = path.settings_for(p["label"])
        assert s.input == p["label"] and s.sampling.temperature == p["temperature"]
        assert s.guard.keep_blunder == p["keep_blunder"]
    low, high = path.settings_for(500), path.settings_for(2900)
    assert low.input == 900 and low.guard.off and low.sampling.temperature > 1
    assert high.input == 2300 and high.guard.keep_inaccuracy == 0 and high.sampling.temperature < 0.1
    assert path.settings_for(800).input == 900, "between the extension and the fitted 900, still 900 players"


def test_only_new_games_are_scheduled() -> None:
    script = _script()
    keys = {p.key for p in script.new_pairings()}
    assert "bot:900 vs bot:1200" not in keys and "bot:900 vs sf:1320" not in keys      # the guarded run has these
    assert {"bot:700 vs bot:900", "bot:2300 vs bot:2400", "bot:2800 vs bot:2900", "bot:500 vs sf:1320",
            "bot:2900 vs sf:2500", "bot:1800 vs bot:1950", "bot:2600 vs sf:2200"} <= keys
    assert "bot:2500 vs bot:2700" not in keys, "a position added between them: neighbours are the new pairs"


def test_check_games_count_at_the_path_positions_their_labels_played() -> None:
    script = _script()
    record = {"pairing": "bot:2000 vs sf:1600", "white_key": "sf:1600", "black_key": "bot:2000", "result": "0-1"}
    moved = script.on_path([record], {2000: 2569})[0]
    assert (moved["pairing"], moved["white_key"], moved["black_key"]) == ("bot:2569 vs sf:1600", "sf:1600", "bot:2569")
    assert moved["result"] == "0-1" and record["pairing"] == "bot:2000 vs sf:1600", "the original is left alone"


def test_the_dial_spaces_labels_by_measured_strength() -> None:
    script = _script()
    path = script.build_path(_fitted())
    measured = {500: 600, 700: 790, 900: 1080, 1200: 1230, 1500: 1227, 1800: 1270, 2100: 1560, 2300: 1562,
                2500: 1700, 2700: 1850, 2900: 1900}
    bots = [{"dial": x, "measured": m, "interval": [m - 100, m + 100]} for x, m in measured.items()]
    calibration = calibrate(bots, anchor=1500)
    dial = script.calibrated_dial(calibration, path)
    labels = [p["label"] for p in dial["points"]]
    assert labels == sorted(labels) and labels[0] == dial["min"] and labels[-1] == dial["max"]
    assert dial["max"] <= 2400 and dial["min"] >= 800
    at = {p["label"]: p for p in dial["points"]}
    assert 1500 in at and at[1500]["input"] <= 1500, "the anchor plays at (or below, on a plateau) the fitted 1500"
    assert at[dial["max"]]["input"] == 2300 and at[dial["max"]]["path"] > 2300, "the top is the strict extension"
    # 1200 and 1500 measured alike, so their labels collapse: the dial skips the settings in between
    assert calibration.label_for(1200) == pytest.approx(calibration.label_for(1500))


def test_a_dial_needs_a_range() -> None:
    script = _script()
    bots = [{"dial": x, "measured": 1000, "interval": [900, 1100]} for x in (900, 1500, 2300)]
    with pytest.raises(ValueError, match="span too little"):
        script.calibrated_dial(calibrate(bots, anchor=1500), script.build_path(_fitted()))


def test_a_new_model_is_calibrated_from_scratch() -> None:
    script = _script()
    path = script.positions(fresh=True)
    assert {row[0] for row in script.BELOW} | {row[0] for row in script.ABOVE} | {1500} <= set(path)
    keys = {p.key for p in script.new_pairings(fresh=True)}
    for x in path:
        assert any(k.startswith(f"bot:{x} vs sf:") for k in keys), f"position {x} plays Stockfish"
    for a, b in zip(path, path[1:]):
        assert f"bot:{a} vs bot:{b}" in keys, "every neighbour pair is new"
    assert "bot:900 vs bot:1200" in keys and "bot:900 vs sf:1320" in keys     # played before only for the laptop model


def _games(pairings, strength) -> list[dict]:
    """Made-up games: each pairing's 20 games split as an Elo model with these strengths expects."""
    def elo(key: str) -> float:
        kind, value = key.split(":")
        return strength(int(value)) if kind == "bot" else float(value)

    out = []
    for p in pairings:
        expected = 1 / (1 + 10 ** ((elo(p.b) - elo(p.a)) / 400))
        wins = round(20 * expected)
        for i in range(20):
            white, black = (p.a, p.b) if i % 2 == 0 else (p.b, p.a)
            a_wins = i < wins
            result = ("1-0" if white == p.a else "0-1") if a_wins else ("0-1" if white == p.a else "1-0")
            out.append({"pairing": p.key, "index": i, "white_key": white, "black_key": black, "white": white,
                        "black": black, "result": result, "termination": "checkmate", "plies": 60,
                        "adjudicated": False, "moves": []})
    return out


def test_a_fresh_calibration_writes_a_dial(tmp_path) -> None:
    script = _script()
    config = tmp_path / "config.yaml"
    config.write_text("bot:\n  model: checkpoints/never_measured/best_model.pt\n", encoding="utf-8")
    out = tmp_path / "calibration"
    out.mkdir()
    games = _games(script.new_pairings(fresh=True), lambda x: 600 + 0.6 * (x - 500))
    (out / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games), encoding="utf-8")
    fitted = ROOT / "reports" / "accuracy" / "laptop_64x6" / "fitted_dial.json"
    dial_path = tmp_path / "dial.json"
    assert script.main(["--config", str(config), "--fitted", str(fitted), "--out", str(out), "--dial", str(dial_path),
                        "--analyze-only", "--bootstrap", "20"]) == 0
    dial = json.loads(dial_path.read_text(encoding="utf-8"))
    labels = [p["label"] for p in dial["points"]]
    assert labels == sorted(labels) and dial["min"] >= 800 and dial["max"] <= 2400
    assert "all played for this calibration" in (out / "calibration.md").read_text(encoding="utf-8")
    assert not (ROOT / "reports" / "elo" / "never_measured_best_model_guarded").exists()


def test_reused_games_named_but_missing_is_an_error(tmp_path) -> None:
    script = _script()
    assert script.main(["--reuse", str(tmp_path / "nothing"), "--out", str(tmp_path / "o"),
                        "--dial", str(tmp_path / "d.json"), "--analyze-only"]) == 1
