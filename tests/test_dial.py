"""The honest rating dial (chess_engine.eval.dial, scripts/build_dial.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from chess_engine.eval.dial import calibrate, isotonic

ROOT = Path(__file__).resolve().parents[1]


def _bots(measured, width=200.0):
    return [{"dial": d, "measured": m, "interval": [m - width / 2, m + width / 2]}
            for d, m in zip([800, 1100, 1400, 1700, 2000, 2300], measured)]


def test_isotonic_pools_violators_by_weight() -> None:
    assert isotonic([1, 3, 2, 4], [1, 1, 1, 1]) == [1, 2.5, 2.5, 4]
    assert isotonic([1, 3, 2, 4], [1, 3, 1, 1]) == [1, 2.75, 2.75, 4], "the surer measurement counts more"
    assert isotonic([5, 4, 3], [1, 1, 1]) == [4, 4, 4]
    assert isotonic([1, 2], [1, 1]) == [1, 2]
    with pytest.raises(ValueError):
        isotonic([1], [0])


def test_labels_are_measured_differences_anchored_at_1500() -> None:
    c = calibrate(_bots([300, 300, 600, 900, 900, 1000]))
    labels = [round(p.label) for p in c.points]
    # strength at 1500: 600 + (900 - 600) / 3 = 700, so each label is 1500 + measured - 700
    assert labels == [1100, 1100, 1400, 1700, 1700, 1800]
    assert c.label_for(1500) == pytest.approx(1500)
    assert c.range() == (1100, 1800)
    assert c.input_for(1400) == 1400 and c.input_for(1550) == 1550
    assert c.input_for(1100) == 800, "the lowest input that plays that well"
    assert c.input_for(1750) == 2150, "past the plateau 1700-2000"
    assert c.input_for(500) == 800 and c.input_for(3000) == 2300, "the ends"
    for label in range(1100, 1801, 50):
        assert c.label_for(c.input_for(label)) == pytest.approx(label, abs=1), label


def test_an_inverted_pair_is_made_monotone() -> None:
    c = calibrate(_bots([300, 320, 650, 910, 830, 980]))
    fitted = [p.fitted for p in c.points]
    assert fitted == sorted(fitted)
    assert fitted[3] == pytest.approx(fitted[4]) == pytest.approx(870), "1700 and 2000 pooled"
    with pytest.raises(ValueError, match="anchor"):
        calibrate(_bots([1, 2, 3, 4, 5, 6]), anchor=3000)


def test_the_ladder_dial_builds_from_the_ladder_run(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("build_dial", ROOT / "scripts" / "build_dial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "dial.json"
    messages: list[str] = []
    assert module.main(["--out", str(out)], write=messages.append) == 0
    assert messages[0].startswith("dial ") and "(anchor 1500)" in messages[0]
    built = json.loads(out.read_text(encoding="utf-8"))
    assert [p["input"] for p in built["points"]] == [800, 1100, 1400, 1700, 2000, 2300]
    temperatures = [p["temperature"] for p in built["points"]]
    assert temperatures == sorted(temperatures, reverse=True), "stronger steps pick more carefully"
    assert 600 < built["anchor_strength"] < 900


def test_the_anchor_keeps_its_label_on_a_plateau() -> None:
    # 1200 and 1500 measured alike (their pooled labels differ from 1500 only by rounding): the label 1500 still plays
    # at the anchor 1500, not at the lowest input of the plateau; other plateaus give their lowest input.
    bots = [{"dial": d, "measured": m, "interval": [m - 100, m + 100]}
            for d, m in [(700, 1138.0), (900, 1131.0), (1200, 1253.1), (1500, 1241.8), (1800, 1458.0)]]
    c = calibrate(bots, anchor=1500)
    assert c.input_for(1500) == 1500
    assert c.input_for(c.label_for(700)) == 700, "a plateau without the anchor: its lowest input"
    assert 900 < c.input_for(1450) < 1200


def test_the_committed_dial_is_calibrated_to_game_strength() -> None:
    """site/data/dial.json comes from scripts/calibrate_dial.py: labels are measured strength, anchored at 1500, and
    each label plays with the settings of its position on the strength path."""
    import importlib.util

    from chess_engine.eval.dial import calibrate

    dial = json.loads((ROOT / "site" / "data" / "dial.json").read_text(encoding="utf-8"))
    assert dial["kind"] == "guarded" and dial["anchor"] == 1500
    assert 800 <= dial["min"] < 1500 < dial["max"] <= 2400
    points = dial["points"]
    labels, paths = [p["label"] for p in points], [p["path"] for p in points]
    assert labels == sorted(labels) and paths == sorted(paths)
    assert next(p for p in points if p["label"] == 1500)["input"] == 1500
    assert points[0]["keep_blunder"] == 1 and points[-1]["keep_blunder"] == 0

    spec = importlib.util.spec_from_file_location("calibrate_dial", ROOT / "scripts" / "calibrate_dial.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    from chess_engine.config import load_config
    from chess_engine.eval.evaluate import model_name

    model = load_config().bot.model                  # the model the site runs, whose games built its dial
    fitted = json.loads((ROOT / "reports" / "accuracy" / model.parent.name / "fitted_dial.json").read_text(encoding="utf-8"))
    results = json.loads((ROOT / "reports" / "elo" / f"{model_name(model)}_calibration" / "results.json")
                         .read_text(encoding="utf-8"))
    assert script.calibrated_dial(calibrate(results["bots"], anchor=1500), script.build_path(fitted)) == dial,         "rebuilt from the logged measurements, the dial is the same"


def test_a_ladder_sets_carefulness_with_strength_on_the_plain_dials_scale() -> None:
    bots = _bots([300, 500, 700, 900, 1000, 1100])
    ladder = [{"rating": r, "temperature": t, "min_prob": m} for r, t, m in
              [(800, 1.0, 0.02), (1100, 0.85, 0.03), (1400, 0.7, 0.04), (1700, 0.55, 0.05), (2000, 0.4, 0.05),
               (2300, 0.25, 0.05)]]
    c = calibrate(bots, ladder=ladder, anchor_strength=700)
    assert [round(p.label) for p in c.points] == [1100, 1300, 1500, 1700, 1800, 1900], "1500 + measured - 700"
    assert c.points[0].temperature == 1.0 and c.points[-1].min_prob == 0.05
    s = c.settings_for(1600)                     # halfway between the 1400 and 1700 steps
    assert s["input"] == 1550 and abs(s["temperature"] - 0.625) < 1e-9 and abs(s["min_prob"] - 0.045) < 1e-9
    assert c.settings_for(1500) == {"input": 1400, "temperature": 0.7, "min_prob": 0.04}
    assert c.settings_for(500)["input"] == 800 and c.settings_for(5000)["input"] == 2300, "the ends"
    d = c.to_dict()
    assert d["anchor_strength"] == 700 and d["points"][2]["temperature"] == 0.7 and (d["min"], d["max"]) == (1100, 1900)
    with pytest.raises(ValueError, match="anchor_strength"):
        calibrate(bots, ladder=ladder)
    with pytest.raises(ValueError, match="do not match"):
        calibrate(bots, ladder=ladder[:3], anchor_strength=700)

