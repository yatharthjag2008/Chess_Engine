"""scripts/switch_model.py: putting a new model on the website, step by step, resumable."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch
import yaml

from chess_engine.config import ModelConfig
from chess_engine.model.inference import save_model
from chess_engine.model.network import RatingConditionedNet
from training_helpers import train_config

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("switch_model", ROOT / "scripts" / "switch_model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["switch_model"] = module             # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def _model(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    cfg = train_config(tmp_path)
    net = RatingConditionedNet(ModelConfig(architecture="resnet", channels=8, residual_blocks=1,
                                           rating_embedding_dim=4), cfg.ratings.num_buckets)
    return save_model(net, tmp_path / "ckpt" / "new_run" / "best_model.pt", cfg.ratings)


def test_only_the_bot_model_line_changes() -> None:
    script = _script()
    text = (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    updated = script.set_bot_model(text, "checkpoints/colab_128x10/best_model.pt")
    assert yaml.safe_load(updated)["bot"]["model"] == "checkpoints/colab_128x10/best_model.pt"
    changed = [(a, b) for a, b in zip(text.splitlines(), updated.splitlines()) if a != b]
    assert len(changed) == 1 and changed[0][1].endswith("# trained model file (relative to the project root)")
    original = yaml.safe_load(text)["bot"]["model"]                 # whichever model the site runs now
    assert script.set_bot_model(updated, original) == text
    with pytest.raises(ValueError, match="bot.model"):
        script.set_bot_model("data:\n  x: 1\n", "m.pt")


def test_each_step_is_done_once_its_result_is_newer_than_what_it_used(tmp_path: Path) -> None:
    script = _script()
    model = _model(tmp_path)
    p = script.paths_for(model, root=tmp_path)
    assert p.name == "new_run_best_model" and p.accuracy == tmp_path / "reports" / "accuracy" / "new_run"
    assert [s.done(p) for s in script.STEPS] == [False] * 4

    p.accuracy.mkdir(parents=True)
    p.positions.write_text("", encoding="utf-8")
    (p.accuracy / "results.json").write_text(f'{{"model": {str(model)!r}}}'.replace("'", '"'), encoding="utf-8")
    p.fitted.write_text("{}", encoding="utf-8")
    p.calibration.mkdir(parents=True)
    p.dial.write_text("{}", encoding="utf-8")
    assert [s.done(p) for s in script.STEPS] == [True, True, False, True]

    later = p.positions.stat().st_mtime + 10                   # the moves judged again: the fit and the dial are stale
    os.utime(p.positions, (later, later))
    assert [s.done(p) for s in script.STEPS] == [True, False, False, False]

    (p.accuracy / "results.json").write_text('{"model": "checkpoints/other/best_model.pt"}', encoding="utf-8")
    assert not script.STEPS[0].done(p), "judged with another model"


def test_the_steps_run_in_order_and_a_stopped_run_carries_on(tmp_path: Path, monkeypatch, capsys) -> None:
    script = _script()
    model = _model(tmp_path)
    original = script.paths_for
    monkeypatch.setattr(script, "paths_for", lambda m: original(m, root=tmp_path))
    p = script.paths_for(model)
    ran, published = [], []
    stop_at = {"evaluate_rating_estimation.py"}

    def fake_run(name, args, write):
        ran.append(name)
        assert args[:2] == ["--config", str(p.config)]
        if name in stop_at:
            stop_at.clear()
            return 130                                      # Ctrl+C
        if name == "accuracy_match.py":
            p.accuracy.mkdir(parents=True, exist_ok=True)
            p.positions.write_text("", encoding="utf-8")
            (p.accuracy / "results.json").write_text(f'{{"model": "{model.as_posix()}"}}', encoding="utf-8")
        elif name == "fit_guard.py":
            p.fitted.write_text("{}", encoding="utf-8")
        elif name == "evaluate_rating_estimation.py":
            p.rating.mkdir(parents=True, exist_ok=True)
            (p.rating / "results.json").write_text("{}", encoding="utf-8")
        elif name == "calibrate_dial.py":
            assert args[-2:] == ["--dial", str(p.dial)]
            p.calibration.mkdir(parents=True, exist_ok=True)
            p.dial.write_text("{}", encoding="utf-8")
        return 0

    monkeypatch.setattr(script, "run", fake_run)
    monkeypatch.setattr(script, "publish", lambda paths, write, run_tests=True: published.append(paths) or 0)

    assert script.main([str(model)]) == 130
    assert ran == ["accuracy_match.py", "fit_guard.py", "evaluate_rating_estimation.py"] and not published
    assert "was stopped" in capsys.readouterr().out
    assert yaml.safe_load(p.config.read_text(encoding="utf-8"))["bot"]["model"] == p.shown == "ckpt/new_run/best_model.pt"

    ran.clear()
    assert script.main([str(model)]) == 0
    assert ran == ["evaluate_rating_estimation.py", "calibrate_dial.py"] and published == [p]

    ran.clear()
    capsys.readouterr()
    assert script.main([str(model), "--plan"]) == 0 and ran == []
    assert capsys.readouterr().out.count(" done ") == 4


def test_a_missing_model_is_an_error(tmp_path: Path) -> None:
    assert _script().main([str(tmp_path / "nothing.pt"), "--plan"]) == 1
