"""Comparing trained models on the same held-out positions (scripts/compare_models.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml

from chess_engine.config import ModelConfig
from chess_engine.eval.evaluate import EvaluationError
from chess_engine.eval.model_comparison import compare_models, verdict
from chess_engine.eval.predictions import PredictionTable
from chess_engine.model.inference import save_model
from chess_engine.model.network import RatingConditionedNet
from training_helpers import train_config

ROOT = Path(__file__).resolve().parents[1]


def _model(tmp_path: Path, run: str, seed: int, split: dict | None, channels: int = 8) -> Path:
    """A small random model saved as checkpoints/<run>/best_model.pt, with the run's config.yaml if `split`."""
    torch.manual_seed(seed)
    cfg = train_config(tmp_path)
    net = RatingConditionedNet(ModelConfig(architecture="resnet", channels=channels, residual_blocks=1,
                                           rating_embedding_dim=4), cfg.ratings.num_buckets)
    path = save_model(net, tmp_path / "ckpt" / run / "best_model.pt", cfg.ratings, extra={"step": seed * 100})
    if split is not None:
        (path.parent / "config.yaml").write_text(yaml.safe_dump({"data": {"split": split}}), encoding="utf-8")
    return path


def _split(dataset: Path) -> dict:
    return json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))["split_config"]


def _cfg(tmp_path: Path):
    cfg = train_config(tmp_path)
    return cfg.model_copy(update={"evaluation": cfg.evaluation.model_copy(update={"bootstrap_samples": 50})})


def test_two_models_on_the_same_positions(tmp_path: Path, tiny_dataset: Path) -> None:
    a = _model(tmp_path, "old", 1, _split(tiny_dataset))
    b = _model(tmp_path, "new", 2, _split(tiny_dataset), channels=16)
    lines: list[str] = []
    out = compare_models(_cfg(tmp_path), [a, b], tiny_dataset, tmp_path / "cmp", rating_sense_positions=40,
                         log=lines.append)
    r = out.results
    assert r["reference"] == "old_best_model" and list(r["models"]) == ["old_best_model", "new_best_model"]
    positions = r["setup"]["positions"]
    assert positions > 0 and r["setup"]["left_out_positions"] == 0
    for name in r["models"]:
        assert r["move_matching"][name]["overall"]["positions"] == positions
        assert r["models"][name]["leak_check"] == {"checked": True, "source": str(a.parent / "config.yaml")
                                                   if name.startswith("old") else str(b.parent / "config.yaml"),
                                                   "seen_games": 0}
        sense = r["rating_sense"][name]
        assert sense["positions"] == 40 and sense["fixed_bucket"] in r["labels"]
        low, high = sense["log_likelihood_gain"]["ci"]
        assert low <= sense["log_likelihood_gain"]["difference"] <= high
    diff = r["top1_difference"]["new_best_model"]["overall"]
    top1 = {n: r["move_matching"][n]["overall"]["top1"] for n in r["models"]}
    assert diff["difference"] == pytest.approx(top1["new_best_model"] - top1["old_best_model"])
    assert r["verdicts"]["new_best_model"] == verdict(diff["difference"], diff["ci"])
    assert r["models"]["new_best_model"]["parameters"] > r["models"]["old_best_model"]["parameters"]
    report = out.report_path.read_text(encoding="utf-8")
    for section in ("# Model comparison: old_best_model vs new_best_model", "## Setup", "## Top-1 accuracy",
                    "## Other measures", "## Rating sense", "## Next steps", "0 of these games"):
        assert section in report
    assert json.loads((out.output_dir / "results.json").read_text(encoding="utf-8")) == r
    assert len(PredictionTable.load(out.output_dir / "predictions_new_best_model.npz")) == positions
    assert any(line.startswith("Report:") for line in lines)

    # A second run reuses the saved predictions and gives the same numbers.
    again: list[str] = []
    second = compare_models(_cfg(tmp_path), [a, b], tiny_dataset, tmp_path / "cmp", rating_sense_positions=0,
                            log=again.append)
    assert sum("reusing saved predictions" in line for line in again) == 2
    assert second.results["move_matching"] == r["move_matching"] and second.results["rating_sense"] == {}


def test_games_a_model_trained_on_are_left_out(tmp_path: Path, tiny_dataset: Path) -> None:
    import pyarrow.parquet as pq

    from chess_engine.data.splits import split_value

    split = _split(tiny_dataset)
    a = _model(tmp_path, "old", 1, split)
    # Model b trained with a bigger train fraction: the test games below the cut were training games for it.
    games = pq.read_table(tiny_dataset / "games.parquet", columns=["game_id", "split"]).to_pylist()
    values = sorted(split_value(g["game_id"], split["seed"]) for g in games if g["split"] == "test")
    assert len(values) >= 2
    cut = (values[0] + values[1]) / 2                            # exactly one test game falls below it
    b = _model(tmp_path, "new", 2, {**split, "train": cut - split["val"], "test": 1 - cut})
    full = compare_models(_cfg(tmp_path), [a, b], tiny_dataset, tmp_path / "leak", rating_sense_positions=0,
                          log=lambda _: None)
    r = full.results
    seen = r["models"]["new_best_model"]["leak_check"]["seen_games"]
    assert seen == 1 and r["models"]["old_best_model"]["leak_check"]["seen_games"] == 0
    assert r["setup"]["left_out_positions"] > 0
    total = len(PredictionTable.load(full.output_dir / "predictions_old_best_model.npz"))
    assert r["setup"]["positions"] == total - r["setup"]["left_out_positions"]
    assert f"{seen} of these games" in full.report_path.read_text(encoding="utf-8")


def test_a_model_without_its_run_config_is_flagged(tmp_path: Path, tiny_dataset: Path) -> None:
    a = _model(tmp_path, "old", 1, _split(tiny_dataset))
    b = _model(tmp_path, "new", 2, None)
    out = compare_models(_cfg(tmp_path), [a, b], tiny_dataset, tmp_path / "cmp", max_positions=60,
                         rating_sense_positions=0, log=lambda _: None)
    assert out.results["setup"]["positions"] == 60
    assert out.results["models"]["new_best_model"]["leak_check"]["checked"] is False
    assert "**not checked**" in out.report_path.read_text(encoding="utf-8")


def test_bad_requests(tmp_path: Path, tiny_dataset: Path) -> None:
    a = _model(tmp_path, "old", 1, _split(tiny_dataset))
    with pytest.raises(EvaluationError, match="at least two"):
        compare_models(_cfg(tmp_path), [a], tiny_dataset, log=lambda _: None)
    with pytest.raises(EvaluationError, match="same name"):
        compare_models(_cfg(tmp_path), [a, a], tiny_dataset, log=lambda _: None)
    b = _model(tmp_path, "new", 2, _split(tiny_dataset))
    with pytest.raises(EvaluationError, match="no dataset"):
        compare_models(_cfg(tmp_path), [a, b], tmp_path / "missing", log=lambda _: None)


def test_verdict() -> None:
    assert verdict(0.02, [0.01, 0.03]) == "better"
    assert verdict(-0.02, [-0.03, -0.01]) == "worse"
    assert verdict(0.001, [-0.002, 0.004]) == "no clear difference"


def test_the_script(tmp_path: Path, tiny_dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("compare_models_script", ROOT / "scripts" / "compare_models.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    a = _model(tmp_path, "old", 1, _split(tiny_dataset))
    b = _model(tmp_path, "new", 2, _split(tiny_dataset))
    code = script.main([str(a), str(b), "--dataset", str(tiny_dataset), "--out", str(tmp_path / "s"),
                        "--rating-sense-positions", "0", "--json", str(tmp_path / "r.json")])
    assert code == 0
    printed = capsys.readouterr().out
    assert "new_best_model vs old_best_model:" in printed and "new_best_model - old_best_model" in printed
    assert (tmp_path / "s" / "report.md").is_file()
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["reference"] == "old_best_model"
    with pytest.raises(SystemExit):
        script.main(["only_one"])
