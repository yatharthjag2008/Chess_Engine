"""Tests for the command-line scripts in scripts/ (run in-process through their main())."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import yaml
import zstandard

from chess_engine.config import PROJECT_ROOT
from chess_engine.data.game_store import read_games
from chess_engine.data.sources import lichess_filename
from range_server import RangeServer, ServedFile

SCRIPTS = PROJECT_ROOT / "scripts"
FIXTURE = Path(__file__).parent / "fixtures" / "lichess_real.pgn"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(tmp_path: Path, **data: object) -> Path:
    """A config override that points every data path into tmp_path."""
    override = {
        "paths": {
            "data_dir": str(tmp_path),
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "checkpoints_dir": str(tmp_path / "ckpt"),
            "reports_dir": str(tmp_path / "reports"),
        },
        "data": data,
    }
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(override), encoding="utf-8")
    return path


def test_prepare_games_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("prepare_games")
    code = script.main(["--config", str(_config(tmp_path)), "--month", "2026-10", "--source", str(FIXTURE),
                        "--no-progress"])
    assert code == 0
    out = tmp_path / "processed" / "games" / "lichess_2026-10_sample.parquet"
    assert len(read_games(out)) == 8
    printed = capsys.readouterr().out
    assert "kept 8 of 16 games" in printed
    assert "speed" in printed


def test_prepare_games_script_uses_downloaded_file(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()

    (raw / lichess_filename("2026-10")).write_bytes(zstandard.ZstdCompressor().compress(FIXTURE.read_bytes()))
    script = _load("prepare_games")
    assert script.main(["--config", str(_config(tmp_path)), "--max-games", "2", "--no-progress"]) == 0
    assert len(read_games(tmp_path / "processed" / "games" / "lichess_2026-10_sample.parquet")) == 2


def test_prepare_games_script_rejects_source_with_many_months(tmp_path: Path) -> None:
    script = _load("prepare_games")
    with pytest.raises(SystemExit):
        script.main(["--month", "2026-09", "--month", "2026-10", "--source", str(FIXTURE)])


def test_download_script(tmp_path: Path, range_server: RangeServer) -> None:
    data = b"pretend this is 30 GB" * 1000
    name = lichess_filename("2026-10")
    range_server.files[name] = ServedFile(data)
    range_server.files["sha256sums.txt"] = ServedFile(f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode())
    config = _config(tmp_path, lichess={"base_url": range_server.url("").rstrip("/"), "months": ["2026-10"]})

    script = _load("download_lichess")
    assert script.main(["--config", str(config), "--no-progress"]) == 0
    assert (tmp_path / "raw" / name).read_bytes() == data


def test_download_script_reports_checksum_failure(tmp_path: Path, range_server: RangeServer,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    name = lichess_filename("2026-10")
    range_server.files[name] = ServedFile(b"data")
    range_server.files["sha256sums.txt"] = ServedFile(f"{'0' * 64}  {name}\n".encode())
    config = _config(tmp_path, lichess={"base_url": range_server.url("").rstrip("/"), "months": ["2026-10"]})

    assert _load("download_lichess").main(["--config", str(config), "--no-progress"]) == 1
    assert "mismatch" in capsys.readouterr().err


def test_benchmark_encoding_script_with_random_games(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("benchmark_encoding")
    assert script.main(["--games-file", str(tmp_path / "missing.parquet"), "--games", "3"]) == 0
    out = capsys.readouterr().out
    assert "random games" in out
    assert "legal_move_mask" in out


def test_benchmark_encoding_script_with_games_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_path = tmp_path / "g.parquet"
    assert _load("prepare_games").main(["--config", str(_config(tmp_path)), "--month", "2026-10", "--source",
                                        str(FIXTURE), "--output", str(out_path), "--no-progress"]) == 0
    capsys.readouterr()
    assert _load("benchmark_encoding").main(["--games-file", str(out_path), "--games", "8"]) == 0
    assert "positions from 8 games" in capsys.readouterr().out


def _games_for_dataset(tmp_path: Path) -> Path:
    from dataset_helpers import random_game_rows, write_game_rows

    return write_game_rows(random_game_rows(25, seed=4), tmp_path / "processed" / "games" / "lichess_2026-10_sample.parquet")


def test_build_dataset_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _games_for_dataset(tmp_path)
    config = _config(tmp_path, dataset={"workers": 1, "shard_size": 500})
    script = _load("build_dataset")
    assert script.main(["--config", str(config), "--no-progress"]) == 0
    out = capsys.readouterr().out
    assert "Used 25 of 25 games" in out and "train" in out and "2200+" in out
    dataset_dir = tmp_path / "processed" / "datasets" / "lichess_2026-10_sample"
    assert (dataset_dir / "manifest.json").is_file()

    # A second build without --overwrite fails cleanly; with it, succeeds.
    assert script.main(["--config", str(config), "--no-progress"]) == 1
    assert "overwrite" in capsys.readouterr().err
    assert script.main(["--config", str(config), "--no-progress", "--overwrite", "--max-games", "5",
                        "--no-compress"]) == 0
    assert "Used 5 of 5 games" in capsys.readouterr().out


def test_build_dataset_script_without_games(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _load("build_dataset").main(["--config", str(_config(tmp_path)), "--no-progress"]) == 1
    assert "prepare_games" in capsys.readouterr().err


def test_inspect_dataset_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _games_for_dataset(tmp_path)
    config = _config(tmp_path, dataset={"workers": 1})
    assert _load("build_dataset").main(["--config", str(config), "--no-progress"]) == 0
    capsys.readouterr()
    assert _load("inspect_dataset").main(["--config", str(config), "--samples", "2", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count("--- train sample") == 2
    assert "to move, rated" in out and "played " in out and "legal moves" in out


def test_inspect_dataset_script_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _load("inspect_dataset").main(["--dataset", str(tmp_path / "none")]) == 1
    assert "build_dataset" in capsys.readouterr().err


def test_model_summary_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    override = tmp_path / "small.yaml"
    override.write_text(yaml.safe_dump({
        "paths": {"processed_dir": str(tmp_path / "processed")},
        "model": {"channels": 8, "residual_blocks": 1},
    }), encoding="utf-8")
    assert _load("model_summary").main(["--config", str(override), "--batch-size", "4", "--steps", "1"]) == 0
    out = capsys.readouterr().out
    assert "8 channels x 1 blocks" in out and "total" in out and "training step" in out
    assert "build the dataset" in out and "Untrained model on the start position" in out


def _train_override(tmp_path: Path) -> Path:
    override = tmp_path / "train.yaml"
    override.write_text(yaml.safe_dump({
        "paths": {"checkpoints_dir": str(tmp_path / "ckpt")},
        "model": {"channels": 8, "residual_blocks": 1, "rating_embedding_dim": 4},
        "training": {"device": "cpu", "batch_size": 32, "log_every_steps": 2, "warmup_steps": 1,
                     "prefetch_batches": 0},
    }), encoding="utf-8")
    return override


def test_train_script_new_run_then_resume(tmp_path: Path, tiny_dataset: Path,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("train")
    config = str(_train_override(tmp_path))
    args = ["--config", config, "--dataset", str(tiny_dataset), "--run-name", "r1", "--max-steps", "4"]
    assert script.main(args) == 0
    out = capsys.readouterr().out
    assert "step       4/4" in out and "validation at step 4" in out
    run = tmp_path / "ckpt" / "r1"
    assert (run / "final_model.pt").is_file() and (run / "best_model.pt").is_file()

    assert script.main(args) == 1  # the run exists already
    assert "--resume r1" in capsys.readouterr().err

    assert script.main(["--resume", str(run), "--max-steps", "6"]) == 0
    out = capsys.readouterr().out
    assert "resumed from step_00000004.pt" in out and "step       6/6" in out


def test_train_script_resume_latest_and_errors(tmp_path: Path, tiny_dataset: Path,
                                               capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    script = _load("train")
    config = str(_train_override(tmp_path))
    with pytest.raises(SystemExit):
        script.main(["--resume", "latest", "--config", config])
    assert script.main(["--config", config, "--dataset", str(tmp_path / "none")]) == 1
    assert "no dataset" in capsys.readouterr().err
    assert script.main(["--config", config, "--dataset", str(tiny_dataset), "--run-name", "a",
                        "--max-steps", "2"]) == 0
    assert script.find_run("latest", tmp_path / "ckpt") == tmp_path / "ckpt" / "a"
    assert script.find_run("a", tmp_path / "ckpt") == tmp_path / "ckpt" / "a"
    with pytest.raises(Exception, match="no run"):
        script.find_run("latest", tmp_path / "empty")


def test_plot_training_script(tmp_path: Path, tiny_dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _train_override(tmp_path)
    plot = _load("plot_training")
    assert plot.main(["--config", str(config)]) == 1
    assert "no training runs" in capsys.readouterr().err
    assert _load("train").main(["--config", str(config), "--dataset", str(tiny_dataset), "--run-name", "p",
                                "--max-steps", "4"]) == 0
    capsys.readouterr()
    out = tmp_path / "curves.png"
    assert plot.main(["--config", str(config), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert out.is_file() and "p: 4 steps" in printed and "best validation" in printed


def test_evaluate_script(tmp_path: Path, tiny_dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _train_override(tmp_path)
    evaluate = _load("evaluate")
    assert evaluate.main(["--config", str(config)]) == 1
    assert "no trained model" in capsys.readouterr().err
    assert _load("train").main(["--config", str(config), "--dataset", str(tiny_dataset), "--run-name", "ev",
                                "--max-steps", "3"]) == 0
    capsys.readouterr()
    out = tmp_path / "eval_out"
    assert evaluate.main(["--config", str(config), "--dataset", str(tiny_dataset), "--out", str(out),
                          "--no-stockfish", "--max-positions", "60"]) == 0
    printed = capsys.readouterr().out
    assert "best_model.pt" in printed and "Report:" in printed
    assert (out / "report.md").is_file() and (out / "results.json").is_file()
    run = tmp_path / "ckpt" / "ev"
    assert evaluate.find_model("ev", tmp_path / "ckpt") == run / "best_model.pt"
    assert evaluate.find_model(str(run / "final_model.pt"), tmp_path / "ckpt") == run / "final_model.pt"
    with pytest.raises(FileNotFoundError):
        evaluate.find_model("nope", tmp_path / "ckpt")


def test_compare_models_script(tmp_path: Path, tiny_dataset: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _train_override(tmp_path)
    assert _load("train").main(["--config", str(config), "--dataset", str(tiny_dataset), "--run-name", "cmp",
                                "--max-steps", "3"]) == 0
    run = tmp_path / "ckpt" / "cmp"
    capsys.readouterr()
    compare = _load("compare_models")
    out = tmp_path / "cmp.json"
    assert compare.main([str(run / "best_model.pt"), str(run / "final_model.pt"), "--config", str(config),
                         "--dataset", str(tiny_dataset), "--json", str(out), "--out", str(tmp_path / "report"),
                         "--rating-sense-positions", "0"]) == 0
    printed = capsys.readouterr().out
    assert "cmp_final_model - cmp_best_model" in printed and out.is_file()
    with pytest.raises(SystemExit):
        compare.main(["only_one"])


def _small_model_file(tmp_path: Path) -> Path:
    from bot_helpers import small_predictor
    from chess_engine.model.inference import save_model

    predictor = small_predictor()
    return save_model(predictor.model, tmp_path / "bot.pt", predictor.ratings)


def test_play_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("play")
    model = _small_model_file(tmp_path)
    lines = iter(["e4", "d4", "resign"])
    out: list[str] = []
    pgn = tmp_path / "games" / "g.pgn"
    code = script.main(["--model", str(model), "--rating", "1300", "--seed", "1", "--temperature", "0.5",
                        "--time", "3+2", "--ascii", "--show-thinking", "--save-pgn", str(pgn)],
                       read=lambda prompt: next(lines), write=out.append)
    assert code == 0
    text = "\n".join(out)
    assert "Time control 3+2" in text and "bot rated 1300" in text and "temperature 0.5" in text
    assert "Black wins by resignation" in text and f"Game saved to {pgn}" in text
    saved = pgn.read_text(encoding="utf-8")
    assert '[White "You"]' in saved and '[BlackElo "1300"]' in saved and "1. e4" in saved


def test_play_script_as_black_prints_pgn_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("play")
    model = _small_model_file(tmp_path)
    out: list[str] = []
    assert script.main(["--model", str(model), "--color", "black", "--ascii"],
                       read=lambda prompt: "quit", write=out.append) == 0
    assert '[Black "You"]' in "\n".join(out)  # quit after the bot's first move: the PGN is printed
    assert script.main(["--model", str(tmp_path / "missing.pt")]) == 1
    assert "not found" in capsys.readouterr().err
    assert script.main(["--model", str(model), "--rating", "9999"]) == 1
    assert script.main(["--model", str(model), "--time", "soon"]) == 1


def test_play_script_hints_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_engine.stockfish import StockfishError

    script = _load("play")
    model = _small_model_file(tmp_path)
    looked: list[object] = []

    def missing(path):
        looked.append(path)
        raise StockfishError("Stockfish was not found")

    monkeypatch.setattr(script, "find_stockfish", missing)
    out: list[str] = []
    assert script.main(["--model", str(model), "--ascii", "--hints", "0"], read=lambda p: "hint" if not out[-1:] or
                       "Hints are off" not in out[-1] else "quit", write=out.append) == 0
    assert looked == [] and "Hints are off (start with --hints N" in "\n".join(out)
    out.clear()
    lines = iter(["hint", "quit"])
    assert script.main(["--model", str(model), "--ascii", "--hints", "2"], read=lambda p: next(lines),
                       write=out.append) == 0
    text = "\n".join(out)
    assert len(looked) == 1 and "Hints are off: Stockfish was not found" in text


def test_play_script_adaptive(tmp_path: Path) -> None:
    import yaml

    script = _load("play")
    model = _small_model_file(tmp_path)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"paths": {"data_dir": str(tmp_path / "data")}}), encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "adaptive.json").write_text('{"rating": 1730, "games": 3, "history": []}', encoding="utf-8")
    out: list[str] = []
    lines = iter(["resign"])
    assert script.main(["--config", str(config), "--model", str(model), "--ascii", "--hints", "0",
                        "--adaptive", "between", "--rating", "900"], read=lambda p: next(lines), write=out.append) == 0
    text = "\n".join(out)
    assert "the bot plays at your rating, 1750 (3 rated games)" in text and "bot rated 1750" in text
    assert "Your adaptive rating: 1730 -> " in text


def test_adaptive_simulation(tmp_path: Path) -> None:
    import chess

    from bot_helpers import small_predictor
    from chess_engine.bot.adaptive import AdaptiveGame
    from chess_engine.bot.player import BotPlayer
    from chess_engine.config import AdaptiveConfig
    from chess_engine.eval.players import BotAgent

    script = _load("adaptive_sim")
    predictor = small_predictor()
    player = BotAgent(BotPlayer(predictor, 1100, seed=1))
    out: list[str] = []
    ratings = script.simulate(predictor, player, AdaptiveConfig(), "between", 3, 1500, tmp_path / "p.json",
                              max_plies=6, write=out.append)
    assert len(out) == 3 and all("player scores 0.5 (move limit (6 plies))" in line for line in out)
    assert ratings == [1500, 1500, 1500], "draws against an equal rating change nothing"
    with pytest.raises(ValueError, match="--player"):
        script.make_player("human:1200", predictor, None)

    # live: the bot that thinks it is losing moves up inside the game
    from test_api_service import LosingBotPredictor

    losing = LosingBotPredictor()
    cfg = AdaptiveConfig(live_after=0, live_every=1)
    bot = BotPlayer(losing, 1500, seed=0)
    adaptive = AdaptiveGame("live", 1500, cfg)
    outcome = script.play_adaptive_game(bot, adaptive, player, chess.WHITE, max_plies=8)
    assert outcome.termination == "move limit (8 plies)" and bot.rating == 1700 and len(adaptive.live.changes) == 4


def test_train_style_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import yaml

    from test_style import style_pgn

    script = _load("train_style")
    model = _small_model_file(tmp_path)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"paths": {"data_dir": str(tmp_path / "data")}, "style": {"epochs": 2}}),
                      encoding="utf-8")
    pgn = tmp_path / "ann.pgn"
    pgn.write_text(style_pgn(12), encoding="utf-8")
    common = ["--config", str(config), "--model", str(model)]
    out: list[str] = []
    assert script.main(common + ["--list"], write=out.append) == 0 and out == [
        "No styles yet (train one with --pgn or --lichess)."]
    out.clear()
    assert script.main(common + ["--pgn", str(pgn), "--player", "Ann", "--name", "ann"], write=out.append) == 0
    assert out[0].startswith("12 games of Ann") and any(line.startswith("Saved style 'ann': 12 games") for line in out)
    assert any("predicts Ann's move" in line for line in out)
    out.clear()
    assert script.main(common + ["--pgn", str(pgn), "--player", "Ann", "--name", "ann-early", "--until",
                                 "2024-03-08"], write=out.append) == 0
    out.clear()
    assert script.main(common + ["--list"], write=out.append) == 0
    assert out[0].startswith("ann ") and "style" in out[0] and "weight 0.29" in out[0]
    assert "ghost" in out[1] and "games up to 2024-03-08" in out[1]
    out.clear()
    assert script.main(common + ["--delete", "ann-early"], write=out.append) == 0 and out == ["Deleted ann-early."]
    assert script.main(common + ["--delete", "ann-early"]) == 1 and "no style" in capsys.readouterr().err
    assert script.main(common + ["--pgn", str(pgn), "--player", "Ann", "--name", "x", "--until", "2024-03-02"]) == 1
    assert "a style needs at least" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main(common + ["--pgn", str(pgn), "--name", "x"])            # --player missing


def test_play_script_with_a_style(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import yaml

    from test_style import _biased_adapter, _info

    from chess_engine.model.inference import load_model
    from chess_engine.style.store import StyleLibrary

    script = _load("play")
    model = _small_model_file(tmp_path)
    base = load_model(model).model
    StyleLibrary(tmp_path / "data" / "styles").save(_biased_adapter(base, "a2a3"), _info("ann", games=200), base)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"paths": {"data_dir": str(tmp_path / "data")}}), encoding="utf-8")
    out: list[str] = []
    assert script.main(["--config", str(config), "--model", str(model), "--ascii", "--hints", "0", "--color", "black",
                        "--temperature", "0", "--style", "ann"], read=lambda p: "quit", write=out.append) == 0
    text = "\n".join(out)
    assert "The bot plays in the style of Ann (200 games; weight 1.00" in text
    assert "Bot plays 1. a3" in text and '[White "Bot 1500 (Ann style)"]' in text
    assert script.main(["--config", str(config), "--model", str(model), "--style", "nobody"]) == 1
    assert "no style called 'nobody'" in capsys.readouterr().err


def test_evaluate_styles_script(tmp_path: Path) -> None:
    import yaml

    from test_style import style_pgn

    script = _load("evaluate_styles")
    model = _small_model_file(tmp_path)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"paths": {"data_dir": str(tmp_path / "data")}, "style": {"epochs": 2}}),
                      encoding="utf-8")
    pgn = tmp_path / "g.pgn"
    pgn.write_text(style_pgn(12), encoding="utf-8")
    assert script.busiest_players(style_pgn(12), 1) == ["Ann"]
    out: list[str] = []
    assert script.main(["--config", str(config), "--model", str(model), "--pgn", str(pgn), "--players", "Ann", "opp1"],
                       write=out.append) == 0
    assert out[0].startswith("Ann ") and "12 games" in out[0] and "top-1" in out[0]
    assert out[1].startswith("opp1: skipped (1 games of 'opp1' found")
    assert out[-1].startswith("\n1 players: held-out loss ") and "better for 1 of 1" in out[-1]
    assert not (tmp_path / "data" / "styles").exists(), "evaluation styles are thrown away"


def test_lichess_bot_script(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from lichess_fake import FakeLichess, FakeResponse
    from test_lichess_bot import _game

    script = _load("lichess_bot")
    model = _small_model_file(tmp_path)
    monkeypatch.delenv("LICHESS_BOT_TOKEN", raising=False)
    assert script.main(["--model", str(model)]) == 1
    assert "set LICHESS_BOT_TOKEN" in capsys.readouterr().err
    monkeypatch.setenv("LICHESS_BOT_TOKEN", "lip_test_token")
    human = FakeLichess({"/api/account": FakeResponse(body={"id": "me", "username": "Me"})})
    assert script.main(["--model", str(model)], session=human) == 1
    assert "Me is not a BOT account" in capsys.readouterr().err
    fake = FakeLichess({
        "/api/account": FakeResponse(body={"id": "humanbot", "username": "HumanBot", "title": "BOT"}),
        "/api/stream/event": FakeResponse(lines=[{"type": "gameStart", "game": {"id": "g1"}}]),
        "/api/bot/game/stream/g1": FakeResponse(lines=_game(True, ["e2e4 e7e5"], "draw")),
    })
    out: list[str] = []
    assert script.main(["--model", str(model), "--rating", "1300", "--max-games", "1"], write=out.append,
                       session=fake) == 0
    assert out[0] == "Playing as HumanBot: rated 1300; accepting blitz, rapid, classical. Ctrl+C to stop."
    assert out[-1] == "Done: 1 game played." and len([p for p, _ in fake.posts if "/move/" in p]) == 2
    assert "lip_test_token" not in "\n".join(out)
    assert script.main(["--model", str(model), "--rating", "9999"], session=fake) == 1


def test_check_setup_lists_what_you_can_use(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import yaml

    script = _load("check_setup")
    model = _small_model_file(tmp_path)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"paths": {"data_dir": str(tmp_path / "data")},
                                      "bot": {"model": str(model)}}), encoding="utf-8")
    script.main(["--config", str(config)])
    out = capsys.readouterr().out
    assert "What you can use:" in out and f"OK  trained model     {model}" in out
    assert "OK  play the bot (browser, terminal)" in out
    assert "styles and ghosts: 0" in out and "adaptive rating:   1200 after 0 rated games" in out
    config.write_text(yaml.safe_dump({"paths": {"data_dir": str(tmp_path / "data")},
                                      "bot": {"model": str(tmp_path / "none.pt")}}), encoding="utf-8")
    script.main(["--config", str(config)])
    out = capsys.readouterr().out
    assert "--  trained model" in out and "train one:" in out and "--  play the bot" in out
    assert not (tmp_path / "data" / "adaptive.json").exists(), "checking never writes your profile"


def test_hint_script(tmp_path: Path) -> None:
    from review_helpers import ScriptedAnalyzer

    script = _load("hint")
    model = _small_model_file(tmp_path)
    out: list[str] = []
    assert script.main(["--model", str(model), "--fen", "4k3/8/8/3r4/8/4N3/8/4K3 w - - 0 1", "--rating", "1200"],
                       write=out.append, analyzer=ScriptedAnalyzer()) == 0
    assert out[0].startswith("Players rated ~1200 find ") and [line.split()[0] for line in out[1:]] == [
        "nudge", "point", "show"]
    pgn = tmp_path / "g.pgn"
    pgn.write_text("1. e4 e5 2. Nf3 Nc6 *\n", encoding="utf-8")
    out.clear()
    assert script.main(["--model", str(model), "--pgn", str(pgn), "--color", "black"], write=out.append,
                       analyzer=ScriptedAnalyzer()) == 0
    assert out[0].startswith("1...  e5") and "2 positions; found Stockfish's move in 0" in "\n".join(out)
    assert script.main(["--model", str(tmp_path / "missing.pt"), "--fen", "8/8/8/8/8/8/8/K6k w - - 0 1"],
                       analyzer=ScriptedAnalyzer()) == 1


def test_bot_match_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("bot_match")
    model = _small_model_file(tmp_path)
    assert script.main(["--model", str(model), "--ratings", "900", "1500", "2100", "--games", "2",
                        "--max-plies", "20"]) == 0
    out = capsys.readouterr().out
    assert out.count(" vs ") == 3 and "endings:" in out and "2 games per pairing" in out
    with pytest.raises(SystemExit):
        script.main(["--ratings", "1500"])


def test_serve_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("serve")
    model = _small_model_file(tmp_path)
    calls = []
    assert script.main(["--model", str(model), "--port", "9123"],
                       run=lambda app, host, port: calls.append((app, host, port))) == 0
    app, host, port = calls[0]
    assert host == "127.0.0.1" and port == 9123 and "bot.pt" in capsys.readouterr().out
    assert any(route.path == "/api/games" for route in app.routes)
    assert script.main(["--model", str(tmp_path / "missing.pt")], run=lambda *a, **k: None) == 1
    assert "not found" in capsys.readouterr().err


def test_elo_validation_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import sys as _sys

    script = _load("elo_validation")
    model = _small_model_file(tmp_path)
    fake = [_sys.executable, str(Path(__file__).parent / "fixtures" / "fake_uci_engine.py"), "--first-legal",
            "--score-cp=0"]
    out = tmp_path / "elo"
    args = ["--model", str(model), "--ratings", "900", "1700", "--stockfish-elos", "1320", "--games", "2",
            "--out", str(out), "--bootstrap", "10"]
    override = tmp_path / "short.yaml"
    override.write_text(yaml.safe_dump({"elo_validation": {"max_plies": 16}}), encoding="utf-8")
    assert script.main(args + ["--config", str(override)], stockfish_command=fake) == 0
    printed = capsys.readouterr().out
    assert "6 games planned, 0 already played" in printed and "dial   900" in printed and "report:" in printed
    for name in ("games.jsonl", "report.md", "results.json", "dial_vs_measured.png", "score_matrix.png"):
        assert (out / name).is_file(), name
    assert script.main(args + ["--config", str(override)], stockfish_command=fake) == 0
    assert "6 already played" in capsys.readouterr().out            # resumed: nothing replayed
    assert script.main(["--analyze-only", "--out", str(out), "--bootstrap", "5"]) == 0
    assert script.main(["--analyze-only", "--out", str(tmp_path / "empty")]) == 1
    assert "no games" in capsys.readouterr().err


def test_evaluate_rating_estimation_script(tmp_path: Path, tiny_dataset: Path,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    script = _load("evaluate_rating_estimation")
    model = _small_model_file(tmp_path)
    out = tmp_path / "rating"
    args = ["--model", str(model), "--dataset", str(tiny_dataset), "--out", str(out)]
    assert script.main(args) == 0
    printed = capsys.readouterr().out
    assert "val: bucket 8/8" in printed and "one game: error" in printed and "temper" in printed
    for name in ("val_ll.npz", "test_ll.npz", "report.md", "results.json", "estimated_vs_true.png",
                 "error_by_rating.png", "convergence.png"):
        assert (out / name).is_file(), name
    assert script.main(args) == 0
    assert "using cached" in capsys.readouterr().out          # the second run reuses the scored games
    assert script.main(["--model", str(tmp_path / "none.pt"), "--out", str(out)]) == 1


def test_estimate_rating_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import io

    script = _load("estimate_rating")
    model = _small_model_file(tmp_path)
    override = tmp_path / "paths.yaml"
    override.write_text(yaml.safe_dump({"paths": {"processed_dir": str(tmp_path / "none"),
                                                  "reports_dir": str(tmp_path / "reports")}}), encoding="utf-8")
    base = ["--model", str(model), "--config", str(override)]
    assert script.main([str(FIXTURE), "--color", "white", "--temper", "3"] + base) == 0
    out = capsys.readouterr()
    assert "white in every game: about" in out.out and "per game:" in out.out and "rated" in out.out
    assert "flat prior" in out.err                          # no dataset here
    one_game = '[White "Ann"]\n[Black "Ben"]\n[Result "*"]\n\n1. e4 e5 2. Nf3 Nc6 *\n'
    assert script.main(["-", "--player", "ben"] + base, stdin=io.StringIO(one_game)) == 0
    out = capsys.readouterr()
    assert out.out.startswith("ben: about") and "no fitted tempering" in out.err
    assert script.main([str(FIXTURE), "--player", "nobody"] + base) == 1
    assert "no games" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main([str(FIXTURE)])                         # --player or --color is required


def test_import_games_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from fake_api import FakeApi, Reply

    script = _load("import_games")
    model = _small_model_file(tmp_path)
    pgn = FIXTURE.read_text(encoding="utf-8")
    with FakeApi() as api:
        api.routes["/api/games/user/someone"] = Reply(200, pgn)
        override = tmp_path / "import.yaml"
        override.write_text(yaml.safe_dump({
            "paths": {"data_dir": str(tmp_path / "data"), "processed_dir": str(tmp_path / "none")},
            "game_import": {"lichess_url": api.url, "retries": 0},
            "bot": {"model": str(model)},
        }), encoding="utf-8")
        assert script.main(["--lichess", "someone", "--max", "3", "--config", str(override)]) == 0
        out = capsys.readouterr().out
        assert "3 games from someone on lichess" in out and "saved" in out
        assert (tmp_path / "data" / "imports" / "lichess_someone.pgn").is_file()
        assert script.main(["--lichess", "someone", "--max", "3", "--config", str(override)]) == 0
        assert len(api.requests) == 1                               # the second import came from the cache
        capsys.readouterr()
        name = __import__("chess_engine.data.game_import", fromlist=["x"]).parse_pgn_text(pgn)[0].white
        api.routes[f"/api/games/user/{name}"] = Reply(200, pgn)
        assert script.main(["--lichess", name, "--estimate", "--no-cache", "--config", str(override)]) == 0
        assert "rating estimate from" in capsys.readouterr().out
        assert script.main(["--lichess", "nobody", "--config", str(override), "--no-cache"]) == 1
        assert "no such player" in capsys.readouterr().err
    out_file = tmp_path / "clean.pgn"
    assert script.main(["--pgn", str(FIXTURE), "--speed", "blitz", "--out", str(out_file)]) == 0
    assert "games from" in capsys.readouterr().out and out_file.is_file()
    assert script.main(["--pgn", str(FIXTURE), "--estimate", "--out", str(tmp_path / "x.pgn")]) == 1
    assert script.main(["--lichess", "bad/name"]) == 1


def test_review_game_script(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    import chess_engine.review.run as run_module
    from test_review_analyzer import PGN, _scripted

    script = _load("review_game")
    real_run = run_module.run_review
    monkeypatch.setattr(script, "run_review", lambda cfg, text, game_index=0: real_run(
        cfg, text, game_index, analyzer=_scripted(), cache=None))
    game = tmp_path / "game.pgn"
    game.write_text(PGN, encoding="utf-8")
    annotated, review_json = tmp_path / "a.pgn", tmp_path / "r.json"
    assert script.main([str(game), "--annotated", str(annotated), "--json", str(review_json), "--depth", "9"]) == 0
    out = capsys.readouterr().out
    assert "depth 9" in out and "W - B" in out and "Black: accuracy" in out and "1 blunder" in out
    assert "Key moments:" in out and "3... Nf6?? dropped Black's chances" in out
    assert "Nf6?? (+100.0)" in out or "Nf6??" in out
    assert annotated.read_text(encoding="utf-8").count("[%eval") == 7 and review_json.is_file()
    assert script.main([str(game), "--index", "2"]) == 1
    assert "no reviewable game number 2" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main([])
    with pytest.raises(SystemExit):
        script.main([str(game), "--lichess", "someone"])



def test_coach_game_script(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    import chess_engine.review.run as run_module
    from bot_helpers import small_predictor
    from test_review_analyzer import PGN, _scripted

    script = _load("coach_game")
    real = run_module.run_coach
    analyzer = _scripted()
    monkeypatch.setattr(script, "run_coach", lambda cfg, text, **kw: real(
        cfg, text, predictor=small_predictor(), analyzer=analyzer, cache=None, **kw))
    game = tmp_path / "g.pgn"
    game.write_text(PGN.replace('[Black "B"]', '[Black "B"]\n[BlackElo "1300"]'), encoding="utf-8")
    out_json = tmp_path / "coach.json"
    assert script.main([str(game), "--player", "b", "--json", str(out_json)]) == 0
    out = capsys.readouterr().out
    assert "Coach report for Black (rated about 1300)" in out and "3... Nf6??" in out and out_json.is_file()
    assert script.main([str(game), "--color", "white", "--rating", "1500"]) == 0
    assert "Coach report for White (rated about 1500)" in capsys.readouterr().out
    assert script.main([str(game), "--color", "white"]) == 0             # no rating anywhere: estimated
    assert "rating estimated from this game" in capsys.readouterr().out
    assert script.main([str(game), "--player", "nobody"]) == 1
    assert "did not play" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        script.main([str(game)])
