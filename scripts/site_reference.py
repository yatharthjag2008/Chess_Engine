"""Write the website tests' model-specific numbers: Python's rating estimates for the real game the Analyse page's
test pastes (site/tests/analyse_tests.js), with the site's model, prior and tempers.

The browser must match them within 2 Elo, so they change with every model. scripts/switch_model.py runs this after
it exports the model and site/data/rating.json; a test fails while the file is stale.

Usage:
    python scripts/site_reference.py           # -> site/tests/reference.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TARGET = ROOT / "site" / "tests" / "reference.json"
RATING = ROOT / "site" / "data" / "rating.json"
REAL_GAMES = ROOT / "tests" / "fixtures" / "lichess_real.pgn"


def fingerprint(path: Path) -> str:
    """A short hash of a file's bytes (line endings ignored), to tell when the reference is stale."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def first_game() -> str:
    """The first game of tests/fixtures/lichess_real.pgn, the one analyse_tests.js pastes."""
    return REAL_GAMES.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n\n\n")[0]


def reference(model_path: Path) -> dict:
    import chess
    import numpy as np

    from chess_engine.config import load_config
    from chess_engine.eval.evaluate import shown_path
    from chess_engine.eval.player_games import player_games_from_pgn
    from chess_engine.eval.rating_estimation import estimate_rating, opponent_log_prior, rating_grid
    from chess_engine.model.inference import load_model

    cfg = load_config().rating_estimation
    data = json.loads(RATING.read_text(encoding="utf-8"))
    predictor = load_model(model_path).predictor()
    grid = rating_grid(cfg)
    pgn = first_game()
    alone, paired, moves = [], [], []
    for color in (chess.WHITE, chess.BLACK):
        games = player_games_from_pgn(pgn, color=color)[:1]
        a = estimate_rating(predictor, games, cfg, np.array(data["log_prior"]), data["temper"]).overall
        prior = opponent_log_prior(grid, [games[0].opp_rating], data["opponent"]["sigma"])
        b = estimate_rating(predictor, games, cfg, prior, data["opponent"]["temper"]).overall
        alone.append([round(a.estimate, 2), round(a.low, 2), round(a.high, 2)])
        paired.append([round(b.estimate, 2), round(b.low, 2), round(b.high, 2)])
        moves.append(len(games[0]))
    return {"model": shown_path(model_path), "model_file": fingerprint(ROOT / "site" / "model" / "model.bin"),
            "rating_json": fingerprint(RATING),
            "real_game": {"moves": moves, "alone": alone, "paired": paired}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=None, help="the model file (default: bot.model in the config)")
    parser.add_argument("--out", default=str(TARGET))
    args = parser.parse_args(argv)
    from chess_engine.config import load_config

    model = Path(args.model) if args.model else load_config().bot.model
    ref = reference(model)
    Path(args.out).write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8")
    g = ref["real_game"]
    for name, a, b in zip(("White", "Black"), g["alone"], g["paired"]):
        print(f"{name}: moves alone {a[0]:.0f} ({a[1]:.0f}-{a[2]:.0f}), with the opponent's rating {b[0]:.0f} "
              f"({b[1]:.0f}-{b[2]:.0f})")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
