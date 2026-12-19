"""How often the bot and its opponents erred in a Lichess strength run: every move judged by Stockfish (depth 10).

The strength test (scripts/lichess_strength.py) says how the bot scored; this says how it played. Per dial label,
for the bot and for its opponents: accuracy, average centipawn loss, and inaccuracies, mistakes and blunders per
100 moves (the review's thresholds, as in scripts/accuracy_match.py, so the numbers compare with real players').

Usage:
    python scripts/lichess_errors.py reports/lichess/<model>_strength    # downloads games.pgn once, writes errors.md
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

KINDS = ("inaccuracy", "mistake", "blunder")


def tally(rows: Sequence[Mapping]) -> list[dict]:
    """Per label and side (bot / opponents): games, moves, mean accuracy, average loss and errors per 100 moves.
    ``rows``: one per game and side, with label, who, moves, accuracy, cp_loss (average) and the error counts."""
    groups: dict[tuple[int, str], list[Mapping]] = defaultdict(list)
    for r in rows:
        groups[(int(r["label"]), r["who"])].append(r)
    out = []
    for (label, who), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] != "bot")):
        moves = sum(r["moves"] for r in rs)
        if not moves:
            continue
        out.append({"label": label, "who": who, "games": len(rs), "moves": moves,
                    "accuracy": round(sum(r["accuracy"] for r in rs) / len(rs), 1),
                    "cp_loss": round(sum(r["cp_loss"] * r["moves"] for r in rs) / moves, 1),
                    **{f"{k}_per_100": round(100 * sum(r[k] for r in rs) / moves, 2) for k in KINDS}})
    return out


def render(table: Sequence[Mapping], run: str) -> str:
    lines = [f"# How the bot played: {run}", "",
             "Every move of the strength games judged by Stockfish at depth 10, with the review's thresholds (losing "
             "10 / 20 / 30 win-% points: inaccuracy / mistake / blunder). Accuracy is Lichess's per-game formula, "
             "averaged over games.", "",
             "| dial label | side | games | moves | accuracy | avg. loss (cp) | inaccuracies / 100 | mistakes / 100 "
             "| blunders / 100 |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        lines.append(f"| {r['label']} | {'bot' if r['who'] == 'bot' else 'opponents'} | {r['games']} | {r['moves']} | "
                     f"{r['accuracy']:.1f}% | {r['cp_loss']:.0f} | {r['inaccuracy_per_100']:.1f} | "
                     f"{r['mistake_per_100']:.1f} | {r['blunder_per_100']:.1f} |")
    lines += ["", "Real players' rates on the same thresholds are in reports/accuracy/<model>/report.md. They are "
              "measured on positions from their own games, and errors in a game depend on the position (a lost "
              "position has few left to make), so compare them roughly.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="a strength run's folder (with games.jsonl)")
    parser.add_argument("--depth", type=int, default=10)
    args = parser.parse_args(argv)

    import chess.pgn

    from chess_engine.config import load_config
    from chess_engine.review.analyzer import review_game
    from chess_engine.review.engine import StockfishAnalyzer
    from chess_engine.stockfish import find_stockfish

    run = Path(args.run)
    games = [json.loads(line) for line in (run / "games.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    games = [g for g in games if g.get("score") is not None]
    pgn_path = run / "games.pgn"
    if not pgn_path.is_file():
        import requests

        response = requests.post("https://lichess.org/api/games/export/_ids?clocks=true",
                                 data=",".join(g["game_id"] for g in games),
                                 headers={"Accept": "application/x-chess-pgn"}, timeout=120)
        response.raise_for_status()
        pgn_path.write_text(response.text, encoding="utf-8")
    pgns = {}
    stream = io.StringIO(pgn_path.read_text(encoding="utf-8"))
    while (game := chess.pgn.read_game(stream)) is not None:
        pgns[game.headers.get("Site", "").rsplit("/", 1)[-1]] = game
    cfg = load_config()
    analyzer = StockfishAnalyzer(str(find_stockfish(cfg.stockfish.path)), depth=args.depth, multipv=1,
                                 threads=cfg.stockfish.threads, hash_mb=cfg.stockfish.hash_mb)
    rows = []
    try:
        for i, g in enumerate(games, 1):
            game = pgns.get(g["game_id"])
            if game is None:
                print(f"{g['game_id']}: not in {pgn_path.name}; skipped")
                continue
            sides = review_game(game, analyzer, cfg.review, depth=args.depth).summary()
            for who, color in (("bot", g["color"]), ("opponent", "black" if g["color"] == "white" else "white")):
                s = sides[color]
                rows.append({"game_id": g["game_id"], "label": g["label"], "who": who, "moves": s.moves,
                             "accuracy": s.accuracy or 0.0, "cp_loss": s.average_cp_loss or 0.0,
                             **{k: s.counts[k] for k in KINDS}})
            print(f"[{i}/{len(games)}] {g['game_id']} dial {g['label']}: bot {sides[g['color']].describe()}", flush=True)
    finally:
        analyzer.close()
    table = tally(rows)
    (run / "errors.json").write_text(json.dumps({"depth": args.depth, "by_label": table, "games": rows}, indent=1)
                                     + "\n", encoding="utf-8")
    (run / "errors.md").write_text(render(table, run.name), encoding="utf-8")
    print(render(table, run.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
