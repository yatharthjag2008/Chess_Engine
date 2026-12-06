"""Does the bot make as many mistakes as real players of its rating? Measured on the same positions, with Stockfish.

Usage:
    python scripts/accuracy_match.py                        # validation games, 800 positions per rating band
    python scripts/accuracy_match.py --split test --positions 400

For positions from real games the model never trained on, grouped by the mover's rating band, Stockfish judges the
move the player actually made and every move the bot might make there (each move the model gives at least 2% at the
player's rating, plus its favourite). From that, per rating band:

* the players' accuracy (Lichess's per-move formula), average centipawn loss, and inaccuracies, mistakes and blunders
  per 100 moves (the review's thresholds: losing 10 / 20 / 30 win-% points);
* the same, expected, for the bot at each carefulness setting (temperature and minimum probability), imitating that
  band's players;
* the setting whose blunders and accuracy come closest to the players', which is what that rating should use.

Writes reports/accuracy/<model>/results.json and report.md.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chess  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chess_engine.bot.sampling import SamplingSettings, adjust_probabilities  # noqa: E402
from chess_engine.config import load_config  # noqa: E402
from chess_engine.data.dataset_builder import dataset_output_dir  # noqa: E402
from chess_engine.model.inference import load_model  # noqa: E402
from chess_engine.review.classify import classify  # noqa: E402
from chess_engine.review.scoring import CP_CAP, move_accuracy, win_percent  # noqa: E402
from chess_engine.stockfish import find_stockfish  # noqa: E402

# Carefulness settings tried for every band: (temperature, minimum probability), loosest first.
SETTINGS = [(1.0, 0.02), (0.85, 0.03), (0.7, 0.04), (0.55, 0.05), (0.4, 0.05), (0.25, 0.05), (0.0, 0.0)]
CANDIDATE_MIN = 0.02            # moves the bot can play under every setting above (and the favourite)
DEPTH = 10


# --------------------------------------------------------------------------- positions


def sample_positions(cfg, split: str, per_band: int, seed: int = 0) -> list[dict]:
    """Up to ``per_band`` positions per rating band from ``split``'s games: fen, the move played, the mover's rating."""
    games = pd.read_parquet(dataset_output_dir(cfg) / "games.parquet")
    games = games[games["split"] == split]
    store = pd.read_parquet(cfg.paths.processed_dir / "games" / f"{dataset_output_dir(cfg).name}.parquet",
                            columns=["game_id", "moves"])
    moves = dict(zip(store["game_id"], store["moves"]))
    edges = list(cfg.ratings.bucket_edges)
    rng = np.random.default_rng(seed)
    pool: dict[int, list[tuple]] = {i: [] for i in range(len(edges))}
    for row in games.itertuples():
        sans = moves.get(row.game_id)
        if sans is None:
            continue
        for ply in range(len(sans)):
            elo = row.white_elo if ply % 2 == 0 else row.black_elo
            band = max(i for i, e in enumerate(edges) if elo >= e) if elo >= edges[0] else None
            if band is not None:
                pool[band].append((row.game_id, ply, int(elo)))
    out = []
    for band, items in pool.items():
        pick = rng.choice(len(items), min(per_band, len(items)), replace=False) if items else []
        for i in sorted(pick):
            game_id, ply, elo = items[i]
            board = chess.Board()
            for san in moves[game_id][:ply]:
                board.push_san(san)
            played = board.parse_san(moves[game_id][ply])
            out.append({"band": band, "elo": elo, "fen": board.fen(), "played": played.uci()})
    return out


# --------------------------------------------------------------------------- Stockfish, in parallel

_engine = None


def _start(command: str) -> None:
    global _engine
    from chess_engine.review.engine import StockfishAnalyzer

    _engine = StockfishAnalyzer(command, depth=DEPTH, multipv=3, threads=1, hash_mb=32)


def _judge(job: tuple[str, list[str]]) -> dict:
    """The mover's best evaluation and the value of each move in ``ucis`` (centipawns, the mover's view)."""
    fen, ucis = job
    board = chess.Board(fen)
    analysis = _engine.analyse(board)
    values = {}
    for uci in ucis:
        move = chess.Move.from_uci(uci)
        line = analysis.line_for(move)
        if line is not None:
            values[uci] = line.cp
        else:
            after = board.copy(stack=False)
            after.push(move)
            values[uci] = -_engine.analyse(after).best_cp
    return {"best": analysis.best_cp, "values": values}


# --------------------------------------------------------------------------- measures


def move_measures(best_cp: int, cp: int, review_cfg) -> dict[str, float]:
    """Accuracy, centipawn loss and the review's class of one move (as the Review page judges it)."""
    win_before, win_after = win_percent(best_cp), win_percent(min(cp, best_cp))
    lost = win_before - win_after
    cls = classify(lost, cp >= best_cp, review_cfg).value
    cap = lambda x: max(-CP_CAP, min(CP_CAP, x))  # noqa: E731
    return {"accuracy": move_accuracy(win_before, win_after), "cp_loss": max(0, cap(best_cp) - cap(cp)),
            "inaccuracy": float(cls == "inaccuracy"), "mistake": float(cls == "mistake"),
            "blunder": float(cls == "blunder")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--positions", type=int, default=800, help="positions per rating band")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (mp.cpu_count() or 2) - 2)))
    parser.add_argument("--out", default=None)
    parser.add_argument("--save", action="store_true",
                        help="also keep every position's numbers (positions.jsonl.gz), for calibrating the blunder guard")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    predictor = load_model(cfg.bot.model).predictor()
    positions = sample_positions(cfg, args.split, args.positions)
    print(f"{len(positions)} positions from the {args.split} games", flush=True)

    # The model's probabilities at the mover's rating, and the moves the bot could play under any setting.
    jobs = []
    for pos in positions:
        prediction = predictor.predict(chess.Board(pos["fen"]), pos["elo"])
        pos["moves"] = [m.move.uci() for m in prediction.moves]
        pos["probs"] = [float(m.prob) for m in prediction.moves]
        candidates = [u for u, p in zip(pos["moves"], pos["probs"]) if p >= CANDIDATE_MIN] or pos["moves"][:1]
        jobs.append((pos["fen"], sorted(set(candidates) | {pos["played"]})))

    command = str(find_stockfish(cfg.stockfish.path))
    with mp.Pool(args.workers, initializer=_start, initargs=(command,)) as pool:
        judged = []
        for i, result in enumerate(pool.imap(_judge, jobs, chunksize=8), 1):
            judged.append(result)
            if i % 500 == 0:
                print(f"  {i} of {len(jobs)} positions judged", flush=True)

    keys = ["accuracy", "cp_loss", "inaccuracy", "mistake", "blunder"]
    bands = sorted({p["band"] for p in positions})
    rows = []
    for band in bands:
        idx = [i for i, p in enumerate(positions) if p["band"] == band]
        human = {k: 0.0 for k in keys}
        bot = {s: {k: 0.0 for k in keys} for s in SETTINGS}
        for i in idx:
            pos, j = positions[i], judged[i]
            for k, v in move_measures(j["best"], j["values"][pos["played"]], cfg.review).items():
                human[k] += v
            for s in SETTINGS:
                probs = adjust_probabilities(np.array(pos["probs"]), SamplingSettings(temperature=s[0], min_prob=s[1]))
                for uci, p in zip(pos["moves"], probs):
                    if p <= 0:
                        continue
                    for k, v in move_measures(j["best"], j["values"][uci], cfg.review).items():
                        bot[s][k] += p * v
        n = len(idx)
        scale = lambda d: {k: (d[k] / n) * (100 if k in ("inaccuracy", "mistake", "blunder") else 1) for k in keys}  # noqa: E731
        human_m = scale(human)
        bot_m = {s: scale(bot[s]) for s in SETTINGS}
        # Closest setting: blunders per 100 moves first (what players notice), then accuracy.
        def gap(s):
            b = bot_m[s]
            return abs(b["blunder"] - human_m["blunder"]) + 0.25 * abs(b["accuracy"] - human_m["accuracy"])
        best = min(SETTINGS, key=gap)
        rows.append({"band": band, "label": cfg.ratings.bucket_labels()[band], "positions": n, "players": human_m,
                     "bot": {f"{t:g}/{m:g}": bot_m[(t, m)] for t, m in SETTINGS},
                     "closest": {"temperature": best[0], "min_prob": best[1]}})

    results = {"split": args.split, "depth": DEPTH, "model": str(cfg.bot.model), "settings": SETTINGS, "bands": rows}
    out = Path(args.out) if args.out else ROOT / "reports" / "accuracy" / Path(cfg.bot.model).parent.name
    out.mkdir(parents=True, exist_ok=True)
    if args.save:              # per position: the model's moves and probabilities, Stockfish's values (aggregate data,
        # derived from Lichess's CC0 games, so it may be kept); written next to the report, not into the site
        with gzip.open(out / f"positions_{args.split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for pos, j in zip(positions, judged):
                f.write(json.dumps({"band": pos["band"], "elo": pos["elo"], "played": pos["played"],
                                    "moves": pos["moves"][:40], "probs": [round(x, 6) for x in pos["probs"][:40]],
                                    "best": j["best"], "values": j["values"]}) + "\n")
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    text = render(results)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def render(results: dict) -> str:
    lines = [f"# Mistakes per move: real players and the bot ({results['split']} games, Stockfish depth "
             f"{results['depth']})", "",
             "Same positions for both: the move the player made, and the bot's expected move at each carefulness "
             "setting (temperature/minimum probability), imitating that rating band. Per 100 moves.", ""]
    for row in results["bands"]:
        h = row["players"]
        lines += [f"## Rated {row['label']} ({row['positions']} positions)", "",
                  "| who | accuracy | avg. loss (cp) | inaccuracies | mistakes | blunders |",
                  "|---|---:|---:|---:|---:|---:|",
                  f"| **real players** | {h['accuracy']:.1f}% | {h['cp_loss']:.0f} | {h['inaccuracy']:.1f} | "
                  f"{h['mistake']:.1f} | {h['blunder']:.1f} |"]
        for name, b in row["bot"].items():
            mark = " (closest)" if name == f"{row['closest']['temperature']:g}/{row['closest']['min_prob']:g}" else ""
            lines.append(f"| bot {name}{mark} | {b['accuracy']:.1f}% | {b['cp_loss']:.0f} | {b['inaccuracy']:.1f} | "
                         f"{b['mistake']:.1f} | {b['blunder']:.1f} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
