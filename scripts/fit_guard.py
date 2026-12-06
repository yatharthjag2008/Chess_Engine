"""Fit the blunder guard per rating, so the bot makes mistakes and blunders as often as real players of that rating.

Usage:
    python scripts/fit_guard.py                    # fit on the validation positions -> reports/accuracy/<model>/fitted_dial.json
    python scripts/fit_guard.py --check test       # also report the fitted guard on the test positions

Reads the per-position data of scripts/accuracy_match.py --save (reports/accuracy/<model>/positions_<split>.jsonl.gz):
for each position, the model's moves and probabilities at the player's rating, Stockfish's value for every move the
bot might play and for the move the player made. For each rating band it tries the carefulness settings (temperature,
minimum probability) and the guard's keep_mistake / keep_blunder, and keeps the combination whose expected mistakes
and blunders per 100 moves come closest to the players' (accuracy breaks ties): at each band's rating the bot then
errs as often as its players. scripts/calibrate_dial.py turns these settings into the website's dial, measured in
games (site/data/dial.json).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from chess_engine.bot.guard import GuardSettings, guarded_probabilities, move_class  # noqa: E402
from chess_engine.bot.sampling import SamplingSettings, adjust_probabilities  # noqa: E402
from chess_engine.config import load_config  # noqa: E402
from chess_engine.review.classify import MoveClass  # noqa: E402
from chess_engine.review.scoring import CP_CAP, move_accuracy, win_percent  # noqa: E402

BASES = [(1.0, 0.02), (0.85, 0.03), (0.7, 0.04), (0.55, 0.05)]     # carefulness tried (all keep moves >= 2%)
KEEPS = [round(x, 2) for x in np.arange(0, 1.0001, 0.05)]
DEPTH = 10


def load_positions(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def measures(best: int, cp: int) -> np.ndarray:
    """[accuracy, cp loss, inaccuracy, mistake, blunder] of one move."""
    cls = move_class(best, cp)
    cap = lambda x: max(-CP_CAP, min(CP_CAP, x))  # noqa: E731
    return np.array([move_accuracy(win_percent(best), win_percent(min(cp, best))), max(0, cap(best) - cap(cp)),
                     float(cls is MoveClass.INACCURACY), float(cls is MoveClass.MISTAKE), float(cls is MoveClass.BLUNDER)])


def players(positions: list[dict]) -> np.ndarray:
    return np.mean([measures(p["best"], p["values"][p["played"]]) for p in positions], axis=0)


def prepare(positions: list[dict], base: tuple[float, float]) -> np.ndarray:
    """Per position, sums over the moves the bot might play at ``base`` carefulness, split by the guard's class:
    (chance, chance x measures) for other moves, inaccuracies, mistakes and blunders: P x 4 x 6."""
    out = np.zeros((len(positions), 4, 6))
    for i, p in enumerate(positions):
        play = adjust_probabilities(np.array(p["probs"]), SamplingSettings(temperature=base[0], min_prob=base[1]))
        for uci, q in zip(p["moves"], play):
            if q <= 0 or uci not in p["values"]:
                continue
            m = measures(p["best"], p["values"][uci])
            k = 3 if m[4] else 2 if m[3] else 1 if m[2] else 0
            out[i, k, 0] += q
            out[i, k, 1:] += q * m
    return out


def bot_grid(prepared: np.ndarray, keep_i: np.ndarray, keep_m: np.ndarray, keep_b: np.ndarray) -> np.ndarray:
    """The bot's expected measures per move for every (keep_inaccuracy, keep_mistake, keep_blunder) triple: G x 5,
    as guarded_probabilities weighs the moves (all chance on weight-0 moves: the unguarded chances)."""
    w = np.stack([np.ones_like(keep_m), keep_i, keep_m, keep_b], axis=1)             # G x 4
    chance = np.einsum("gk,pk->pg", w, prepared[:, :, 0])                              # P x G
    weighted = np.einsum("gk,pkm->pgm", w, prepared[:, :, 1:])                         # P x G x 5
    plain = prepared[:, :, 1:].sum(axis=1) / np.maximum(prepared[:, :, 0].sum(axis=1), 1e-12)[:, None]   # P x 5
    per_position = np.where(chance[:, :, None] > 0, weighted / np.maximum(chance, 1e-12)[:, :, None],
                            plain[:, None, :])
    return per_position.mean(axis=0)


def bot(positions: list[dict], base: tuple[float, float], guard: GuardSettings) -> np.ndarray:
    """The bot's expected [accuracy, cp loss, inaccuracy, mistake, blunder] per move."""
    return bot_grid(prepare(positions, base), np.array([guard.keep_inaccuracy]), np.array([guard.keep_mistake]),
                    np.array([guard.keep_blunder]))[0]


def per100(m: np.ndarray) -> dict:
    return {"accuracy": round(float(m[0]), 2), "cp_loss": round(float(m[1]), 1),
            "inaccuracies": round(float(m[2]) * 100, 2), "mistakes": round(float(m[3]) * 100, 2),
            "blunders": round(float(m[4]) * 100, 2)}


def gap(b: np.ndarray, h: np.ndarray) -> np.ndarray:
    """How far the bot is from the players: blunders, mistakes and inaccuracies per 100 moves, and accuracy."""
    per100 = np.abs(b[..., 2:] - h[2:]) * 100
    return per100[..., 2] + per100[..., 1] + 0.5 * per100[..., 0] + 0.5 * np.abs(b[..., 0] - h[0])


def fit_band(positions: list[dict]) -> dict:
    human = players(positions)
    ki, km, kb = (a.ravel() for a in np.meshgrid(KEEPS, KEEPS, KEEPS, indexing="ij"))
    best = None
    for base in BASES:
        grid = bot_grid(prepare(positions, base), ki, km, kb)
        scores = gap(grid, human)
        i = int(np.argmin(scores))
        if best is None or scores[i] < best[0]:
            best = (float(scores[i]), base, float(ki[i]), float(km[i]), float(kb[i]), grid[i])
    _, base, keep_i, keep_m, keep_b, b = best
    unguarded = bot(positions, base, GuardSettings())
    return {"temperature": base[0], "min_prob": base[1], "keep_inaccuracy": keep_i, "keep_mistake": keep_m,
            "keep_blunder": keep_b,
            "players": per100(human), "bot": per100(b), "bot_without_guard": per100(unguarded)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--data", default=None, help="folder of accuracy_match.py --save (default: reports/accuracy/<model>)")
    parser.add_argument("--check", default=None, choices=["test"], help="also score the fit on these positions")
    parser.add_argument("--out", default=None, help="the fitted dial (default: <data>/fitted_dial.json)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    data = Path(args.data) if args.data else ROOT / "reports" / "accuracy" / Path(cfg.bot.model).parent.name
    positions = load_positions(data / "positions_val.jsonl.gz")
    labels = cfg.ratings.bucket_labels()
    edges = list(cfg.ratings.bucket_edges)
    centers = [e + 100 for e in edges]                     # 900, 1100, ..., 2300 (the open top band as wide)
    bands = []
    for band in sorted({p["band"] for p in positions}):
        fit = fit_band([p for p in positions if p["band"] == band])
        bands.append({"band": band, "label": labels[band], "rating": centers[band], **fit})
        print(f"{labels[band]:>9}: temperature {fit['temperature']:g}, min {fit['min_prob']:g}, keep inaccuracies "
              f"{fit['keep_inaccuracy']:.2f}, mistakes {fit['keep_mistake']:.2f}, blunders {fit['keep_blunder']:.2f} | "
              f"players {fit['players']} | "
              f"bot {fit['bot']} | without the guard {fit['bot_without_guard']}", flush=True)
    check = None
    if args.check:
        test = load_positions(data / f"positions_{args.check}.jsonl.gz")
        check = []
        for b in bands:
            ps = [p for p in test if p["band"] == b["band"]]
            if not ps:
                continue
            guard = GuardSettings(b["keep_mistake"], b["keep_blunder"], DEPTH, b["keep_inaccuracy"])
            row = {"label": b["label"], "positions": len(ps), "players": per100(players(ps)),
                   "bot": per100(bot(ps, (b["temperature"], b["min_prob"]), guard)),
                   "bot_without_guard": per100(bot(ps, (b["temperature"], b["min_prob"]), GuardSettings()))}
            check.append(row)
            print(f"check {row['label']:>9}: players {row['players']} | bot {row['bot']}", flush=True)
    step = 50
    dial = {"source": "accuracy match (scripts/fit_guard.py)", "kind": "guarded", "depth": DEPTH, "step": step,
            "anchor": None, "min": int(np.ceil(bands[0]["rating"] / step) * step),
            "max": int(np.floor(bands[-1]["rating"] / step) * step),
            "points": [{"input": b["rating"], "label": b["rating"], "temperature": b["temperature"],
                        "min_prob": b["min_prob"], "keep_inaccuracy": b["keep_inaccuracy"], "keep_mistake": b["keep_mistake"],
                        "keep_blunder": b["keep_blunder"], "players": b["players"], "bot": b["bot"]} for b in bands]}
    out = Path(args.out) if args.out else data / "fitted_dial.json"
    out.write_text(json.dumps(dial, indent=1) + "\n", encoding="utf-8")
    (data / "guard_fit.json").write_text(json.dumps({"bands": bands, "check": check}, indent=1) + "\n",
                                         encoding="utf-8")
    print(f"dial {dial['min']}-{dial['max']} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
