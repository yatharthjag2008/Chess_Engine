"""How the bot did against people and against bots in the games it accepted on Lichess.

scripts/lichess_bot.py --record <file> writes each game down (the dial setting it played at, the opponent's rating,
whether the opponent is a bot, the result). This adds them up separately for people and for bots: games, score,
average label and opponent, and the performance rating, so the dial's labels (measured against bots) can be read
against people.

Usage:
    python scripts/lichess_people.py reports/lichess/<model>_challenges/games.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from chess_engine.eval.lichess_strength import performance  # noqa: E402


def summary(records: Sequence[Mapping], bootstrap: int = 500, seed: int = 0) -> list[dict]:
    """Per opponent kind (people, bots): the counted games' score, average label and opponent rating, the
    performance with a 95% bootstrap interval, and how far it sits from the labels."""
    rng = np.random.default_rng(seed)
    games = [r for r in records if r.get("score") is not None and r.get("opponent_rating")]
    out = []
    for kind, mine in (("people", [r for r in games if r.get("opponent_title") != "BOT"]),
                       ("bots", [r for r in games if r.get("opponent_title") == "BOT"])):
        if not mine:
            continue
        opp = np.array([r["opponent_rating"] for r in mine], dtype=float)
        score = np.array([r["score"] for r in mine], dtype=float)
        label = float(np.mean([r["bot_rating"] for r in mine]))
        perf = performance(opp, score)
        spread = [performance(opp[i], score[i]) for i in (rng.integers(0, len(mine), len(mine))
                                                          for _ in range(bootstrap))]
        out.append({"opponents": kind, "games": len(mine), "rated": sum(bool(r.get("rated")) for r in mine),
                    "score": float(score.mean()), "label_mean": round(label), "opponent_mean": round(float(opp.mean())),
                    "performance": round(perf), "low": round(float(np.percentile(spread, 2.5))),
                    "high": round(float(np.percentile(spread, 97.5))), "above_labels": round(perf - label)})
    return out


def render(rows: Sequence[Mapping]) -> str:
    if not rows:
        return "No counted games yet."
    lines = ["| opponents | games (rated) | score | avg. label | avg. opponent | performance (95%) | performance - label |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['opponents']} | {r['games']} ({r['rated']}) | {r['score']:.0%} | {r['label_mean']} | "
              f"{r['opponent_mean']} | {r['performance']} ({r['low']} to {r['high']}) | {r['above_labels']:+d} |"
              for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("records", help="the file lichess_bot.py --record wrote")
    args = parser.parse_args(argv)
    path = Path(args.records)
    if not path.is_file():
        print(f"error: no records at {path}", file=sys.stderr)
        return 1
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(render(summary(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
