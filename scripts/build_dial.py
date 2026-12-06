"""Write the website's strength dial (site/data/dial.json) from a strength-ladder validation run.

Usage:
    python scripts/build_dial.py        # reports/elo/laptop_64x6_best_model_ladder -> site/data/dial.json

Each step of the ladder (elo_validation.py --ladder) is a model rating with its own carefulness (temperature,
minimum probability), measured against Stockfish levels and its neighbours. The labels are measured strength on the
plain dial's scale: the strength the input 1500 measured with temperature 1 (the plain run) keeps the label 1500,
an assumption, as the measurements are on Stockfish's scale. Steps on the dial are measured Elo steps, and only the
strengths the bot can play are offered. See chess_engine.eval.dial. Re-run after a new model and new runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_engine.eval.dial import anchor_strength_of, load_calibration  # noqa: E402

RESULTS = ROOT / "reports" / "elo" / "laptop_64x6_best_model_ladder" / "results.json"   # the ladder run
PLAIN = ROOT / "reports" / "elo" / "laptop_64x6_best_model" / "results.json"   # temperature 1: the label scale
TARGET = ROOT / "site" / "data" / "dial.json"


def main(argv: list[str] | None = None, write: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default=str(RESULTS), help="a ladder run's results.json")
    parser.add_argument("--plain", default=str(PLAIN), help="the temperature-1 run that sets the label scale")
    parser.add_argument("--out", default=str(TARGET), help="where to write (default: site/data/dial.json)")
    parser.add_argument("--anchor", type=int, default=1500, help="the input that keeps its label (default 1500)")
    args = parser.parse_args(argv)
    anchor_strength = round(anchor_strength_of(args.plain, args.anchor), 3)
    calibration = load_calibration(args.results, args.anchor, anchor_strength)
    data = {"source": Path(args.results).parent.name, "scale_from": Path(args.plain).parent.name,
            **calibration.to_dict()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    write(f"dial {data['min']}-{data['max']} (anchor {data['anchor']}): "
          + ", ".join(f"{p['input']}@{p['temperature']:g}->{p['label']:.0f}" if p.get("temperature") is not None
                      else f"{p['input']}->{p['label']:.0f}" for p in data["points"]) + f" -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
