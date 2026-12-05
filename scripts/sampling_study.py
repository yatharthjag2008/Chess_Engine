"""How the bot's move sampling trades human-likeness against rare, blunder-prone picks, on held-out positions.

Usage:
    python scripts/sampling_study.py                         # the validation games, 100,000 positions
    python scripts/sampling_study.py --positions 20000 --split test

The bot picks a move from the model's probabilities. With temperature 1 it plays each move as often as the model
says players of that rating do, which with a small model includes many moves the model itself rates very unlikely:
over a game those rare picks add up to the blunders players complain about. For each sampling setting this measures,
on positions from games the model never trained on, with each mover's real rating:

* human move match: how often the bot's pick would be the move the real player made (the expected share);
* rare picks: how often the bot plays a move the model gives under 5% (and under 2%);
* variety: how often the bot's pick is not the model's favourite (0 means the same game every time).

Writes reports/sampling/<model>/report.md and results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from chess_engine.config import load_config  # noqa: E402
from chess_engine.data.dataset import PositionDataset  # noqa: E402
from chess_engine.data.dataset_builder import dataset_output_dir  # noqa: E402
from chess_engine.model.features import inputs_from_batch  # noqa: E402
from chess_engine.model.inference import load_model  # noqa: E402
from chess_engine.model.masking import legal_probs  # noqa: E402
from chess_engine.training.validation import first_batches  # noqa: E402

# (label, temperature, min_prob): temperature 0 always plays the favourite.
SETTINGS = [
    ("temperature 1 (before)", 1.0, 0.0),
    ("temperature 1, min 5%", 1.0, 0.05),
    ("temperature 0.7", 0.7, 0.0),
    ("temperature 0.7, min 5%", 0.7, 0.05),
    ("temperature 0.5", 0.5, 0.0),
    ("temperature 0.5, min 5%", 0.5, 0.05),
    ("temperature 0.3, min 5%", 0.3, 0.05),
    ("always the favourite (temperature 0)", 0.0, 0.0),
]


def adjust(probs: torch.Tensor, temperature: float, min_prob: float) -> torch.Tensor:
    """The bot's probabilities (batch x moves), as chess_engine.bot.sampling.adjust_probabilities does per row."""
    top = probs.argmax(dim=1, keepdim=True)
    keep = probs >= min_prob
    keep.scatter_(1, top, True)                                   # the favourite always survives the filter
    if temperature == 0:
        return torch.zeros_like(probs).scatter_(1, top, 1.0)
    p = torch.where(keep, probs, torch.zeros_like(probs)).double()
    if temperature != 1:
        p = torch.where(p > 0, p.clamp_min(1e-300) ** (1 / temperature), torch.zeros_like(p))
    return (p / p.sum(dim=1, keepdim=True)).float()


def study(model_path: Path, dataset_dir: Path, split: str, positions: int, ratings) -> dict:
    model = load_model(model_path).model.eval()
    data = PositionDataset(dataset_dir, split)
    sums = {label: {"match": 0.0, "rare5": 0.0, "rare2": 0.0, "not_favourite": 0.0} for label, _, _ in SETTINGS}
    n = 0
    with torch.no_grad():
        for batch in first_batches(data, 2048, positions):
            out = model(inputs_from_batch(batch, ratings))
            probs = legal_probs(out.policy, torch.as_tensor(batch.legal_mask), strict=False)
            target = torch.as_tensor(batch.move)[:, None].long()
            favourite = probs.argmax(dim=1, keepdim=True)
            for label, temperature, min_prob in SETTINGS:
                p = adjust(probs, temperature, min_prob)
                s = sums[label]
                s["match"] += float(p.gather(1, target).sum())
                s["rare5"] += float((p * (probs < 0.05)).sum())
                s["rare2"] += float((p * (probs < 0.02)).sum())
                s["not_favourite"] += float((1 - p.gather(1, favourite)).sum())
            n += len(batch)
    return {"positions": n, "split": split, "model": str(model_path),
            "settings": [{"label": label, "temperature": t, "min_prob": m,
                          **{k: v / n for k, v in sums[label].items()}} for label, t, m in SETTINGS]}


def report(results: dict) -> str:
    lines = [f"# Bot move sampling: {Path(results['model']).parent.name}", "",
             f"{results['positions']:,} positions from the {results['split']} games (never trained on), each at its "
             "mover's real rating. Per move the bot plays:", "",
             "| setting | plays the human's move | picks under 5% | picks under 2% | not the favourite |",
             "|---|---:|---:|---:|---:|"]
    for s in results["settings"]:
        lines.append(f"| {s['label']} | {s['match']:.1%} | {s['rare5']:.1%} | {s['rare2']:.1%} | "
                     f"{s['not_favourite']:.1%} |")
    lines += ["", "Over a 40-move game, the expected number of picks under 5% is 40 times that share.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--positions", type=int, default=100_000)
    parser.add_argument("--out", default=None, help="output folder (default: reports/sampling/<model>)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    results = study(Path(cfg.bot.model), dataset_output_dir(cfg), args.split, args.positions, cfg.ratings)
    out = Path(args.out) if args.out else ROOT / "reports" / "sampling" / Path(cfg.bot.model).parent.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    text = report(results)
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
