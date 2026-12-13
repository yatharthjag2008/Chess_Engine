"""Compare two or more trained models on the same held-out positions, with a verdict: is the new model better?

Every model scores exactly the same test positions (by default the laptop sample's test split), so the difference
is paired and its interval resamples whole games. Each model's own split settings (its run's config.yaml, next to
the model file) are checked: positions from games a model trained or validated on are left out. The report also
measures each model's rating sense (how much the real rating helps it) and lists the next steps.

Prints top-1 per rating bucket for every model and each model's difference to the first one, and writes
reports/compare/<model>_vs_<model>/report.md and results.json (and the predictions it computed).

Usage:
    python scripts/compare_models.py laptop_64x6 colab_128x10_500k            # run names (their best_model.pt) or files
    python scripts/compare_models.py checkpoints/laptop_64x6/best_model.pt checkpoints/laptop_64x6/final_model.pt
    python scripts/compare_models.py laptop_64x6 colab_128x10_500k --max-positions 50000 --rating-sense-positions 5000
    python scripts/compare_models.py laptop_64x6 colab_128x10_500k --device cuda

The first model is the reference. For a model trained elsewhere (Colab), copy its run's best_model.pt and
config.yaml into checkpoints/<run>/.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from chess_engine.config import ConfigError, load_config
from chess_engine.eval.evaluate import EvaluationError
from chess_engine.eval.model_comparison import compare_models
from chess_engine.model.inference import ModelFileError


def _find_model():  # reuse evaluate.py's lookup (scripts are not a package)
    spec = importlib.util.spec_from_file_location("evaluate_script", Path(__file__).with_name("evaluate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.find_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="model files, run directories or run names (first = reference)")
    parser.add_argument("--config", default=None, help="config file merged on top of configs/default.yaml")
    parser.add_argument("--dataset", default=None, help="dataset directory (default: from the config)")
    parser.add_argument("--out", default=None, help="output directory (default: reports/compare/<a>_vs_<b>)")
    parser.add_argument("--max-positions", type=int, default=None, help="only the first N test positions")
    parser.add_argument("--rating-sense-positions", type=int, default=20000,
                        help="positions re-scored at every rating for the rating sense (0 = skip)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--fresh", action="store_true", help="score again instead of reusing saved predictions")
    parser.add_argument("--json", default=None, help="also write the results to this JSON file")
    args = parser.parse_args(argv)
    if len(args.models) < 2:
        parser.error("give at least two models")
    try:
        cfg = load_config(args.config)
        find_model = _find_model()
        paths = [find_model(m, cfg.paths.checkpoints_dir) for m in args.models]
        for path in paths:
            print(f"Model: {path}", flush=True)
        output = compare_models(cfg, paths, args.dataset, args.out, args.max_positions, args.rating_sense_positions,
                                args.device, reuse_predictions=not args.fresh,
                                log=lambda line: print(line, flush=True))
    except (ConfigError, EvaluationError, ModelFileError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        Path(args.json).write_text(json.dumps(output.results, indent=1) + "\n", encoding="utf-8")
    print()
    for name, verdict in output.results["verdicts"].items():
        print(f"{name} vs {output.results['reference']}: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
