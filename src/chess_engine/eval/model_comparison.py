"""Compare trained models on the same held-out positions: which predicts human moves better, and by how much.

    output = compare_models(cfg, ["checkpoints/laptop_64x6/best_model.pt", "checkpoints/colab_128x10/best_model.pt"])
    output.report_path    # reports/compare/laptop_64x6_best_model_vs_colab_128x10_best_model/report.md

The first model is the reference. Every model scores the same positions of one dataset split, so each difference
is paired (per position) and its interval comes from resampling whole games (:mod:`.compare`).

Fairness is checked, not assumed. A game's split is a pure function of its id and the split settings
(:mod:`chess_engine.data.splits`), so for each model the split settings it was trained with (the run's
``config.yaml``, next to the model file) say whether it saw a game in training or validation. Positions from
such games are left out of the comparison for every model, and the report says how many there were.

Beyond accuracy, the report measures each model's **rating sense**: how much better it predicts players when told
their real rating than when told one fixed rating for everyone (the best single one). The laptop model's
weak point was exactly this: in top-1 terms it gained almost nothing from the rating.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml

from chess_engine.config import Config, SplitConfig
from chess_engine.data.dataset import PositionDataset
from chess_engine.data.dataset_builder import GAMES_INDEX_NAME, dataset_output_dir
from chess_engine.data.splits import assign_split
from chess_engine.eval.bootstrap import cluster_bootstrap
from chess_engine.eval.compare import compare_tables, format_comparison
from chess_engine.eval.cross_rating import cross_rating_from_tables
from chess_engine.eval.evaluate import EvaluationError, model_name, shown_path
from chess_engine.eval.predictions import PredictionTable, predict_split
from chess_engine.model.inference import LoadedModel, load_model
from chess_engine.model.network import count_parameters
from chess_engine.training.run_log import CONFIG_NAME, json_safe

Logger = Callable[[str], None]


@dataclass(frozen=True)
class ComparisonOutput:
    """What :func:`compare_models` wrote."""

    results: dict[str, Any]
    output_dir: Path
    report_path: Path


def training_split(model_path: str | Path) -> tuple[SplitConfig | None, str]:
    """The split settings the model was trained with (its run's ``config.yaml``), and where they came from."""
    config = Path(model_path).parent / CONFIG_NAME
    if not config.is_file():
        return None, f"no {CONFIG_NAME} next to the model"
    raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    try:
        return SplitConfig.model_validate(raw["data"]["split"]), shown_path(config)
    except (KeyError, TypeError, ValueError):
        return None, f"{shown_path(config)} has no data.split settings"


def unseen_games(game_ids: Sequence[str], split: SplitConfig) -> np.ndarray:
    """bool per game: the model trained with ``split`` kept it out of training and validation."""
    return np.array([assign_split(g, split) == "test" for g in game_ids], dtype=bool)


def cached_predictions(model_path: Path, dataset_dir: Path, split: str, positions: int,
                       places: Sequence[Path]) -> PredictionTable | None:
    """A saved prediction table of this model covering the first ``positions`` positions of the split, if any.

    Tables score a split's positions in stored order, so the first rows of a longer table are the table of
    fewer positions.
    """
    for path in places:
        if not path.is_file():
            continue
        try:
            table = PredictionTable.load(path)
        except (OSError, ValueError, KeyError):
            continue
        meta = table.meta
        same_data = Path(meta.get("dataset", "")).resolve() == dataset_dir.resolve() and meta.get("split") == split
        model_ok = meta.get("model") in (None, str(model_path.resolve()))
        if same_data and model_ok and meta.get("conditioned_bucket") is None and len(table) >= positions:
            if path.stat().st_mtime >= model_path.stat().st_mtime:      # not older than the model file
                return table.take(np.arange(positions))
    return None


def _log_target(table: PredictionTable) -> np.ndarray:
    return np.log(np.maximum(table["target_prob"].astype(np.float64), 1e-12))


def rating_sense(tables: Sequence[PredictionTable], labels: Sequence[str], samples: int, confidence: float,
                 seed: int) -> dict[str, Any]:
    """How much the real rating helps: each position predicted at its own bucket vs. the best single bucket.

    ``tables[m]`` is the same positions with every mover told bucket ``m``.
    """
    cross = cross_rating_from_tables(tables, labels)
    bucket = tables[0]["bucket"].astype(np.int64)
    rows = np.arange(len(bucket))
    log_by_bucket = np.stack([_log_target(t) for t in tables])          # (buckets, positions)
    hit_by_bucket = np.stack([t.top1_hit.astype(np.float64) for t in tables])
    best_fixed = int(np.argmax(log_by_bucket.mean(axis=1)))            # the best one rating for everyone
    log_gain = log_by_bucket[bucket, rows] - log_by_bucket[best_fixed]
    top1_gain = hit_by_bucket[bucket, rows] - hit_by_bucket[best_fixed]
    games = tables[0]["game"]
    log_ci = cluster_bootstrap(log_gain, games, samples=samples, confidence=confidence, seed=seed).overall
    top1_ci = cluster_bootstrap(top1_gain, games, samples=samples, confidence=confidence, seed=seed).overall
    return {
        "positions": len(bucket),
        "fixed_bucket": labels[best_fixed],
        "matched_top1": float(hit_by_bucket[bucket, rows].mean()),
        "fixed_top1": float(hit_by_bucket[best_fixed].mean()),
        "top1_gain": {"difference": float(top1_gain.mean()), "ci": list(top1_ci)},
        "log_likelihood_gain": {"difference": float(log_gain.mean()), "ci": list(log_ci)},
        "best_model_bucket": cross["best_model_bucket"],
    }


def _paired(values: np.ndarray, games: np.ndarray, samples: int, confidence: float, seed: int) -> dict[str, Any]:
    ci = cluster_bootstrap(values, games, samples=samples, confidence=confidence, seed=seed).overall
    return {"difference": float(values.mean()), "ci": list(ci)}


def verdict(difference: float, ci: Sequence[float]) -> str:
    """``better``, ``worse`` or ``no clear difference`` from a difference's interval."""
    low, high = ci
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    return "no clear difference"


def compare_models(
    cfg: Config,
    model_paths: Sequence[str | Path],
    dataset_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_positions: int | None = None,
    rating_sense_positions: int = 20000,
    device: str = "cpu",
    reuse_predictions: bool = True,
    log: Logger = print,
) -> ComparisonOutput:
    """Score every model on the same held-out positions and write ``results.json`` and ``report.md``.

    Args:
        model_paths: Model files; the first is the reference the others are compared with.
        dataset_dir: Built dataset; default: the config's (the laptop sample, whose test games neither model
            trained on when both used the same split settings).
        max_positions: Only the first N positions of the split (default: all, or ``cfg.evaluation.max_positions``).
        rating_sense_positions: Positions re-scored at every rating bucket for the rating sense (0: skip).
        reuse_predictions: Use a model's saved predictions (``reports/eval/<model>/predictions.npz`` or this
            comparison's own) when they cover the same positions, instead of scoring again.
    """
    start = time.perf_counter()
    e = cfg.evaluation
    paths = [Path(p) for p in model_paths]
    if len(paths) < 2:
        raise EvaluationError("give at least two models to compare")
    names = [model_name(p) for p in paths]
    if len(set(names)) != len(names):
        raise EvaluationError(f"two models have the same name ({names}); put them in differently named run folders")
    dataset_dir = Path(dataset_dir) if dataset_dir is not None else dataset_output_dir(cfg)
    if not (dataset_dir / "manifest.json").is_file():
        raise EvaluationError(f"no dataset at {dataset_dir} (build it with scripts/build_dataset.py)")
    out = Path(output_dir) if output_dir is not None else cfg.paths.reports_dir / "compare" / "_vs_".join(names)
    out.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, LoadedModel] = {name: load_model(path, device) for name, path in zip(names, paths)}
    data = PositionDataset(dataset_dir, e.split)
    edges = data.manifest["ratings"]["bucket_edges"]
    for name, model in loaded.items():
        if model.ratings.bucket_edges != edges:
            raise EvaluationError(f"{name} and the dataset use different rating buckets")
    labels = loaded[names[0]].ratings.bucket_labels()
    wanted = max_positions if max_positions is not None else e.max_positions
    total = len(data) if wanted is None else min(wanted, len(data))
    if total == 0:
        raise EvaluationError(f"the {e.split} split is empty")

    # Predictions: every model on the same first `total` positions.
    tables: dict[str, PredictionTable] = {}
    for name, path in zip(names, paths):
        places = [out / f"predictions_{name}.npz", cfg.paths.reports_dir / "eval" / name / "predictions.npz"]
        table = cached_predictions(path, dataset_dir, e.split, total, places) if reuse_predictions else None
        if table is not None:
            log(f"{name}: reusing saved predictions on {total:,} {e.split} positions")
        else:
            t0 = time.perf_counter()
            log(f"{name}: predicting {total:,} {e.split} positions on {device} ...")
            table = predict_split(loaded[name].model, data, loaded[name].ratings, e.batch_size, device=device,
                                  max_positions=total, calibration_bins=e.calibration_bins)
            table.meta["model"] = str(path.resolve())
            table.save(out / f"predictions_{name}.npz")
            log(f"  done in {time.perf_counter() - t0:.0f} s")
        tables[name] = table

    # Fairness: leave out positions from games any model trained or validated on.
    games_index = pq.read_table(dataset_dir / GAMES_INDEX_NAME, columns=["game", "game_id"]).to_pydict()
    game_ids = dict(zip(games_index["game"], games_index["game_id"]))
    rows_game = tables[names[0]]["game"]
    eval_games = np.unique(rows_game)
    eval_ids = [game_ids[int(g)] for g in eval_games]
    keep_game = np.ones(len(eval_games), dtype=bool)
    leak_check: dict[str, Any] = {}
    for name, path in zip(names, paths):
        split, source = training_split(path)
        if split is None:
            leak_check[name] = {"checked": False, "source": source}
            continue
        unseen = unseen_games(eval_ids, split)
        keep_game &= unseen
        leak_check[name] = {"checked": True, "source": source, "seen_games": int((~unseen).sum())}
    keep = np.isin(rows_game, eval_games[keep_game])
    if not keep.any():
        raise EvaluationError("every evaluation game was seen in training or validation by one of the models")
    if not keep.all():
        log(f"leaving out {int((~keep).sum()):,} positions from {int((~keep_game).sum())} games a model trained on")
        tables = {name: table.take(np.flatnonzero(keep)) for name, table in tables.items()}
    reference = tables[names[0]]
    games = reference["game"]

    comparison = compare_tables(tables, labels, e.bootstrap_samples, e.confidence, e.seed)
    log(format_comparison(comparison))
    log_likelihood = {name: _paired(_log_target(tables[name]) - _log_target(reference), games,
                                    e.bootstrap_samples, e.confidence, e.seed) for name in names[1:]}

    sense: dict[str, Any] = {}
    n_sense = min(rating_sense_positions, len(reference))
    if n_sense > 0:
        sense_rows = np.flatnonzero(keep)[:n_sense] if not keep.all() else np.arange(n_sense)
        last = int(sense_rows[-1]) + 1
        for name in names:
            t0 = time.perf_counter()
            log(f"{name}: rating sense, {n_sense:,} positions x {len(labels)} ratings ...")
            per_bucket = [predict_split(loaded[name].model, data, loaded[name].ratings, e.batch_size, device=device,
                                        max_positions=last, conditioned_bucket=b).take(sense_rows)
                          for b in range(len(labels))]
            sense[name] = rating_sense(per_bucket, labels, e.bootstrap_samples, e.confidence, e.seed)
            log(f"  done in {time.perf_counter() - t0:.0f} s")

    models = {}
    for name, path in zip(names, paths):
        extra = loaded[name].extra
        model = loaded[name].model
        models[name] = {"path": shown_path(path), "parameters": count_parameters(model)["total"],
                        "step": extra.get("step"), "val_loss": extra.get("val_loss"), "val_top1": extra.get("val_top1"),
                        "leak_check": leak_check[name]}
    differences = comparison["differences"]
    results = json_safe({
        "reference": names[0],
        "labels": labels,
        "models": models,
        "move_matching": comparison["models"],
        "top1_difference": differences,
        "log_likelihood_difference": log_likelihood,
        "verdicts": {name: verdict(differences[name]["overall"]["difference"], differences[name]["overall"]["ci"])
                     for name in names[1:]},
        "rating_sense": sense,
        "setup": {"dataset": shown_path(dataset_dir), "split": e.split, "positions": len(reference),
                  "games": int(len(np.unique(games))), "left_out_positions": int((~keep).sum()),
                  "confidence": e.confidence, "bootstrap_samples": e.bootstrap_samples, "device": device,
                  "seconds": round(time.perf_counter() - start, 1)},
    })
    (out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    report = out / "report.md"
    report.write_text(render_comparison(results), encoding="utf-8")
    log(f"Report: {report}")
    return ComparisonOutput(results, out, report)


# --------------------------------------------------------------------------- the report

def _pts(d: dict[str, Any]) -> str:
    low, high = d["ci"]
    interval = f" ({low * 100:+.1f} to {high * 100:+.1f})" if low == low else ""
    return f"{d['difference'] * 100:+.1f} pts{interval}"


def _nats(d: dict[str, Any]) -> str:
    low, high = d["ci"]
    interval = f" ({low:+.4f} to {high:+.4f})" if low == low else ""
    return f"{d['difference']:+.4f}{interval}"


def render_comparison(r: dict[str, Any]) -> str:
    """The comparison as Markdown: verdict, setup, per-rating table, other metrics, rating sense, next steps."""
    names = list(r["models"])
    ref = r["reference"]
    others = names[1:]
    s = r["setup"]
    conf = int(s["confidence"] * 100)
    lines = [f"# Model comparison: {' vs '.join(names)}", ""]

    for name in others:
        d = r["top1_difference"][name]["overall"]
        v = r["verdicts"][name]
        a = r["move_matching"][ref]["overall"]["top1"]
        b = r["move_matching"][name]["overall"]["top1"]
        if v == "no clear difference":
            text = (f"**{name} and {ref} are not clearly different**: top-1 {b:.1%} vs {a:.1%}, a difference of "
                    f"{_pts(d)}, and the {conf}% interval includes zero.")
        else:
            text = (f"**{name} is {v} than {ref}**: it predicts the move players made {b:.1%} of the time against "
                    f"{a:.1%}, a difference of {_pts(d)} ({conf}% interval).")
        lines += [text, ""]

    leaks = []
    for name in names:
        lc = r["models"][name]["leak_check"]
        if lc["checked"]:
            leaks.append(f"{name}: {lc['seen_games']} of these games were in its training or validation games "
                         f"(split settings from {lc['source']})")
        else:
            leaks.append(f"{name}: **not checked** ({lc['source']}): copy the run's {CONFIG_NAME} next to the model")
    lines += [
        "## Setup", "",
        f"- Positions: {s['positions']:,} from {s['games']:,} games, the `{s['split']}` split of `{s['dataset']}`; "
        "every model scored exactly these positions.",
        f"- Intervals: {conf}% from {s['bootstrap_samples']} bootstrap samples of the per-position difference, "
        "resampling whole games.",
        "- Fairness (a game's split follows from its id, so each model's own split settings say what it saw):",
        *[f"  - {line}" for line in leaks],
    ]
    if s["left_out_positions"]:
        lines.append(f"  - {s['left_out_positions']:,} positions from games a model saw were left out for every model.")
    lines += ["", "| model | parameters | training steps | validation loss |", "|---|---:|---:|---:|"]
    for name in names:
        m = r["models"][name]
        val = f"{m['val_loss']:.4f}" if isinstance(m["val_loss"], (int, float)) else "-"
        steps = f"{m['step']:,}" if isinstance(m["step"], int) else "-"
        lines.append(f"| {name} | {m['parameters']:,} | {steps} | {val} |")

    lines += ["", "## Top-1 accuracy by the player's rating", ""]
    header = "| rating | positions | " + " | ".join(names) + " | " + " | ".join(f"{n} - {ref}" for n in others) + " |"
    lines += [header, "|---|---:|" + "---:|" * (len(names) + len(others))]
    for label in r["labels"]:
        stats = r["move_matching"][ref]["buckets"][label]
        if not stats.get("positions"):
            continue
        cells = [f"{r['move_matching'][n]['buckets'][label]['top1']:.1%}" for n in names]
        diffs = [_pts(r["top1_difference"][n]["buckets"][label]) if label in r["top1_difference"][n]["buckets"]
                 else "-" for n in others]
        lines.append(f"| {label} | {stats['positions']:,} | " + " | ".join(cells + diffs) + " |")
    cells = [f"**{r['move_matching'][n]['overall']['top1']:.1%}**" for n in names]
    diffs = [f"**{_pts(r['top1_difference'][n]['overall'])}**" for n in others]
    lines.append(f"| all | {s['positions']:,} | " + " | ".join(cells + diffs) + " |")

    lines += ["", "## Other measures", "",
              "| model | top-1 | top-3 | top-5 | log-likelihood per move | perplexity |", "|---|---:|---:|---:|---:|---:|"]
    for name in names:
        o = r["move_matching"][name]["overall"]
        lines.append(f"| {name} | {o['top1']:.1%} | {o['top3']:.1%} | {o['top5']:.1%} | {o['log_likelihood']:.4f} | "
                     f"{o['perplexity']:.2f} |")
    lines.append("")
    for name in others:
        lines.append(f"Log-likelihood per move, {name} - {ref}: {_nats(r['log_likelihood_difference'][name])} "
                     "(higher is better: the probability given to the move actually played).")

    if r["rating_sense"]:
        lines += ["", "## Rating sense", "",
                  "How much better each model predicts players when told their real rating than when told one fixed "
                  "rating for everyone (the best single one). Bigger is better: this is what makes the strength "
                  "dial and the rating estimate work.", "",
                  "| model | positions | top-1, real rating | top-1, one rating | gain | log-likelihood gain |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in names:
            g = r["rating_sense"].get(name)
            if g:
                lines.append(f"| {name} | {g['positions']:,} | {g['matched_top1']:.1%} | {g['fixed_top1']:.1%} "
                             f"({g['fixed_bucket']}) | {_pts(g['top1_gain'])} | {_nats(g['log_likelihood_gain'])} |")

    lines += ["", "## Next steps", ""]
    better = [n for n in others if r["verdicts"][n] == "better"]
    if better:
        best = better[0]
        lines += [
            f"{best} is the better predictor. Before the bot and the website use it:",
            "",
            f"1. Point `bot.model` in `configs/default.yaml` at `{r['models'][best]['path']}`.",
            "2. Re-fit the blunder guard for it: `python scripts/accuracy_match.py --save`, then "
            "`python scripts/fit_guard.py`.",
            "3. Re-measure the dial in games: `python scripts/calibrate_dial.py` (hours; it writes "
            "`site/data/dial.json`). The old model's settings will not carry over exactly.",
            "4. Export it to the website: `python scripts/build_site.py --export`, run the site tests, commit.",
        ]
    else:
        lines.append(f"Nothing to switch: no model is clearly better than {ref}.")
    lines.append("")
    return "\n".join(lines)
