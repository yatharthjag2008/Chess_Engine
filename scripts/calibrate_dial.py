"""Calibrate the website's dial to game strength: a label is how strong the bot plays, measured in games.

The per-move fit (scripts/fit_guard.py -> reports/accuracy/<model>/fitted_dial.json) makes the bot err as often as
real players of each rating, but in games against Stockfish its settings 1200-1800 played alike, and so did 2100
and 2300 (reports/elo/<model>_guarded). This script measures the bot along a strength path and builds a dial whose
steps are measured Elo steps:

- **The path.** The fitted settings from 900 to 2300 (a position there is the rating imitated), extended below with
  looser sampling and no guard (positions 500 and 700, imitating 900 players) and above with stricter sampling and a
  tighter guard (2500-2900, imitating 2300 players), so the dial can reach strengths the fitted settings do not.
- **The games.** Each new path bot plays Stockfish levels near its strength and its neighbours on the path; the
  guarded run's games at 900-2300 are reused. All of it goes on Stockfish's Elo scale (elo_validation's analysis).
- **The dial.** The measured strengths are made non-decreasing (isotonic regression), the fitted 1500 setting keeps
  the label 1500, and every other label is 1500 plus the measured Elo difference (chess_engine.eval.dial). A label
  plays at the lowest path position that measured that strength (the 1500 label at the 1500 position, even where
  others measured alike); only measured strengths are offered.

So the rating imitated is no longer always the label: a strong label may imitate 2300 players with a tight guard, a
weak one 900 players with loose sampling. The anchor is an assumption: the measurements are differences on
Stockfish's scale, not Lichess ratings.

- **On Lichess's scale.** Where the dial has been measured on Lichess (scripts/lichess_strength.py: a folder
  reports/lichess/<model>_strength with its results.json and dial.json, the dial it played), the anchor is replaced
  by those games: each tested label's path position has a smoothed Stockfish-scale strength and a Lichess
  performance, a weighted straight line maps one to the other, and every label is the Lichess rating its setting
  plays at (chess_engine.eval.dial.fit_line). The first test found the anchored labels 230-620 too high.

A model with no earlier games (no reports/elo/<model>_guarded, such as a newly trained one) is calibrated from
scratch: every path position plays the Stockfish levels around where the laptop model's position measured (one level
stronger too, for a stronger model) and its neighbours on the path. That is about 1,200 games; they are logged as
they finish, so the run can be stopped and continued.

Usage:
    python scripts/calibrate_dial.py                   # play the games (resumable), then write the dial and report
    python scripts/calibrate_dial.py --analyze-only    # only the dial and report, from the logged games
    python scripts/calibrate_dial.py --config X --dial reports/switch/X/dial.json   # another model, its own dial file
    python scripts/calibrate_dial.py --analyze-only --lichess reports/lichess/A reports/lichess/B   # these Lichess runs
    python scripts/calibrate_dial.py --analyze-only --lichess          # no Lichess runs: anchored at 1500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_engine.bot.guard import GuardedDial, GuardJudge, GuardSettings  # noqa: E402
from chess_engine.bot.player import BotPlayer  # noqa: E402
from chess_engine.config import load_config  # noqa: E402
from chess_engine.eval.dial import DialCalibration, calibrate, fit_line  # noqa: E402
from chess_engine.eval.elo_report import CHARTS, plot_dial, plot_scores, render_report  # noqa: E402
from chess_engine.eval.elo_validation import (  # noqa: E402
    GameLog,
    Pairing,
    analyze,
    bot_key,
    run_matches,
    stockfish_key,
)
from chess_engine.eval.evaluate import model_name, shown_path  # noqa: E402
from chess_engine.eval.players import BotAgent, Judge, StockfishPlayer  # noqa: E402
from chess_engine.training.run_log import json_safe  # noqa: E402

ANCHOR = 1500
KEYS = ("temperature", "min_prob", "keep_inaccuracy", "keep_mistake", "keep_blunder")
# Beyond the fitted settings: position, rating imitated, temperature, minimum probability, keep inaccuracies /
# mistakes / blunders. Below: looser than the fitted 900 and no guard (700 is the earlier ladder's 800 step, which
# measured about 290 Elo under the guarded 900). Above: ever more careful, with the guard keeping no errors.
BELOW = [(500, 900, 1.5, 0.0, (1.0, 1.0, 1.0)),
         (700, 900, 1.0, 0.02, (1.0, 1.0, 1.0))]
ABOVE = [(2500, 2300, 0.35, 0.05, (0.1, 0.02, 0.0)),
         (2700, 2300, 0.15, 0.03, (0.0, 0.0, 0.0)),
         (2900, 2300, 0.05, 0.01, (0.0, 0.0, 0.0))]
MEASURED = (900, 1200, 1500, 1800, 2100, 2300)          # the fitted settings the guarded run played
NEW_STOCKFISH = {500: [1320], 700: [1320], 2500: [1600, 1900, 2200, 2500], 2700: [1600, 1900, 2200, 2500],
                 2900: [1600, 1900, 2200, 2500]}
# Added after the first check (reports/elo/<model>_dial_check) found the stretch behind labels 1700-2200 unevenly
# measured: more positions there, each against the Stockfish levels near its expected strength.
NEW_STOCKFISH |= {1950: [1320, 1600, 1900], 2200: [1320, 1600, 1900], 2400: [1320, 1600, 1900, 2200],
                  2600: [1600, 1900, 2200], 2800: [1600, 1900, 2200, 2500]}
# Games pooled from the first check: its dial labels and the path positions they played at (the dial of 5eb96a8).
CHECK = "dial_check"
CHECK_PATH = {1000: 635, 1500: 1500, 2000: 2569, 2400: 2893}
# A model with no earlier games: every position along the path, each against the Stockfish levels around the laptop
# model's measurement there (reports/elo/laptop_64x6_best_model_calibration) and one stronger.
FRESH_STOCKFISH = {500: [1320], 700: [1320],
                   900: [1320, 1600], 1200: [1320, 1600], 1500: [1320, 1600],
                   **{x: [1320, 1600, 1900] for x in (1800, 1950, 2100, 2200, 2300)},
                   **{x: [1600, 1900, 2200] for x in (2400, 2500, 2600)},
                   **{x: [1600, 1900, 2200, 2500] for x in (2700, 2800, 2900)}}


def build_path(fitted: dict) -> GuardedDial:
    """The strength path as a dial keyed by position: the fitted settings between the extensions."""
    def node(position, imitated, temperature, min_prob, keeps):
        return {"label": position, "input": imitated, "temperature": temperature, "min_prob": min_prob,
                "keep_inaccuracy": keeps[0], "keep_mistake": keeps[1], "keep_blunder": keeps[2]}

    points = [node(*row) for row in BELOW]
    points += [{"label": p["label"], "input": p.get("input", p["label"]), **{k: p[k] for k in KEYS}}
               for p in sorted(fitted["points"], key=lambda p: p["label"])]
    points += [node(*row) for row in ABOVE]
    return GuardedDial({"kind": "guarded", "depth": fitted.get("depth", 10), "min": points[0]["label"],
                        "max": points[-1]["label"], "points": points})


def positions(fresh: bool = False) -> list[int]:
    if fresh:
        return sorted(FRESH_STOCKFISH)
    return sorted({row[0] for row in BELOW} | set(MEASURED) | {row[0] for row in ABOVE} | set(NEW_STOCKFISH))


def on_path(records: list[dict], label_to_path: dict[int, int]) -> list[dict]:
    """Games played at dial labels, renamed to the path positions those labels played at (``bot:2000`` ->
    ``bot:2569``), so they count as measurements of those positions."""
    def key(k: str) -> str:
        kind, value = k.split(":", 1)
        return f"bot:{label_to_path[int(value)]}" if kind == "bot" else k

    out = []
    for r in records:
        a, b = r["pairing"].split(" vs ")
        out.append(r | {"pairing": f"{key(a)} vs {key(b)}", "white_key": key(r["white_key"]),
                        "black_key": key(r["black_key"])})
    return out


def new_pairings(fresh: bool = False) -> list[Pairing]:
    """The games still to play: the new path bots against Stockfish, and every neighbour pair not yet played (with
    ``fresh``, every position and every neighbour pair: nothing was played before)."""
    levels_by_position = FRESH_STOCKFISH if fresh else NEW_STOCKFISH
    out = [Pairing(bot_key(x), stockfish_key(e)) for x, levels in levels_by_position.items() for e in levels]
    path = positions(fresh)
    out += [Pairing(bot_key(a), bot_key(b)) for a, b in zip(path, path[1:])
            if fresh or not (a in MEASURED and b in MEASURED)]
    return out


def path_settings(path: GuardedDial, position: int) -> dict:
    s = path.settings_for(position)
    return {"input": s.input, "temperature": round(s.sampling.temperature, 4), "min_prob": round(s.sampling.min_prob, 4),
            "keep_inaccuracy": round(s.guard.keep_inaccuracy, 4), "keep_mistake": round(s.guard.keep_mistake, 4),
            "keep_blunder": round(s.guard.keep_blunder, 4)}


def calibrated_dial(calibration: DialCalibration, path: GuardedDial, step: int = 50, spacing: int = 100,
                    lowest: int = 800, highest: int = 2400) -> dict:
    """The website's dial: labels every ``spacing`` points over the measured range (within lowest-highest), each
    with the settings of the lowest path position that plays at that strength."""
    low, high = calibration.range(step)
    low, high = max(low, lowest), min(high, highest)
    if high <= low:
        raise ValueError(f"the measured strengths span too little for a dial ({low}-{high})")
    labels = [low] + [x for x in range((low // spacing + 1) * spacing, high, spacing)] + [high]
    points = []
    for label in labels:
        position = calibration.input_for(label)
        points.append({"label": label, "path": position, **path_settings(path, position)})
    return {"source": "game strength along a path (scripts/calibrate_dial.py)", "kind": "guarded",
            "depth": path.depth, "step": step, "anchor": calibration.anchor, "min": low, "max": high, "points": points}


def default_lichess_runs(name: str) -> list[Path]:
    """The model's Lichess strength runs that have their results and the dial they played
    (reports/lichess/<name>_strength, <name>_strength_2, ...)."""
    runs = sorted((ROOT / "reports" / "lichess").glob(f"{name}_strength*"))
    return [r for r in runs if (r / "results.json").is_file() and (r / "dial.json").is_file()]


def lichess_points(run: Path, calibration: DialCalibration) -> list[dict]:
    """One Lichess strength run's measurements: each tested label's path position (from the dial it played, as the
    website interpolates it), its smoothed strength on Stockfish's scale, and its Lichess performance."""
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    tested = json.loads((run / "dial.json").read_text(encoding="utf-8"))["points"]
    if not all("path" in p for p in tested):
        raise ValueError(f"{run / 'dial.json'} is not a dial calibrated along a strength path")
    labels, paths = [p["label"] for p in tested], [p["path"] for p in tested]
    out = []
    for row in results["labels"]:
        position = float(np.interp(row["label"], labels, paths))
        out.append({"run": run.name, "label": row["label"], "path": round(position),
                    "strength": round(calibration.strength_at(position), 1), "games": row["games"],
                    "score": row["score"], "performance": row["performance"], "low": row["low"], "high": row["high"]})
    return out


def lichess_scale(points: Sequence[dict]) -> dict:
    """The straight line from smoothed strength to Lichess performance (each point weighs by its interval)."""
    intercept, slope = fit_line([p["strength"] for p in points], [p["performance"] for p in points],
                                [(p["high"] - p["low"]) / 3.92 for p in points])
    return {"kind": "lichess", "intercept": round(intercept, 2), "slope": round(slope, 5),
            "games": sum(p["games"] for p in points), "runs": sorted({p["run"] for p in points})}


def build_dial(bots: Sequence[dict], fitted: dict, lichess_runs: Sequence[Path] = ()
               ) -> tuple[DialCalibration, GuardedDial, dict, list[dict]]:
    """The calibration (on Lichess's scale where there are Lichess runs), the path, the website's dial and the
    Lichess measurements used."""
    calibration = calibrate(bots, anchor=ANCHOR)
    path = build_path(fitted)
    points = [p for run in lichess_runs for p in lichess_points(Path(run), calibration)]
    if not points:
        return calibration, path, calibrated_dial(calibration, path), []
    scale = lichess_scale(points)
    scaled = calibration.rescaled(scale["intercept"], scale["slope"])
    return scaled, path, calibrated_dial(scaled, path) | {"anchor": None, "scale": scale}, points


def render_calibration(calibration: DialCalibration, path: GuardedDial, dial: dict, setup: dict,
                       lichess: Sequence[dict] = ()) -> str:
    games = (f"{setup['games']} games: {setup['new_games']} new, the rest from `{setup['reused']}`" if setup["reused"]
             else f"{setup['games']} games, all played for this calibration")
    scale = dial.get("scale")
    if scale:
        how = (f"The measurements are made non-decreasing, then put on Lichess's scale by {scale['games']} rated "
               f"Lichess games ({', '.join(scale['runs'])}): label = {scale['intercept']:.0f} + "
               f"{scale['slope']:.3f} x smoothed strength, the weighted straight line through the tested labels' "
               "Lichess performances (below).")
    else:
        how = (f"The fitted {ANCHOR} setting keeps the label {ANCHOR}; every other label is {ANCHOR} plus the "
               "measured Elo difference, after making the measurements non-decreasing.")
    out = ["# The dial calibrated to game strength", "",
           f"The bot along a strength path, measured in games on Stockfish's Elo scale ({games}). {how} "
           "See `report.md` for every pairing.", "",
           "## The path", "",
           "| position | imitates | temperature / min | keeps inaccuracy / mistake / blunder | measured (95%) | "
           "smoothed | label |",
           "|---:|---:|---|---|---:|---:|---:|"]
    for p in calibration.points:
        s = path_settings(path, p.input)
        out.append(f"| {p.input} | {s['input']} | {s['temperature']:g} / {s['min_prob']:g} | "
                   f"{s['keep_inaccuracy']:g} / {s['keep_mistake']:g} / {s['keep_blunder']:g} | "
                   f"{p.measured:.0f} ({p.low:.0f} to {p.high:.0f}) | {p.fitted:.0f} | {p.label:.0f} |")
    if lichess:
        out += ["", "## On Lichess", "",
                "Each tested label played at a path position (the dial of that run); its smoothed strength on "
                "Stockfish's scale against its Lichess performance:", "",
                "| run | label then | path position | smoothed strength | games | score | Lichess performance (95%) "
                "| on the line |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for q in lichess:
            line = scale["intercept"] + scale["slope"] * q["strength"]
            out.append(f"| {q['run']} | {q['label']} | {q['path']} | {q['strength']:.0f} | {q['games']} | "
                       f"{q['score']:.0%} | {q['performance']} ({q['low']} to {q['high']}) | {line:.0f} |")
    out += ["", f"## The dial: {dial['min']}-{dial['max']}", "",
            "| label | path position | imitates | temperature / min | keeps inaccuracy / mistake / blunder |",
            "|---:|---:|---:|---|---|"]
    for p in dial["points"]:
        out.append(f"| {p['label']} | {p['path']} | {p['input']} | {p['temperature']:g} / {p['min_prob']:g} | "
                   f"{p['keep_inaccuracy']:g} / {p['keep_mistake']:g} / {p['keep_blunder']:g} |")
    if scale:
        first = ("- The labels are Lichess ratings from games against Lichess **bots**, whose pool can drift from the "
                 "human one; between and beyond the tested labels they rest on the games against Stockfish (at "
                 f"{setup['stockfish_move_seconds'] * 1000:.0f} ms a move) and the straight line. The tested "
                 "performances are uncertain by 100-200 Elo each, so the line is too.")
    else:
        first = (f"- The labels are Elo differences from the anchor ({ANCHOR}), measured against Stockfish at "
                 f"{setup['stockfish_move_seconds'] * 1000:.0f} ms a move with its UCI_Elo levels taken at face "
                 "value; the anchor itself is an assumption, not a Lichess measurement.")
    out += ["", "## Caveats", "", first,
            "- Off the fitted settings (below 900 and above 2300 on the path) the bot no longer errs as often as "
            "real players of the rating it imitates: below, more often (loose sampling, no guard); above, less often "
            "(the guard keeps no errors). That is how it reaches strengths the imitation alone does not.",
            "- Each measurement has an interval of roughly +-100 Elo (20 games a pairing), so neighbouring labels "
            "are not reliably different; the smoothing never lets a higher label play weaker.", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None)
    parser.add_argument("--fitted", default=None,
                        help="the per-move fitted dial (default: reports/accuracy/<model>/fitted_dial.json)")
    parser.add_argument("--reuse", default=None,
                        help="games already played by the fitted settings (default: reports/elo/<model>_guarded)")
    parser.add_argument("--out", default=None, help="report folder (default: reports/elo/<model>_calibration)")
    parser.add_argument("--dial", default=str(ROOT / "site" / "data" / "dial.json"))
    parser.add_argument("--games", type=int, default=None, help="games per pairing (default: the config's)")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--lichess", nargs="*", default=None,
                        help="Lichess strength runs to put the labels on Lichess's scale (default: "
                             "reports/lichess/<model>_strength if it has results.json and dial.json; none given: "
                             "anchored at 1500)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    e = cfg.elo_validation
    name = model_name(cfg.bot.model)
    fitted_path = Path(args.fitted) if args.fitted else ROOT / "reports" / "accuracy" / cfg.bot.model.parent.name / "fitted_dial.json"
    reuse = Path(args.reuse) if args.reuse else cfg.paths.reports_dir / "elo" / f"{name}_guarded"
    if args.reuse and not (reuse / "games.jsonl").is_file():
        print(f"error: no games in {reuse}", file=sys.stderr)
        return 1
    fresh = not (reuse / "games.jsonl").is_file()       # a model never measured before: every game is new
    out = Path(args.out) if args.out else cfg.paths.reports_dir / "elo" / f"{name}_calibration"
    out.mkdir(parents=True, exist_ok=True)
    path = build_path(json.loads(fitted_path.read_text(encoding="utf-8")))
    log_path = out / "games.jsonl"
    games = args.games or e.games_per_pairing
    start = time.perf_counter()

    if not args.analyze_only:
        from chess_engine.model.inference import load_model
        from chess_engine.review.engine import StockfishAnalyzer
        from chess_engine.stockfish import find_stockfish

        command = str(find_stockfish(cfg.stockfish.path))
        predictor = load_model(cfg.bot.model).predictor()
        judge = GuardJudge(StockfishAnalyzer(command, depth=path.depth, multipv=1, threads=cfg.stockfish.threads,
                                             hash_mb=cfg.stockfish.hash_mb))
        players = {}
        for x in positions(fresh):
            s = path.settings_for(x)
            players[bot_key(x)] = BotAgent(BotPlayer(predictor, s.input, s.sampling, seed=7000 + x,
                                                     guard=s.guard, judge=judge), name=f"bot path {x}")
        for elo in sorted({lvl for levels in NEW_STOCKFISH.values() for lvl in levels}):
            players[stockfish_key(elo)] = StockfishPlayer(command, elo, e.stockfish_move_seconds)
        pairings = new_pairings(fresh)
        if fresh:
            print(f"{name} has no earlier games ({reuse}): calibrating from scratch", flush=True)
        print(f"{len(pairings) * games} games planned, {len(GameLog(log_path).done())} already played; "
              f"logging to {log_path}", flush=True)

        def progress(pairing, index, game) -> None:
            print(f"[{time.perf_counter() - start:6.0f}s] {pairing.key:<24} #{index:<3} {game.result:<7} "
                  f"{game.plies:>3} plies  {game.termination}", flush=True)

        adjudicator = Judge(command, e.judge_nodes)
        try:
            run_matches(pairings, players, adjudicator, log_path, games, e.max_plies, e.adjudicate_cp,
                        e.adjudicate_plies, progress)
        except KeyboardInterrupt:
            print("\nstopped; run the same command again to continue", file=sys.stderr)
            return 130
        finally:
            for player in players.values():
                player.close()
            adjudicator.close()
            judge.close()

    check = reuse.parent / reuse.name.replace("_guarded", f"_{CHECK}")
    reused = [] if fresh else GameLog(reuse / "games.jsonl").records()
    if not fresh:
        reused += on_path(GameLog(check / "games.jsonl").records(), CHECK_PATH)
    new = GameLog(log_path).records()
    if not new:
        print(f"error: no games played yet ({log_path})", file=sys.stderr)
        return 1
    analysis = analyze(reused + new, bootstrap=args.bootstrap, seed=e.seed)
    runs = default_lichess_runs(name) if args.lichess is None else [Path(r) for r in args.lichess]
    calibration, path, dial, lichess = build_dial(analysis["bots"], json.loads(fitted_path.read_text(encoding="utf-8")),
                                                  runs)
    setup = {"model_name": name, "model_path": shown_path(cfg.bot.model), "temperature": None,
             "stockfish_move_seconds": e.stockfish_move_seconds, "judge_nodes": e.judge_nodes,
             "adjudicate_cp": e.adjudicate_cp, "adjudicate_plies": e.adjudicate_plies, "max_plies": e.max_plies,
             "bootstrap": args.bootstrap, "self_play": "path neighbours", "stockfish_version": "19",
             "seconds": None if args.analyze_only else time.perf_counter() - start,
             "path": [{"position": x, **path_settings(path, x)} for x in positions(fresh)],
             "games": len(reused) + len(new), "new_games": len(new),
             "reused": None if fresh else f"{shown_path(reuse)} and {shown_path(check)}",
             "lichess": lichess}
    plot_dial(analysis, out / CHARTS["dial"])
    plot_scores(analysis, out / CHARTS["scores"])
    (out / "results.json").write_text(json.dumps(json_safe({"setup": setup, **analysis,
                                                            "calibration": calibration.to_dict()}), indent=1) + "\n",
                                      encoding="utf-8")
    (out / "report.md").write_text(render_report(analysis, setup), encoding="utf-8")
    (out / "calibration.md").write_text(render_calibration(calibration, path, dial, setup, lichess), encoding="utf-8")
    Path(args.dial).parent.mkdir(parents=True, exist_ok=True)
    Path(args.dial).write_text(json.dumps(dial, indent=1) + "\n", encoding="utf-8")
    for p in calibration.points:
        print(f"path {p.input:>5}: measured {p.measured:6.0f} ({p.low:.0f} to {p.high:.0f}) -> label {p.label:.0f}")
    if lichess:
        print(f"on Lichess's scale: label = {dial['scale']['intercept']:.0f} + {dial['scale']['slope']:.3f} x strength "
              f"({dial['scale']['games']} games)")
    print(f"dial {dial['min']}-{dial['max']} -> {args.dial}; report: {out / 'calibration.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
