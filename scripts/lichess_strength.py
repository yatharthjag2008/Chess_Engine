"""Measure the dial's strength on Lichess: the BOT account challenges bots rated near each dial label.

The bot plays as on the website (the calibrated dial and the blunder guard). For each label it challenges
established Lichess bots online whose rating is near the label, to rated games (3+2 blitz by default), until each
label has --games counted games; then each label's performance rating says where it really plays on Lichess.

Needs a Lichess BOT account and its API token in LICHESS_BOT_TOKEN, as scripts/lichess_bot.py does, with the
bot:play and challenge:read scopes (challenge:read lets it see whether a challenge was accepted).
Games are appended to <out>/games.jsonl as they finish, so the run can be stopped (Ctrl+C) and continued with the
same command; the report (report.md, results.json) is written at the end, or with --report-only.

Usage:
    python scripts/lichess_strength.py                                  # 1000 1500 2000 2400, 20 games each
    python scripts/lichess_strength.py --labels 1200 1800 --games 30 --clock 5+3
    python scripts/lichess_strength.py --report-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from chess_engine.bot.guard import guard_from_config
from chess_engine.bot.player import BotError, check_rating, make_bot, sampling_from_config
from chess_engine.config import ConfigError, load_config
from chess_engine.eval.evaluate import model_name, shown_path
from chess_engine.eval.lichess_strength import analyze, load_records, render_report, run_strength_test
from chess_engine.lichess_bot import LichessClient, LichessError
from chess_engine.model.inference import ModelFileError, load_model
from chess_engine.training.run_log import json_safe

TOKEN_VARIABLE = "LICHESS_BOT_TOKEN"


def clock(text: str) -> tuple[int, int]:
    """``3+2`` -> (180, 2): minutes + increment seconds."""
    try:
        minutes, increment = text.split("+")
        return round(float(minutes) * 60), int(increment)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a clock is minutes+increment, like 3+2, not {text!r}") from None


def keep_dial(out: Path, dial: Path) -> None:
    """Keep a copy of the dial the games are played with in ``out`` (dial.json): scripts/calibrate_dial.py needs it to
    know where on the strength path each label played. A folder whose games were played with another dial is
    refused, so two dials' games never mix."""
    copy = out / "dial.json"
    current = dial.read_text(encoding="utf-8")
    if copy.is_file():
        if json.loads(copy.read_text(encoding="utf-8")) != json.loads(current):
            raise ValueError(f"{out} holds games played with another dial ({copy}); give a new --out, such as "
                             f"{out.name}_2")
        return
    if (out / "games.jsonl").is_file():
        raise ValueError(f"{out} has games but no copy of the dial they were played with; put it in {copy} "
                         "(git show <commit>:site/data/dial.json) or give a new --out")
    out.mkdir(parents=True, exist_ok=True)
    copy.write_text(current, encoding="utf-8")


def write_report(out: Path, setup: dict, write: Callable[[str], None]) -> dict:
    analysis = analyze(load_records(out / "games.jsonl"))
    (out / "results.json").write_text(json.dumps(json_safe({"setup": setup, **analysis}), indent=2) + "\n",
                                      encoding="utf-8")
    (out / "report.md").write_text(render_report(analysis, setup), encoding="utf-8")
    for row in analysis["labels"]:
        write(f"dial {row['label']:5d}: performance {row['performance']:5d}  ({row['low']} to {row['high']}), "
              f"{row['games']} games, score {row['score']:.0%} against {row['opponent_mean']:.0f} on average")
    write(f"report: {out / 'report.md'}")
    return analysis


def main(argv: list[str] | None = None, write: Callable[[str], None] = print, session=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=int, nargs="+", default=[1000, 1500, 2000, 2400])
    parser.add_argument("--games", type=int, default=20, help="counted games per label")
    parser.add_argument("--clock", type=clock, default=(180, 2), help="minutes+increment (default 3+2)")
    parser.add_argument("--casual", action="store_true", help="casual games instead of rated ones")
    parser.add_argument("--window", type=int, default=150, help="opponents rated within this of the label")
    parser.add_argument("--min-games", type=int, default=500, help="opponents with at least this many games")
    parser.add_argument("--out", default=None, help="output directory (default: reports/lichess/<model>_strength)")
    parser.add_argument("--report-only", action="store_true", help="only write the report from the games so far")
    parser.add_argument("--model", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        model_path = Path(args.model) if args.model else cfg.bot.model
        out = Path(args.out) if args.out else cfg.paths.reports_dir / "lichess" / f"{model_name(model_path)}_strength"
        limit, increment = args.clock
        setup = {"model": shown_path(model_path), "clock": f"{limit / 60:g}+{increment}",
                 "rated": not args.casual, "labels": args.labels, "games per label": args.games,
                 "opponents within": args.window, "dial": shown_path(cfg.bot.guard_dial)}
        if args.report_only:
            write_report(out, setup, write)
            return 0
        token = os.environ.get(TOKEN_VARIABLE, "").strip()
        if not token:
            print(f"error: set {TOKEN_VARIABLE} to the API token of a Lichess BOT account "
                  "(bot:play and challenge:read scopes)",
                  file=sys.stderr)
            return 1
        for label in args.labels:
            check_rating(label)
        keep_dial(out, Path(cfg.bot.guard_dial))
        predictor = load_model(model_path).predictor()
        client = LichessClient(token, session=session)
        account = client.account()
        if account.get("title") != "BOT":
            raise LichessError(f"{account.get('username', account.get('id'))} is not a BOT account "
                               "(upgrade it first; see scripts/lichess_bot.py)")
        guard = guard_from_config(cfg.model_copy(update={"bot": cfg.bot.model_copy(update={"guard": True})}),
                                  log=write)
        if guard is None:
            raise ValueError("the strength test plays as the website does, with the blunder guard; it needs "
                             "Stockfish and the dial file")
        sampling = sampling_from_config(cfg.bot)
        write(f"Playing as {account.get('username', account['id'])}: dial {', '.join(map(str, args.labels))}, "
              f"{args.games} counted games each, {setup['clock']} {'rated' if not args.casual else 'casual'}. "
              "Ctrl+C to stop (finished games are kept).")
        try:
            run_strength_test(client, lambda rating: make_bot(predictor, rating, sampling, guard), args.labels,
                              args.games, out / "games.jsonl", account["id"], limit, increment, not args.casual,
                              args.window, args.min_games, log=write)
        except KeyboardInterrupt:
            write("Stopped.")
        finally:
            guard.close()
        write_report(out, setup, write)
    except (ConfigError, ModelFileError, BotError, LichessError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
