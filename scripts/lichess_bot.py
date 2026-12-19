"""Run the human-like bot on a Lichess BOT account (step 20, optional).

You need a Lichess account upgraded to a BOT account (an account that has never played a game; see
https://lichess.org/api#tag/Bot/operation/botAccountUpgrade) and an API token with the ``bot:play`` scope.
Put the token in the environment, never on the command line:

    set LICHESS_BOT_TOKEN=lip_...            (Windows)      export LICHESS_BOT_TOKEN=lip_...   (macOS / Linux)

Usage:
    python scripts/lichess_bot.py --rating 1500                     # always plays like a 1500
    python scripts/lichess_bot.py --match-opponent --offset -100    # 100 below each opponent's rating
    python scripts/lichess_bot.py --style some-player --casual-only

It accepts standard chess challenges at the chosen speeds (one game at a time) and plays until you stop it
(Ctrl+C). Lichess's bot rules apply: no playing on behalf of a human, and the BOT title is shown to opponents.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from chess_engine.bot.guard import guard_from_config
from chess_engine.bot.player import BotError, check_rating, make_bot, sampling_from_config
from chess_engine.bot.sampling import SamplingSettings
from chess_engine.config import ConfigError, load_config
from chess_engine.lichess_bot import ChallengePolicy, GameSettings, LichessClient, LichessError, run_bot
from chess_engine.model.inference import ModelFileError, load_model
from chess_engine.style.build import library_for
from chess_engine.style.predictor import StylePredictor
from chess_engine.style.store import StyleError, blend_weight

TOKEN_VARIABLE = "LICHESS_BOT_TOKEN"


def main(argv: list[str] | None = None, write: Callable[[str], None] = print, session=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rating", type=int, default=1500, help="the bot's rating (unless --match-opponent)")
    parser.add_argument("--match-opponent", action="store_true", help="play at each opponent's rating")
    parser.add_argument("--offset", type=int, default=0, help="with --match-opponent: points above (+) or below (-)")
    parser.add_argument("--speeds", nargs="+", default=["blitz", "rapid", "classical"],
                        choices=["ultraBullet", "bullet", "blitz", "rapid", "classical", "correspondence"])
    rated = parser.add_mutually_exclusive_group()
    rated.add_argument("--casual-only", action="store_true")
    rated.add_argument("--rated-only", action="store_true")
    parser.add_argument("--style", default=None, help="play in a trained style or ghost")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--no-guard", action="store_true",
                        help="play without the blunder guard (bot.guard in the config; needs Stockfish)")
    parser.add_argument("--max-games", type=int, default=None, help="stop after this many games")
    parser.add_argument("--record", default=None,
                        help="append each finished game to this JSON-lines file (opponent, ratings, result)")
    parser.add_argument("--only-accepted", action="store_true",
                        help="play only games from challenges this run accepts (another program, such as "
                             "scripts/lichess_strength.py, plays the account's other games)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    token = os.environ.get(TOKEN_VARIABLE, "").strip()
    if not token:
        print(f"error: set {TOKEN_VARIABLE} to a Lichess API token with the bot:play scope", file=sys.stderr)
        return 1
    try:
        cfg = load_config(args.config)
        check_rating(args.rating)
        predictor = load_model(args.model or cfg.bot.model).predictor()
        if args.style:
            adapter, info = library_for(cfg).load(args.style, predictor.model)
            predictor = StylePredictor(predictor, adapter, blend_weight(info.games, cfg.style), info)
        base = sampling_from_config(cfg.bot)
        sampling = SamplingSettings(args.temperature if args.temperature is not None else base.temperature,
                                    base.top_k, base.top_p, base.min_prob)
        client = LichessClient(token, session=session)
        account = client.account()
        if account.get("title") != "BOT":
            raise LichessError(f"{account.get('username', account.get('id'))} is not a BOT account "
                               "(upgrade it first; see this script's help)")
        policy = ChallengePolicy(speeds=args.speeds, rated=not args.casual_only, casual=not args.rated_only)
        guard = None if args.no_guard else guard_from_config(cfg, log=write)
        # With the guard, ratings come from the measured dial: keep matched ratings within the strengths it plays.
        limits = {"min_rating": guard.dial.min, "max_rating": guard.dial.max} if guard is not None else {}
        settings = GameSettings(rating=args.rating, match_opponent=args.match_opponent, offset=args.offset, **limits)
        write(f"Playing as {account.get('username', account['id'])}: "
              + (f"each opponent's rating {args.offset:+d}" if args.match_opponent else f"rated {args.rating}")
              + (f" (within {guard.dial.min}-{guard.dial.max}, the measured dial)" if limits and args.match_opponent
                 else "")
              + (f", in the style of {predictor.info.player}" if args.style else "")
              + f"; accepting {', '.join(args.speeds)}. Ctrl+C to stop.")
        if guard is not None:
            write("With the blunder guard: it plays at the measured strength of its rating.")
        try:
            played = run_bot(client, lambda rating: make_bot(predictor, rating, sampling, guard,
                                                             explicit_sampling=args.temperature is not None),
                             policy, settings, username=account["id"], max_games=args.max_games, log=write,
                             only_accepted=args.only_accepted, record=Path(args.record) if args.record else None,
                             reconnect_wait=30.0)
        finally:
            if guard is not None:
                guard.close()
    except KeyboardInterrupt:
        write("Stopped.")
        return 0
    except (ConfigError, ModelFileError, BotError, StyleError, LichessError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write(f"Done: {played} game{'s' if played != 1 else ''} played.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
