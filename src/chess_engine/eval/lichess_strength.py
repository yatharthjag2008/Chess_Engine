"""Measure the dial's strength on Lichess: a BOT account challenges other bots and each label gets a performance.

The games against Stockfish put the dial on Stockfish's scale; these put it on Lichess's. The bot plays rated games
at a few dial labels against established Lichess bots rated near each label (picked from the bots online), and
each label's **performance rating** is the rating at which its results against those opponents' Lichess ratings
are what Elo expects. If the dial is right, a label performs at about its own number.

    records = run_strength_test(client, make_bot, labels=[1000, 1500, 2000, 2400], games=20,
                                out=Path("reports/lichess/model_strength/games.jsonl"), username="mybot")
    analysis = analyze(load_records(path))

The token needs the ``bot:play`` and ``challenge:read`` scopes. Every finished game is appended to the records file
at once, so a run can be stopped and resumed.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from chess_engine.lichess_bot import GameSettings, LichessClient, LichessError, play_game_record

#: Challenge answers that mean "not this bot, try another".
REFUSED = ("declined", "canceled", "offline")
#: Lichess's answer for a bot that has played its 100 games against bots today, with the time it may play again.
BUSY_UNTIL = re.compile(r"please wait until (\S+?) to challenge")


def busy_until(message: str) -> datetime | None:
    """When a bot refused for its daily limit of bot games may be challenged again (None: another refusal)."""
    match = BUSY_UNTIL.search(message)
    if not match:
        return None
    try:
        when = datetime.fromisoformat(match.group(1).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def load_busy(path: Path, now: datetime) -> dict[str, datetime]:
    """Bots still at their daily limit (busy.json next to the games), so a restarted run does not ask them again."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        busy = {name: datetime.fromisoformat(when) for name, when in raw.items()}
    except (ValueError, AttributeError):
        return {}
    return {name: when for name, when in busy.items() if when > now}


def save_busy(path: Path, busy: Mapping[str, datetime]) -> None:
    path.write_text(json.dumps({k: v.isoformat() for k, v in sorted(busy.items())}, indent=1) + "\n",
                    encoding="utf-8")


@dataclass(frozen=True)
class Opponent:
    name: str
    rating: int
    games: int


def bot_rating(bot: Mapping[str, Any], speed: str) -> Opponent | None:
    """An online bot's established rating at ``speed`` (None if it has none or it is provisional)."""
    perf = (bot.get("perfs") or {}).get(speed) or {}
    if not perf.get("rating") or perf.get("prov"):
        return None
    return Opponent(str(bot.get("username") or bot.get("id")), int(perf["rating"]), int(perf.get("games", 0)))


def pick_opponent(bots: Sequence[Mapping[str, Any]], label: int, speed: str, played: Mapping[str, int],
                  skip: set[str], me: str, window: int = 150, min_games: int = 500,
                  rng: random.Random | None = None) -> Opponent | None:
    """A bot rated within ``window`` of ``label`` (else the nearest ones), established (``min_games`` games at this
    speed), not ``me`` or ``skip``; those played least so far first, so the opponents vary."""
    rng = rng or random.Random()
    pool = [o for b in bots if (o := bot_rating(b, speed)) is not None and o.games >= min_games
            and o.name.lower() != me.lower() and o.name.lower() not in skip]
    if not pool:
        return None
    near = [o for o in pool if abs(o.rating - label) <= window]
    if not near:
        near = sorted(pool, key=lambda o: abs(o.rating - label))[:3]
    fewest = min(played.get(o.name.lower(), 0) for o in near)
    return rng.choice([o for o in near if played.get(o.name.lower(), 0) == fewest])


def next_label(labels: Sequence[int], done: Mapping[int, int], games: int) -> int | None:
    """The label with the fewest counted games (the first one on a tie), or None when each has ``games``."""
    left = [label for label in labels if done.get(label, 0) < games]
    return min(left, key=lambda label: done.get(label, 0)) if left else None


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def counted(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The games that count: finished, against a rated opponent."""
    return [r for r in records if r.get("score") is not None and r.get("opponent_rating")]


def run_strength_test(client: LichessClient, make_bot: Callable[[int], Any], labels: Sequence[int], games: int,
                      out: Path, username: str, limit: int = 180, increment: int = 2, rated: bool = True,
                      window: int = 150, min_games: int = 500, wait: float = 60.0, pause: float = 10.0,
                      max_failures: int = 40, log: Callable[[str], None] = print,
                      sleep: Callable[[float], None] = time.sleep, rng: random.Random | None = None,
                      limited_wait: float = 600.0, max_limited: float = 26 * 3600.0,
                      declined_rest: float = 6 * 3600.0, unanswered_rest: float = 3600.0,
                      network_wait: float = 60.0, max_network: int = 360,
                      now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """Challenge bots and play until every label has ``games`` counted games (or too many challenges in a row
    fail); returns the number of games played in this run. Games already in ``out`` count.

    When Lichess limits challenges (HTTP 429: after about 200 challenges in a day, accepted or not; the day is a fixed
    24 hours from the first challenge, so the default wait outlasts it), it waits
    ``limited_wait`` seconds between tries, which do not count as failures, and stops after ``max_limited`` seconds
    of waiting in a row. Every challenge counts towards that limit, so a bot that has played its 100 bot games today
    is not asked again until the time Lichess gives (kept in busy.json next to the games, for a restarted run).
    Likewise a bot that declines is not asked again for ``declined_rest`` seconds, and one that does not answer for
    ``unanswered_rest``: asked again at once, they mostly refuse again, and each refusal spends a challenge.
    A network error (the connection to Lichess dropped) is waited out: it tries again every ``network_wait``
    seconds and stops after ``max_network`` errors in a row; a game it cuts short is not counted."""
    rng = rng or random.Random()
    speed = "blitz" if limit + 40 * increment < 480 else "rapid"
    out.parent.mkdir(parents=True, exist_ok=True)
    records = load_records(out)
    done = Counter(int(r["label"]) for r in counted(records))
    played = Counter(str(r["opponent"]).lower() for r in records)
    skip: set[str] = set()
    busy_path = out.parent / "busy.json"
    busy = load_busy(busy_path, now())
    failures = played_now = 0
    limited = 0.0                                   # seconds waited in a row for Lichess's challenge limit
    network = 0                                     # network errors in a row

    def network_error(exc: OSError) -> bool:
        """Log a dropped connection and wait; False once there have been too many in a row."""
        nonlocal network
        network += 1
        if network >= max_network:
            log(f"stopping: {network} network errors in a row (last: {exc})")
            return False
        log(f"network error ({exc}); trying again in {network_wait / 60:g} minute(s)")
        sleep(network_wait)
        return True

    while (label := next_label(labels, done, games)) is not None:
        if failures >= max_failures:
            log(f"stopping: {failures} challenges in a row were not accepted")
            break
        moment = now()
        resting = {name for name, when in busy.items() if when > moment}
        try:
            bots = client.online_bots()
        except OSError as exc:
            if not network_error(exc):
                break
            continue
        opponent = pick_opponent(bots, label, speed, played, skip | resting, username, window, min_games, rng)
        if opponent is None:
            log("no bot to challenge right now; waiting a minute")
            failures += 1
            skip.clear()
            sleep(60)
            continue
        try:
            challenge = client.challenge(opponent.name, limit, increment, rated)
        except OSError as exc:
            if not network_error(exc):
                break
            continue
        except LichessError as exc:
            if exc.status == 429:
                if limited >= max_limited:
                    log(f"stopping: Lichess has limited challenges for {limited / 3600:.1f} hours")
                    break
                if not limited:
                    log(f"Lichess limits challenges for now (it allows about 200 a day); trying again every "
                        f"{limited_wait / 60:g} minutes")
                limited += limited_wait
                sleep(limited_wait)
            else:
                failures += 1
                skip.add(opponent.name.lower())
                when = busy_until(str(exc))
                if when is not None:
                    busy[opponent.name.lower()] = when
                    save_busy(busy_path, busy)
                    log(f"{opponent.name} has played its bot games for today (free from "
                        f"{when.strftime('%H:%M')} UTC); trying another")
                else:
                    log(f"could not challenge {opponent.name} ({exc})")
            continue
        network = 0
        if limited:
            log(f"Lichess takes challenges again (after {limited / 60:.0f} minutes)")
            limited = 0.0
        status, waited = "created", 0.0
        while status == "created" and waited < wait:
            sleep(2)
            waited += 2
            try:
                status = client.challenge_status(challenge)
            except OSError:
                continue                            # asked again two seconds later; unanswered at the end
            except LichessError as exc:
                if exc.status in (401, 403):
                    raise LichessError("reading a challenge's answer needs a token with the challenge:read scope "
                                       "(as well as bot:play)", exc.status) from exc
                raise
        if status != "accepted":
            if status == "created":
                try:
                    client.cancel_challenge(challenge)
                except (LichessError, OSError):
                    pass
            log(f"{opponent.name} ({opponent.rating}) did not accept ({'no answer' if status == 'created' else status})")
            skip.add(opponent.name.lower())
            rest = unanswered_rest if status == "created" else declined_rest
            busy[opponent.name.lower()] = max(busy.get(opponent.name.lower(), moment),
                                              moment + timedelta(seconds=rest))
            save_busy(busy_path, busy)
            failures += 1
            continue
        failures = 0
        log(f"dial {label}: {opponent.name} ({opponent.rating}) accepted; watch: https://lichess.org/{challenge}")
        try:
            record = play_game_record(client, challenge, username, lambda _rating: make_bot(label),
                                      GameSettings(rating=label), log)
        except (LichessError, OSError) as exc:
            log(f"game {challenge}: stopped ({exc})")
            continue
        row = asdict(record) | {"label": label, "score": record.score,
                                "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        played[opponent.name.lower()] += 1
        played_now += 1
        if record.score is not None and record.opponent_rating:
            done[label] += 1
        log(f"dial {label}: {record.status}, score {record.score} ({done[label]}/{games} for this label)")
        sleep(pause)
    return played_now


# --------------------------------------------------------------------------- analysis


def expected(rating: float, opponents: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + 10.0 ** ((opponents - rating) / 400.0))


def performance(opponents: Sequence[float], scores: Sequence[float]) -> float:
    """The rating whose expected score against ``opponents`` equals the total score, with one virtual draw against
    their average added (so all wins or all losses still give a finite number)."""
    opp = np.append(np.asarray(opponents, dtype=float), np.mean(opponents))
    total = float(np.sum(scores)) + 0.5
    low, high = -1000.0, 5000.0
    for _ in range(60):
        mid = (low + high) / 2
        if expected(mid, opp).sum() < total:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def analyze(records: Sequence[Mapping[str, Any]], bootstrap: int = 500, seed: int = 0) -> dict[str, Any]:
    """Per label: games, score, average opponent, performance and its 95% bootstrap interval; and overall, how
    far performances sit from the labels and how much they rise per 100 dial points."""
    rng = np.random.default_rng(seed)
    games = counted(records)
    rows = []
    for label in sorted({int(r["label"]) for r in games}):
        mine = [r for r in games if int(r["label"]) == label]
        opp = np.array([r["opponent_rating"] for r in mine], dtype=float)
        score = np.array([r["score"] for r in mine], dtype=float)
        perf = performance(opp, score)
        draws = [rng.integers(0, len(mine), len(mine)) for _ in range(bootstrap)]
        spread = [performance(opp[i], score[i]) for i in draws]
        rows.append({"label": label, "games": len(mine), "score": float(score.mean()),
                     "wins": int((score == 1).sum()), "draws": int((score == 0.5).sum()),
                     "losses": int((score == 0).sum()), "opponent_mean": float(opp.mean()),
                     "opponents": len({str(r["opponent"]).lower() for r in mine}),
                     "performance": round(perf), "low": round(float(np.percentile(spread, 2.5))),
                     "high": round(float(np.percentile(spread, 97.5))), "off_by": round(perf - label)})
    result: dict[str, Any] = {"labels": rows, "games": len(games), "uncounted": len(records) - len(games),
                              "endings": dict(Counter(r["status"] for r in games).most_common())}
    if len(rows) >= 2:
        x = np.array([r["label"] for r in rows], dtype=float)
        y = np.array([r["performance"] for r in rows], dtype=float)
        result["per_100"] = round(float(np.polyfit(x, y, 1)[0]) * 100)
        result["mean_off_by"] = round(float(np.mean(y - x)))
    return result


def render_report(analysis: Mapping[str, Any], setup: Mapping[str, Any]) -> str:
    rows = analysis["labels"]
    lines = [f"# The dial on Lichess: {setup.get('model', '')}", "",
             f"Rated {setup.get('clock', '')} games by the BOT account against established Lichess bots rated near "
             "each dial label. A label's **performance** is the rating at which its results against the "
             "opponents' Lichess ratings are what Elo expects; if the dial is right, it is about the label.", ""]
    if not rows:
        return "\n".join(lines + ["No counted games yet.", ""])
    lines += ["| dial | games | +/=/- | score | avg. opponent | opponents | performance | 95% interval | off by |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['label']} | {r['games']} | {r['wins']}/{r['draws']}/{r['losses']} | {r['score']:.0%} | "
              f"{r['opponent_mean']:.0f} | {r['opponents']} | {r['performance']} | {r['low']} to {r['high']} | "
              f"{r['off_by']:+d} |" for r in rows]
    lines.append("")
    if "per_100" in analysis:
        lines += [f"- Performance rises **{analysis['per_100']} Elo per 100 dial points**, and sits on average "
                  f"**{analysis['mean_off_by']:+d}** from the labels.", ""]
    endings = ", ".join(f"{k} {v}" for k, v in analysis["endings"].items())
    lines += [f"- {analysis['games']} counted games" + (f" ({analysis['uncounted']} aborted or unrated opponents "
                                                         "left out)" if analysis["uncounted"] else "")
              + f"; endings: {endings}.", "",
              "## Caveats", "",
              "- The opponents are bots. Lichess rates bots in the same system as people, but bots mostly play "
              "each other, so their pool can drift from the human one (the Maia bots, trained to imitate human "
              "players of 1100, 1500 and 1900, were rated about 1390, 1470 and 1680 in blitz on 2026-12-06). "
              "These numbers are Lichess bot ratings, the closest available scale to Lichess players.",
              "- A performance from 20 games is uncertain by roughly 100-150 Elo; the intervals say how much.",
              "- One virtual draw against the average opponent is added to each label, which pulls a perfect or "
              "zero score to a finite number.", ""]
    setup_line = ", ".join(f"{k} {v}" for k, v in setup.items() if k != "model")
    lines += ["## Setup", "", f"- Model `{setup.get('model', '')}`; {setup_line}.", ""]
    return "\n".join(lines)
