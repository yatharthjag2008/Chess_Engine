"""How the website is used: visits, unique users and games played, read from GoatCounter's API.

The site counts with GoatCounter (site/js/analytics.js). This script adds those counts up for a period:
  - visits: page loads, as GoatCounter counts them (a page reloaded within 8 hours by the same visitor counts once);
  - unique users: browsers that opened the site for the first time ("visitor/new"), counted since 2026-12-11;
  - games started and finished ("game-start/...", "game-end/win|loss|draw[/<strength>]"), by strength and clock;
  - from 2026-12-19, how players score at each strength (their wins, draws and losses against the bot there): the
    dial's numbers come from games against Lichess bots, and these are games against people;
  - from 2026-12-23, games given up for a new one ("game-abandoned/<unplayed|level|ahead|behind>/<strength>"): a
    losing game is the likeliest to be given up, so each strength's score is also shown with the games given up
    while behind counted as losses;
  - from 2026-12-23, results with the player's own rating, if they gave it ("rated/<site>/<rating to 100>/<outcome>/
    <strength>"): per strength and rating site, the players' average rating, their score and the rating the bot
    performed at against them (the average plus the Elo difference the score implies, with one virtual draw).
    Ratings from different sites are on different scales, so each site is shown on its own.
Before 2026-12-11 a game was counted only once per visitor every 8 hours, so older game counts are too low.

Needs a GoatCounter API key in GOATCOUNTER_TOKEN: on goatcounter.com, your user name (top right) -> API ->
New API key, with permission to read statistics.

Usage:
    python scripts/site_stats.py                     # the last 30 days
    python scripts/site_stats.py --days 7
    python scripts/site_stats.py --since 2026-12-05  # since the site started counting
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone

SITE = "https://yatharthjaggi.goatcounter.com"
VISITOR_NEW = "visitor/new"
SITE_NAMES = {"lichess": "Lichess", "chesscom": "Chess.com", "fide": "FIDE/national"}
POINTS = {"win": 1.0, "draw": 0.5, "loss": 0.0, "gave-up-behind": 0.0}   # given up level or ahead: not counted


def performance(games: list[tuple[int, str, int]]) -> dict | None:
    """From (player rating, outcome, count): the players' average rating, their score and the bot's performance
    against them (average rating minus the Elo difference their score implies; one virtual draw against the average
    keeps 0% and 100% finite). None without a counted game."""
    counted = [(rating, POINTS[outcome], n) for rating, outcome, n in games if outcome in POINTS]
    total = sum(n for _, _, n in counted)
    if not total:
        return None
    average = sum(rating * n for rating, _, n in counted) / total
    points = sum(p * n for _, p, n in counted)
    score = (points + 0.5) / (total + 1)
    return {"games": total, "average": round(average), "score": round(points / total, 3),
            "bot_performance": round(average - 400 * math.log10(score / (1 - score)))}


def fetch_hits(token: str, start: datetime, end: datetime, site: str = SITE, opener=urllib.request.urlopen) -> list[dict]:
    """Every path's count for the period, paging through /api/v0/stats/hits (100 paths a page)."""
    hits: list[dict] = []
    seen: set[int] = set()
    while True:
        query = {"start": start.strftime("%Y-%m-%dT%H:00:00Z"), "end": end.strftime("%Y-%m-%dT%H:00:00Z"),
                 "limit": 100}
        if seen:
            query["exclude_paths"] = ",".join(str(i) for i in sorted(seen))
        request = urllib.request.Request(f"{site}/api/v0/stats/hits?{urllib.parse.urlencode(query)}",
                                         headers={"Authorization": f"Bearer {token}",
                                                  "Content-Type": "application/json"})
        with opener(request) as response:
            page = json.load(response)
        fresh = [hit for hit in page.get("hits") or [] if hit.get("path_id") not in seen]
        hits.extend(fresh)
        seen.update(hit.get("path_id") for hit in fresh)
        if not page.get("more") or not fresh:            # done, or the server ignored the paging: stop either way
            return hits
        time.sleep(0.3)                                  # GoatCounter allows 4 requests a second


def summarise(hits: list[dict]) -> dict:
    """Visits, unique users and games from GoatCounter's per-path counts."""
    visits = sum(hit["count"] for hit in hits if not hit.get("event"))
    events = Counter()
    for hit in hits:
        if hit.get("event"):
            events[hit["path"].strip("/")] += hit["count"]
    started = {path: n for path, n in events.items() if path.startswith("game-start/")}
    finished, abandoned = Counter(), Counter()
    scores: dict[str, Counter] = {}
    rated: dict[str, dict[str, list]] = {}
    for path, n in events.items():
        parts = path.split("/")
        if parts[0] == "rated" and len(parts) > 4 and parts[2].isdigit() and parts[4].isdigit():
            # rated/<site>/<player rating>/<outcome>/<strength>[/<adaptive>]
            rated.setdefault(parts[4], {}).setdefault(parts[1], []).append((int(parts[2]), parts[3], n))
        if parts[0] == "game-end":                       # game-end/<result>[/<strength>][/<adaptive>]
            finished[parts[1]] += n
            if len(parts) > 2 and parts[2].isdigit():
                scores.setdefault(parts[2], Counter())[parts[1]] += n
        elif parts[0] == "game-abandoned" and len(parts) > 2:   # game-abandoned/<state>/<strength>[/<adaptive>]
            abandoned[parts[1]] += n
            if parts[2].isdigit():
                scores.setdefault(parts[2], Counter())[f"abandoned_{parts[1]}"] += n
    by_strength, by_clock = Counter(), Counter()
    for path, n in started.items():
        parts = path.split("/")                          # game-start/<rating>/<clock>[/from-position][/<adaptive>]
        if len(parts) > 2:
            by_strength[parts[1]] += n
            by_clock[parts[2]] += n
    return {"visits": visits, "unique_users": events[VISITOR_NEW],
            "games_started": sum(started.values()), "games_finished": sum(finished.values()),
            "results": dict(finished), "games_abandoned": sum(abandoned.values()), "abandoned": dict(abandoned),
            "by_strength": dict(by_strength), "by_clock": dict(by_clock),
            "players_by_strength": {k: dict(v) for k, v in sorted(scores.items(), key=lambda kv: int(kv[0]))},
            "with_rating": {strength: {site: perf for site, games in sorted(sites.items())
                                       if (perf := performance(games))}
                            for strength, sites in sorted(rated.items(), key=lambda kv: int(kv[0]))},
            "pages": {hit["path"]: hit["count"] for hit in hits if not hit.get("event")}}


def render(stats: dict, start: datetime, end: datetime) -> str:
    lines = [f"Website usage, {start:%Y-%m-%d} to {end:%Y-%m-%d}",
             f"  Visits          {stats['visits']:>7,}",
             f"  Unique users    {stats['unique_users']:>7,}   (new browsers; counted since 2026-12-11)",
             f"  Games started   {stats['games_started']:>7,}",
             f"  Games finished  {stats['games_finished']:>7,}"
             + (f"   ({', '.join(f'{k} {v}' for k, v in sorted(stats['results'].items()))})"
                if stats["results"] else "")]
    if stats.get("games_abandoned"):
        lines.append(f"  Games given up  {stats['games_abandoned']:>7,}   (for a new game: "
                     + ", ".join(f"{k} {v}" for k, v in sorted(stats["abandoned"].items())) + ")")
    for title, counts, key in [("Games by strength", stats["by_strength"], lambda kv: int(kv[0]) if kv[0].isdigit() else 0),
                               ("Games by clock", stats["by_clock"], lambda kv: -kv[1]),
                               ("Visits by page", stats["pages"], lambda kv: -kv[1])]:
        if counts:
            lines.append(f"{title}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=key)))
    rows = stats.get("players_by_strength") or {}
    if rows:
        lines.append("Players' results by the bot's strength (their score; 50% means the strength matches theirs):")
        for strength, r in rows.items():
            win, draw, loss = r.get("win", 0), r.get("draw", 0), r.get("loss", 0)
            games = win + draw + loss
            line = (f"  {strength:>5}: {games:>4} games, won {win}, drew {draw}, lost {loss}: "
                    + (f"{(win + 0.5 * draw) / games:.0%}" if games else "-"))
            gave_up = sum(n for k, n in r.items() if k.startswith("abandoned_"))
            behind = r.get("abandoned_behind", 0)
            if gave_up:
                line += f"; given up {gave_up} ({behind} behind)"
                if behind:
                    line += f", counting those as losses {(win + 0.5 * draw) / (games + behind):.0%}"
            lines.append(line)
    with_rating = {k: v for k, v in (stats.get("with_rating") or {}).items() if v}
    if with_rating:
        lines.append("Against players who gave their rating (each site's ratings on its own scale; given up while "
                     "behind = a loss):")
        for strength, sites in with_rating.items():
            lines.append(f"  {strength:>5}: " + "; ".join(
                f"{SITE_NAMES.get(site, site)} {p['games']} games, players about {p['average']}, scored "
                f"{p['score']:.0%}: the bot played like about {p['bot_performance']}" for site, p in sites.items()))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=30, help="the last N days (default 30)")
    parser.add_argument("--since", help="start date, YYYY-MM-DD (instead of --days)")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    token = os.environ.get("GOATCOUNTER_TOKEN")
    if not token:
        print("Set GOATCOUNTER_TOKEN to a GoatCounter API key (your user name -> API -> New API key).", file=sys.stderr)
        return 2
    end = datetime.now(timezone.utc) + timedelta(hours=1)
    start = (datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc) if args.since
             else end - timedelta(days=args.days))
    try:
        hits = fetch_hits(token, start, end)
    except urllib.error.HTTPError as err:
        reason = {401: "the API key is wrong", 403: "the API key may not read statistics"}.get(err.code, err.reason)
        print(f"GoatCounter refused: HTTP {err.code} ({reason}).", file=sys.stderr)
        return 1
    stats = summarise(hits)
    print(json.dumps(stats, indent=2) if args.json else render(stats, start, end))
    return 0


if __name__ == "__main__":
    sys.exit(main())
