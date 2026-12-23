"""Adding up the website's GoatCounter counts (scripts/site_stats.py), against a fake API."""

import importlib.util
import io
import json
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "site_stats_script", Path(__file__).resolve().parents[1] / "scripts" / "site_stats.py")
site_stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site_stats)

HITS = [
    {"path_id": 1, "path": "/", "event": False, "count": 40},
    {"path_id": 2, "path": "/review.html", "event": False, "count": 10},
    {"path_id": 3, "path": "visitor/new", "event": True, "count": 12},
    {"path_id": 4, "path": "game-start/1500/5min", "event": True, "count": 7},
    {"path_id": 5, "path": "game-start/1500/untimed/from-position", "event": True, "count": 2},
    {"path_id": 6, "path": "game-start/1200/5min/live", "event": True, "count": 3},
    {"path_id": 7, "path": "game-end/win", "event": True, "count": 4},
    {"path_id": 8, "path": "game-end/loss", "event": True, "count": 5},
    {"path_id": 9, "path": "hint/nudge", "event": True, "count": 6},
]
NEWER = [
    {"path_id": 10, "path": "game-end/win/1200", "event": True, "count": 3},
    {"path_id": 11, "path": "game-end/loss/1200/live", "event": True, "count": 1},
    {"path_id": 12, "path": "game-end/draw/1800", "event": True, "count": 2},
    {"path_id": 13, "path": "game-end/loss/1800", "event": True, "count": 2},
]


def test_players_scores_by_strength():
    stats = site_stats.summarise(HITS + NEWER)
    assert stats["results"] == {"win": 7, "loss": 8, "draw": 2}, "old and new paths both count"
    assert stats["players_by_strength"] == {"1200": {"win": 3, "loss": 1}, "1800": {"draw": 2, "loss": 2}}
    text = site_stats.render(stats, datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 8, tzinfo=timezone.utc))
    assert "   1200:    4 games, won 3, drew 0, lost 1: 75%" in text
    assert "   1800:    4 games, won 0, drew 2, lost 2: 25%" in text


ABANDONED = [
    {"path_id": 14, "path": "game-abandoned/behind/1200", "event": True, "count": 4},
    {"path_id": 15, "path": "game-abandoned/level/1200/live", "event": True, "count": 1},
    {"path_id": 16, "path": "game-abandoned/unplayed/1800", "event": True, "count": 3},
    {"path_id": 17, "path": "game-abandoned/ahead/900", "event": True, "count": 1},
]


def test_games_given_up_are_counted_and_shown_beside_each_strengths_score():
    stats = site_stats.summarise(HITS + NEWER + ABANDONED)
    assert stats["games_abandoned"] == 9
    assert stats["abandoned"] == {"behind": 4, "level": 1, "unplayed": 3, "ahead": 1}
    assert stats["games_finished"] == 17, "given-up games are not finished ones"
    assert stats["players_by_strength"]["1200"] == {"win": 3, "loss": 1, "abandoned_behind": 4, "abandoned_level": 1}
    text = site_stats.render(stats, datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 8, tzinfo=timezone.utc))
    assert "Games given up        9   (for a new game: ahead 1, behind 4, level 1, unplayed 3)" in text
    assert "   1200:    4 games, won 3, drew 0, lost 1: 75%; given up 5 (4 behind), counting those as losses 38%" in text
    assert "   1800:    4 games, won 0, drew 2, lost 2: 25%; given up 3 (0 behind)" in text
    assert "    900:    0 games, won 0, drew 0, lost 0: -; given up 1 (0 behind)" in text


RATED = [
    {"path_id": 20, "path": "rated/lichess/1400/win/1200", "event": True, "count": 3},
    {"path_id": 21, "path": "rated/lichess/1600/loss/1200", "event": True, "count": 1},
    {"path_id": 22, "path": "rated/lichess/1200/gave-up-behind/1200/live", "event": True, "count": 1},
    {"path_id": 23, "path": "rated/lichess/1400/gave-up-level/1200", "event": True, "count": 2},
    {"path_id": 24, "path": "rated/chesscom/1000/draw/1200", "event": True, "count": 2},
    {"path_id": 25, "path": "rated/fide/1800/gave-up-ahead/1500", "event": True, "count": 1},
]


def test_performance_from_rated_games():
    perf = site_stats.performance([(1400, "win", 1), (1400, "loss", 1)])
    assert perf == {"games": 2, "average": 1400, "score": 0.5, "bot_performance": 1400}
    strong = site_stats.performance([(1400, "win", 3), (1400, "loss", 1)])
    assert strong["score"] == 0.75 and strong["bot_performance"] < 1400, "players scored well: the bot played weaker"
    assert site_stats.performance([(1400, "win", 9)])["bot_performance"] == 888, "9.5 of 10 with the virtual draw: finite"
    assert site_stats.performance([(1400, "gave-up-level", 2)]) is None, "given up level: not a result"


def test_results_with_the_players_rating_by_strength_and_site():
    stats = site_stats.summarise(HITS + RATED)
    lichess = stats["with_rating"]["1200"]["lichess"]
    assert lichess["games"] == 5, "3 wins, 1 loss, 1 given up behind (given up level is left out)"
    assert lichess["average"] == round((1400 * 3 + 1600 + 1200) / 5) and lichess["score"] == 0.6
    assert stats["with_rating"]["1200"]["chesscom"]["score"] == 0.5
    assert stats["with_rating"]["1500"] == {}, "only a game given up ahead"
    text = site_stats.render(stats, datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 8, tzinfo=timezone.utc))
    assert ("   1200: Chess.com 2 games, players about 1000, scored 50%: the bot played like about 1000; "
            f"Lichess 5 games, players about 1400, scored 60%: the bot played like about {lichess['bot_performance']}") in text
    assert "   1500:" not in text.split("gave their rating")[1]


def test_summarise_counts_visits_users_and_games():
    stats = site_stats.summarise(HITS)
    assert stats["visits"] == 50
    assert stats["unique_users"] == 12
    assert stats["games_started"] == 12
    assert stats["games_finished"] == 9
    assert stats["results"] == {"win": 4, "loss": 5}
    assert stats["by_strength"] == {"1500": 9, "1200": 3}
    assert stats["by_clock"] == {"5min": 10, "untimed": 2}
    text = site_stats.render(stats, datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 8, tzinfo=timezone.utc))
    assert "Unique users         12" in text and "Games started        12" in text


def test_summarise_with_no_counts_yet():
    stats = site_stats.summarise([])
    assert (stats["visits"], stats["unique_users"], stats["games_started"]) == (0, 0, 0)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_pages_through_every_path_and_sends_the_key(monkeypatch):
    monkeypatch.setattr(site_stats.time, "sleep", lambda s: None)
    requests = []

    def opener(request):
        requests.append(request)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(request.full_url).query)
        excluded = query.get("exclude_paths", [""])[0]
        page = HITS[:5] if not excluded else HITS[5:]
        return FakeResponse(json.dumps({"hits": page, "more": not excluded}).encode())

    start, end = datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 8, 13, 30, tzinfo=timezone.utc)
    hits = site_stats.fetch_hits("secret", start, end, opener=opener)
    assert [hit["path_id"] for hit in hits] == list(range(1, 10))
    assert len(requests) == 2
    assert requests[0].get_header("Authorization") == "Bearer secret"
    assert "end=2026-12-08T13%3A00%3A00Z" in requests[0].full_url   # rounded to the hour, as the API asks
    assert "exclude_paths=1%2C2%2C3%2C4%2C5" in requests[1].full_url


def test_fetch_stops_if_the_server_ignores_paging(monkeypatch):
    monkeypatch.setattr(site_stats.time, "sleep", lambda s: None)
    calls = []

    def opener(request):
        calls.append(request)
        return FakeResponse(json.dumps({"hits": HITS[:2], "more": True}).encode())

    hits = site_stats.fetch_hits("k", datetime(2026, 12, 1, tzinfo=timezone.utc),
                                 datetime(2026, 12, 2, tzinfo=timezone.utc), opener=opener)
    assert len(hits) == 2 and len(calls) == 2


def test_main_without_a_key_explains(monkeypatch, capsys):
    monkeypatch.delenv("GOATCOUNTER_TOKEN", raising=False)
    assert site_stats.main([]) == 2
    assert "GOATCOUNTER_TOKEN" in capsys.readouterr().err
