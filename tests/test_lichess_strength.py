"""Measuring the dial on Lichess (chess_engine.eval.lichess_strength), against a fake Lichess."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from chess_engine.eval.lichess_strength import (analyze, next_label, performance, pick_opponent, render_report,
                                                run_strength_test)
from chess_engine.lichess_bot import GameRecord, LichessClient, play_game_record
from lichess_fake import FakeLichess, FakeResponse

TOKEN = "lip_secret_token"


def _bot(name: str, rating: int, games: int = 5000, prov: bool = False) -> dict:
    return {"id": name.lower(), "username": name, "perfs": {"blitz": {"rating": rating, "games": games, "prov": prov}}}


def test_pick_opponent_prefers_established_bots_near_the_label_and_varies_them() -> None:
    bots = [_bot("Near", 1520), _bot("Also", 1450), _bot("New", 1500, games=10), _bot("Prov", 1500, prov=True),
            _bot("Me", 1500), _bot("Far", 2600), {"id": "x", "username": "NoBlitz", "perfs": {}}]
    rng = random.Random(0)
    picks = {pick_opponent(bots, 1500, "blitz", {}, set(), "me", rng=rng).name for _ in range(40)}
    assert picks == {"Near", "Also"}
    assert pick_opponent(bots, 1500, "blitz", {"near": 2}, set(), "me").name == "Also", "the least played first"
    assert pick_opponent(bots, 1500, "blitz", {}, {"near", "also"}, "me").name == "Far", "else the nearest"
    assert pick_opponent(bots[2:5], 1500, "blitz", {}, set(), "me") is None


def test_labels_take_turns() -> None:
    assert next_label([1000, 1500], {}, 2) == 1000
    assert next_label([1000, 1500], {1000: 1}, 2) == 1500
    assert next_label([1000, 1500], {1000: 2, 1500: 2}, 2) is None


def test_performance() -> None:
    assert performance([1500] * 4, [1, 0, 1, 0]) == pytest.approx(1500, abs=0.5)
    assert performance([1500] * 4, [1, 1, 1, 0]) == pytest.approx(1500 + 400 * np.log10(3.5 / 1.5), abs=0.5),         "3 of 4 plus a virtual draw: 3.5 of 5"
    best = performance([1500] * 10, [1] * 10)
    assert 1800 < best < 2500, "a perfect score stays finite (one virtual draw)"
    assert performance([1500] * 10, [0] * 10) == pytest.approx(3000 - best, abs=0.5)


def _records() -> list[dict]:
    rows = []
    for label, scores in ((1000, [0, 0.5, 1, 0]), (2000, [1, 1, 0, 0.5])):
        rows += [{"label": label, "opponent": f"bot{i}", "opponent_rating": label, "score": s, "status": "mate"}
                 for i, s in enumerate(scores)]
    rows.append({"label": 1000, "opponent": "gone", "opponent_rating": 1000, "score": None, "status": "aborted"})
    return rows


def test_analysis_and_report() -> None:
    result = analyze(_records(), bootstrap=50)
    low, high = result["labels"]
    assert (low["label"], low["games"], low["wins"], low["draws"], low["losses"]) == (1000, 4, 1, 1, 2)
    assert low["performance"] < 1000 < high["performance"] and low["low"] <= low["performance"] <= low["high"]
    assert result["games"] == 8 and result["uncounted"] == 1 and result["per_100"] > 100
    text = render_report(result, {"model": "m.pt", "clock": "3+2"})
    assert "| 1000 | 4 | 1/1/2 | 38% |" in text and "1 aborted" in text and "Elo per 100 dial points" in text
    assert "No counted games yet" in render_report(analyze([]), {})


def _game_stream(game_id: str, bot_white: bool, winner: str | None, status: str = "mate") -> list[dict]:
    me = {"id": "humanbot", "name": "HumanBot", "rating": 1500}
    them = {"id": "near", "name": "Near", "rating": 1520}
    full = {"type": "gameFull", "id": game_id, "initialFen": "startpos", "rated": True, "speed": "blitz",
            "white": me if bot_white else them, "black": them if bot_white else me,
            "clock": {"initial": 180000, "increment": 2000},
            "state": {"type": "gameState", "moves": "", "wtime": 180000, "btime": 180000, "status": "started"}}
    end = {"type": "gameState", "moves": "", "status": status} | ({"winner": winner} if winner else {})
    return [full, end]


class _Bot:
    def __init__(self, rating: int) -> None:
        self.rating = rating


def test_a_game_record_says_who_won() -> None:
    fake = FakeLichess({"/api/bot/game/stream/g1": FakeResponse(lines=_game_stream("g1", False, "black"))})
    record = play_game_record(LichessClient(TOKEN, session=fake), "g1", "humanbot", _Bot)
    assert (record.color, record.opponent, record.opponent_rating, record.winner) == ("black", "Near", 1520, "black")
    assert record.score == 1.0 and record.rated and record.speed == "blitz"
    assert GameRecord("g", "white", 1500, "x", 1500, False, True, "blitz", "draw", None).score == 0.5
    assert GameRecord("g", "white", 1500, "x", 1500, False, True, "blitz", "aborted", None).score is None


def test_run_challenges_bots_and_records_games(tmp_path) -> None:
    fake = FakeLichess({
        "/api/bot/online?nb=200": FakeResponse(lines=[_bot("Near", 1700), _bot("Shy", 1480)]),  # Shy first
        "/api/challenge/c-shy/show": FakeResponse(body={"status": "declined"}),
        "/api/challenge/g1/show": FakeResponse(body={"status": "accepted"}),
        "/api/bot/game/stream/g1": FakeResponse(lines=_game_stream("g1", False, "white", "resign")),
    })
    fake.fail_posts["/api/challenge/Shy"] = FakeResponse(200, {"id": "c-shy"})
    fake.fail_posts["/api/challenge/Near"] = FakeResponse(200, {"challenge": {"id": "g1"}})
    out = tmp_path / "games.jsonl"
    made: list[int] = []
    logs: list[str] = []
    played = run_strength_test(LichessClient(TOKEN, session=fake), lambda r: made.append(r) or _Bot(r), [1500], 1,
                               out, "humanbot", log=logs.append, sleep=lambda _: None, rng=random.Random(3))
    assert played == 1 and made == [1500]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["label"] == 1500 and rows[0]["score"] == 0.0 and rows[0]["opponent"] == "Near"
    posted = dict(fake.posts)
    assert posted["/api/challenge/Near"] == {"rated": "true", "clock.limit": "180", "clock.increment": "2",
                                             "color": "random", "variant": "standard"}
    assert run_strength_test(LichessClient(TOKEN, session=fake), _Bot, [1500], 1, out, "humanbot",
                             log=logs.append, sleep=lambda _: None) == 0, "games already played count"
    from chess_engine.eval.lichess_strength import load_busy

    resting = load_busy(tmp_path / "busy.json", datetime.now(timezone.utc))
    assert set(resting) == {"shy"}, "a bot that declined is left alone for a while"
    assert resting["shy"] > datetime.now(timezone.utc) + timedelta(hours=5)


def test_run_gives_up_when_nobody_accepts(tmp_path) -> None:
    fake = FakeLichess({"/api/bot/online?nb=200": FakeResponse(lines=[_bot("Busy", 1500)]),
                        "/api/challenge/c1/show": FakeResponse(body={"status": "created"})})
    fake.fail_posts["/api/challenge/Busy"] = FakeResponse(200, {"id": "c1"})
    logs: list[str] = []
    assert run_strength_test(LichessClient(TOKEN, session=fake), _Bot, [1500], 1, tmp_path / "g.jsonl", "humanbot",
                             wait=4, max_failures=3, log=logs.append, sleep=lambda _: None) == 0
    assert ("/api/challenge/c1/cancel", {}) in fake.posts, "an unanswered challenge is withdrawn"
    assert logs[-1] == "stopping: 3 challenges in a row were not accepted"


def test_script_report_only_and_token(tmp_path, monkeypatch, capsys) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "lichess_strength_script", Path(__file__).resolve().parents[1] / "scripts" / "lichess_strength.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "run"
    out.mkdir()
    (out / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _records()))
    lines: list[str] = []
    assert script.main(["--report-only", "--out", str(out)], write=lines.append) == 0
    assert (out / "report.md").is_file() and json.loads((out / "results.json").read_text())["games"] == 8
    assert lines[0].startswith("dial  1000: performance")
    monkeypatch.delenv("LICHESS_BOT_TOKEN", raising=False)
    assert script.main(["--out", str(out)]) == 1
    assert "LICHESS_BOT_TOKEN" in capsys.readouterr().err
    assert script.clock("5+3") == (300, 3)


def test_a_challenge_limit_is_waited_out_without_counting_as_failures(tmp_path) -> None:
    fake = FakeLichess({"/api/bot/online?nb=200": FakeResponse(lines=[_bot("Busy", 1500)])})
    fake.fail_posts["/api/challenge/Busy"] = FakeResponse(429, {"error": "Too many requests"})
    logs: list[str] = []
    waits: list[float] = []
    assert run_strength_test(LichessClient(TOKEN, session=fake), _Bot, [1500], 1, tmp_path / "g.jsonl", "humanbot",
                             max_failures=2, log=logs.append, sleep=waits.append, limited_wait=600,
                             max_limited=3000) == 0
    assert waits == [600] * 5, "five tries ten minutes apart, none counted as a refused challenge"
    assert logs[0].startswith("Lichess limits challenges for now") and len(logs) == 2
    assert logs[-1] == "stopping: Lichess has limited challenges for 0.8 hours"


class _Flaky(FakeLichess):
    """The first ``drops`` requests fail as a dropped connection does (requests raises an OSError)."""

    def __init__(self, routes, drops: int) -> None:
        super().__init__(routes)
        self.drops = drops

    def get(self, url: str, **kwargs):
        if self.drops:
            self.drops -= 1
            raise ConnectionError("Remote end closed connection without response")
        return super().get(url, **kwargs)


def test_a_dropped_connection_is_waited_out(tmp_path) -> None:
    routes = {"/api/bot/online?nb=200": FakeResponse(lines=[_bot("Near", 1500)]),
              "/api/challenge/g1/show": FakeResponse(body={"status": "accepted"}),
              "/api/bot/game/stream/g1": FakeResponse(lines=_game_stream("g1", False, "white", "resign"))}
    fake = _Flaky(routes, drops=1)
    assert LichessClient(TOKEN, session=fake).online_bots(), "one drop is retried at once, quietly"
    fake = _Flaky(routes, drops=4)                  # two requests that fail twice each
    fake.fail_posts["/api/challenge/Near"] = FakeResponse(200, {"challenge": {"id": "g1"}})
    logs: list[str] = []
    waits: list[float] = []
    assert run_strength_test(LichessClient(TOKEN, session=fake), _Bot, [1500], 1, tmp_path / "g.jsonl", "humanbot",
                             log=logs.append, sleep=waits.append, network_wait=60) == 1
    assert logs[0].startswith("network error (Remote end closed") and logs[1].startswith("network error")
    assert waits[:2] == [60, 60]
    fake = _Flaky(routes, drops=10)
    assert run_strength_test(LichessClient(TOKEN, session=fake), _Bot, [1500], 1, tmp_path / "h.jsonl", "humanbot",
                             log=logs.append, sleep=lambda _: None, max_network=3) == 0
    assert logs[-1].startswith("stopping: 3 network errors in a row")


def test_the_script_keeps_the_dial_it_plays_and_never_mixes_two(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "lichess_strength_script", Path(__file__).resolve().parents[1] / "scripts" / "lichess_strength.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    dial = tmp_path / "dial.json"
    dial.write_text(json.dumps({"kind": "guarded", "points": [{"label": 1000, "path": 500}]}))
    out = tmp_path / "run"
    script.keep_dial(out, dial)
    assert json.loads((out / "dial.json").read_text()) == json.loads(dial.read_text())
    script.keep_dial(out, dial)                     # the same dial: carry on
    dial.write_text(json.dumps({"kind": "guarded", "points": [{"label": 1000, "path": 700}]}))
    with pytest.raises(ValueError, match="another dial"):
        script.keep_dial(out, dial)
    old = tmp_path / "old"
    old.mkdir()
    (old / "games.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="no copy of the dial"):
        script.keep_dial(old, dial)


def test_a_bot_at_its_daily_limit_is_not_asked_again_until_it_may_play(tmp_path) -> None:
    from datetime import datetime, timezone

    from chess_engine.eval.lichess_strength import busy_until, load_busy

    message = ("POST /api/challenge/Tired: HTTP 400 (Tired played 100 games against other bots today, please wait "
               "until 2026-12-19T08:35:38.342Z to challenge them.)")
    assert busy_until(message) == datetime(2026, 12, 19, 8, 35, 38, 342000, tzinfo=timezone.utc)
    assert busy_until("HTTP 400 (no such bot)") is None
    fake = FakeLichess({"/api/bot/online?nb=200": FakeResponse(lines=[_bot("Tired", 1500)])})
    fake.fail_posts["/api/challenge/Tired"] = FakeResponse(400, {"error": message.split("(", 1)[1].rstrip(")")})
    clock = datetime(2026, 12, 19, 4, 0, tzinfo=timezone.utc)
    logs: list[str] = []
    run_strength_test(LichessClient(TOKEN, session=fake), _Bot, [1500], 1, tmp_path / "g.jsonl", "humanbot",
                      max_failures=3, log=logs.append, sleep=lambda _: None, now=lambda: clock)
    asked = [path for path, _ in fake.posts if path == "/api/challenge/Tired"]
    assert len(asked) == 1, "asked once, then left alone even after the skip list is cleared"
    assert logs[0] == "Tired has played its bot games for today (free from 08:35 UTC); trying another"
    assert set(load_busy(tmp_path / "busy.json", clock)) == {"tired"}, "a restarted run remembers"
    assert load_busy(tmp_path / "busy.json", datetime(2026, 12, 19, 9, 0, tzinfo=timezone.utc)) == {}


def test_lichess_errors_tallies_each_label_and_side() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "lichess_errors", Path(__file__).resolve().parents[1] / "scripts" / "lichess_errors.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    row = lambda label, who, moves, acc, cp, i, m, b: {"label": label, "who": who, "moves": moves, "accuracy": acc,  # noqa: E731
                                                       "cp_loss": cp, "inaccuracy": i, "mistake": m, "blunder": b}
    table = script.tally([row(1500, "opponent", 40, 90, 20, 1, 0, 0), row(1500, "bot", 30, 80, 60, 2, 1, 1),
                          row(1500, "bot", 70, 90, 40, 3, 1, 2), row(1000, "bot", 0, 0, 0, 0, 0, 0)])
    assert [(r["label"], r["who"]) for r in table] == [(1500, "bot"), (1500, "opponent")], "no moves: left out"
    bot = table[0]
    assert (bot["games"], bot["moves"], bot["accuracy"], bot["cp_loss"]) == (2, 100, 85.0, 46.0)
    assert (bot["inaccuracy_per_100"], bot["mistake_per_100"], bot["blunder_per_100"]) == (5.0, 2.0, 3.0)
    assert "| 1500 | bot | 2 | 100 | 85.0% | 46 | 5.0 | 2.0 | 3.0 |" in script.render(table, "run")
