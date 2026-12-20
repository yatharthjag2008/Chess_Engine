"""The Lichess BOT account integration (step 20), against a fake Lichess."""

from __future__ import annotations

import json

import pytest

from chess_engine.lichess_bot import USER_AGENT, ChallengePolicy, LichessClient, LichessError, challenge_decision
from lichess_fake import FakeLichess, FakeResponse

TOKEN = "lip_secret_token"


def test_client_calls_and_headers() -> None:
    fake = FakeLichess({"/api/account": FakeResponse(body={"id": "humanbot", "title": "BOT"}),
                        "/api/stream/event": FakeResponse(lines=[{"type": "gameStart", "game": {"id": "g1"}}])})
    client = LichessClient(TOKEN, session=fake)
    assert client.account()["id"] == "humanbot"
    assert list(client.stream_events()) == [{"type": "gameStart", "game": {"id": "g1"}}]
    client.accept("c1")
    client.decline("c2", "later")
    client.move("g1", "e2e4")
    assert fake.posts == [("/api/challenge/c1/accept", {}), ("/api/challenge/c2/decline", {"reason": "later"}),
                          ("/api/bot/game/g1/move/e2e4", {})]
    assert all(h == {"Authorization": f"Bearer {TOKEN}", "User-Agent": USER_AGENT} for h in fake.headers)
    assert TOKEN not in repr(client)


def test_client_errors() -> None:
    with pytest.raises(LichessError, match="token is required"):
        LichessClient("", session=FakeLichess())
    fake = FakeLichess()
    client = LichessClient(TOKEN, session=fake)
    with pytest.raises(LichessError, match=r"GET /api/account: HTTP 404 \(Not found\)"):
        client.account()
    fake.fail_posts["/api/bot/game/g1/move/e2e5"] = FakeResponse(400, {"error": "Not your turn, or game already over"})
    with pytest.raises(LichessError, match="Not your turn") as err:
        client.move("g1", "e2e5")
    assert TOKEN not in str(err.value)


def _challenge(**kw) -> dict:
    return {"id": "c1", "variant": {"key": kw.get("variant", "standard")}, "speed": kw.get("speed", "blitz"),
            "rated": kw.get("rated", True), "challenger": {"name": "someone", "rating": 1500}}


def test_challenge_decisions() -> None:
    policy = ChallengePolicy()
    assert challenge_decision(_challenge(), policy, 0) is None
    assert challenge_decision(_challenge(variant="chess960"), policy, 0) == "variant"
    assert challenge_decision(_challenge(speed="bullet"), policy, 0) == "timeControl"
    assert challenge_decision(_challenge(speed="correspondence"), policy, 0) == "timeControl"
    assert challenge_decision(_challenge(), policy, 1) == "later"
    assert challenge_decision(_challenge(rated=True), ChallengePolicy(rated=False), 0) == "casual"
    assert challenge_decision(_challenge(rated=False), ChallengePolicy(casual=False), 0) == "rated"


class _Choice:
    def __init__(self, uci: str) -> None:
        import chess

        self.move = chess.Move.from_uci(uci)


class ScriptedBot:
    """Plays the first legal move (UCI order) and remembers what it was told."""

    def __init__(self, rating: int) -> None:
        self.rating = rating
        self.calls: list[dict] = []

    def choose_move(self, board, **kwargs):
        self.calls.append({"fen": board.fen(), **kwargs})
        return _Choice(min(m.uci() for m in board.legal_moves))


def _game(bot_white: bool, move_states: list[str], status_end: str = "mate", opp_rating: int = 1720) -> list[dict]:
    me = {"id": "humanbot", "name": "HumanBot", "rating": 1500}
    them = {"id": "opp", "name": "x", "rating": opp_rating}
    full = {"type": "gameFull", "id": "g1", "initialFen": "startpos",
            "white": me if bot_white else them, "black": them if bot_white else me,
            "clock": {"initial": 300000, "increment": 3000},
            "state": {"type": "gameState", "moves": "", "wtime": 300000, "btime": 300000, "status": "started"}}
    states = [{"type": "gameState", "moves": m, "wtime": 290000, "btime": 280000, "status": "started"}
              for m in move_states]
    states.append({"type": "gameState", "moves": move_states[-1] if move_states else "", "status": status_end})
    return [full, {"type": "chatLine", "text": "hi"}] + states


def test_play_game_as_white() -> None:
    from chess_engine.lichess_bot import GameSettings, play_game

    fake = FakeLichess({"/api/bot/game/stream/g1": FakeResponse(lines=_game(True, ["a2a3", "a2a3 e7e5"]))})
    bots: list[ScriptedBot] = []

    def make(rating: int) -> ScriptedBot:
        bots.append(ScriptedBot(rating))
        return bots[-1]

    logs: list[str] = []
    status = play_game(LichessClient(TOKEN, session=fake), "g1", "HumanBot", make,
                       GameSettings(match_opponent=True, offset=-100), logs.append)
    assert status == "mate"
    assert bots[0].rating == 1620, "the opponent's 1720 minus the offset"
    assert [p for p, _ in fake.posts] == ["/api/bot/game/g1/move/a2a3", "/api/bot/game/g1/move/a1a2"], \
        "moves at the start and after Black's reply, never on Black's turn"
    second = bots[0].calls[1]
    assert second["clock"] == 290 and second["opp_clock"] == 280 and second["base_seconds"] == 300
    assert second["increment"] == 3 and second["opp_rating"] == 1720
    assert logs[0] == "game g1: playing White against x (1720) at 1620" and logs[-1] == "game g1: over (mate)"


def test_play_game_as_black_and_refused_moves() -> None:
    from chess_engine.lichess_bot import GameSettings, play_game

    fake = FakeLichess({"/api/bot/game/stream/g1": FakeResponse(lines=_game(False, ["e2e4"], "resign"))})
    fake.fail_posts["/api/bot/game/g1/move/a7a5"] = FakeResponse(400, {"error": "game over"})
    logs: list[str] = []
    status = play_game(LichessClient(TOKEN, session=fake), "g1", "humanbot", ScriptedBot, GameSettings(rating=1300),
                       logs.append)
    assert status == "resign" and [p for p, _ in fake.posts] == ["/api/bot/game/g1/move/a7a5"]
    assert any("refused" in line for line in logs)
    broken = FakeLichess({"/api/bot/game/stream/g2": FakeResponse(lines=[{"type": "gameState"}])})
    with pytest.raises(LichessError, match="did not start"):
        play_game(LichessClient(TOKEN, session=broken), "g2", "humanbot", ScriptedBot)
    ended = FakeLichess({"/api/bot/game/stream/g3": FakeResponse(lines=_game(False, ["e2e4"])[:1])})
    assert play_game(LichessClient(TOKEN, session=ended), "g3", "humanbot", ScriptedBot) == "aborted"


class _Dropping(FakeResponse):
    """A game stream that breaks after ``after`` objects, as a dropped connection does."""

    def __init__(self, lines: list[dict], after: int) -> None:
        super().__init__(lines=lines)
        self.after = after

    def iter_lines(self):
        for i, line in enumerate(super().iter_lines()):
            if i == 2 * self.after:             # every object comes after a blank keep-alive line
                raise OSError("Response ended prematurely")
            yield line


class _Reconnecting(FakeLichess):
    """Answers a path from a list of responses, one per request (the last one again after that)."""

    def __init__(self, path: str, responses: list[FakeResponse]) -> None:
        super().__init__()
        self.path, self.responses, self.opened = path, responses, 0

    def get(self, url: str, **kwargs):
        if self._path(url) != self.path:
            return super().get(url, **kwargs)
        self.opened += 1
        return self.responses[min(self.opened, len(self.responses)) - 1]


def test_a_dropped_game_stream_is_opened_again_and_play_goes_on(monkeypatch) -> None:
    from chess_engine import lichess_bot
    from chess_engine.lichess_bot import play_game

    monkeypatch.setattr(lichess_bot, "RECONNECT_DELAY", 0)
    game = _game(True, ["a2a3", "a2a3 e7e5"])
    # The stream drops after Black's first reply; reopened, it starts with the whole game so far (gameFull).
    again = dict(game[0], state=dict(game[3]))
    fake = _Reconnecting("/api/bot/game/stream/g1", [_Dropping(game, after=3), FakeResponse(lines=[again, game[-1]])])
    logs: list[str] = []
    assert play_game(LichessClient(TOKEN, session=fake), "g1", "HumanBot", ScriptedBot, log=logs.append) == "mate"
    assert fake.opened == 2 and any("connection dropped" in line for line in logs)
    assert [p for p, _ in fake.posts] == ["/api/bot/game/g1/move/a2a3", "/api/bot/game/g1/move/a1a2"], \
        "the move after the reconnection, once"

    always = _Reconnecting("/api/bot/game/stream/g2", [_Dropping(game, after=1)])
    with pytest.raises(LichessError, match="kept dropping"):
        play_game(LichessClient(TOKEN, session=always), "g2", "HumanBot", ScriptedBot)


def test_rating_settings() -> None:
    from chess_engine.lichess_bot import GameSettings

    assert GameSettings(rating=1300).rating_for(2000) == 1300
    assert GameSettings(match_opponent=True).rating_for(None) == 1500
    assert GameSettings(match_opponent=True).rating_for(2900) == 2400
    assert GameSettings(match_opponent=True, offset=-300).rating_for(900) == 800


def test_run_bot_answers_challenges_and_plays() -> None:
    from chess_engine.lichess_bot import run_bot

    events = [
        {"type": "challenge", "challenge": _challenge() | {"id": "c1", "challenger": {"id": "fan", "name": "Fan"}}},
        {"type": "challenge", "challenge": _challenge(speed="bullet") | {"id": "c2",
                                                                         "challenger": {"id": "fast", "name": "Fast"}}},
        {"type": "challenge", "challenge": _challenge() | {"id": "c3", "challenger": {"id": "humanbot"}}},
        {"type": "gameStart", "game": {"gameId": "g1"}},
        {"type": "gameStart", "game": {"id": "g2"}},
    ]
    fake = FakeLichess({"/api/account": FakeResponse(body={"id": "humanbot"}),
                        "/api/stream/event": FakeResponse(lines=events),
                        "/api/bot/game/stream/g1": FakeResponse(lines=_game(True, ["a2a3"], "resign"))})
    logs: list[str] = []
    played = run_bot(LichessClient(TOKEN, session=fake), ScriptedBot, log=logs.append, max_games=1)
    assert played == 1, "stops after max_games"
    assert ("/api/challenge/c1/accept", {}) in fake.posts
    assert ("/api/challenge/c2/decline", {"reason": "timeControl"}) in fake.posts
    assert not any("c3" in path for path, _ in fake.posts), "our own challenges are left alone"
    assert logs[:2] == ["accepting blitz challenge from Fan", "declining challenge from Fast (timeControl)"]
    assert not any("g2" in path for path, _ in fake.posts)


def test_run_bot_can_leave_other_programs_games_alone(tmp_path) -> None:
    """With only_accepted, a game the account started elsewhere (the strength test's challenge) is not played; with
    record, each game it played is written down."""
    from chess_engine.lichess_bot import run_bot

    record = tmp_path / "games.jsonl"

    events = [
        {"type": "gameStart", "game": {"gameId": "theirs"}},
        {"type": "challenge", "challenge": _challenge() | {"id": "c1", "challenger": {"id": "fan", "name": "Fan"}}},
        {"type": "gameStart", "game": {"gameId": "c1"}},
    ]
    fake = FakeLichess({"/api/stream/event": FakeResponse(lines=events),
                        "/api/bot/game/stream/c1": FakeResponse(lines=_game(True, ["a2a3"], "resign"))})
    played = run_bot(LichessClient(TOKEN, session=fake), ScriptedBot, username="humanbot", log=lambda _: None,
                     only_accepted=True, record=record)
    assert played == 1
    rows = [json.loads(line) for line in record.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["game_id"] == "c1" and rows[0]["status"] == "resign" and "time" in rows[0]
    assert not any("theirs" in path for path, _ in fake.posts) and ("/api/challenge/c1/accept", {}) in fake.posts


def test_run_bot_survives_a_broken_game() -> None:
    from chess_engine.lichess_bot import run_bot

    fake = FakeLichess({"/api/stream/event": FakeResponse(lines=[{"type": "gameStart", "game": {"id": "bad"}}])})
    logs: list[str] = []
    assert run_bot(LichessClient(TOKEN, session=fake), ScriptedBot, username="humanbot", log=logs.append) == 1
    assert logs == ["game bad: stopped (GET /api/bot/game/stream/bad: HTTP 404 (Not found))"]


def test_lichess_people_adds_up_people_and_bots_apart(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "lichess_people", Path(__file__).resolve().parents[1] / "scripts" / "lichess_people.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    game = lambda title, label, opp, score: {"opponent_title": title, "bot_rating": label, "opponent_rating": opp,  # noqa: E731
                                             "score": score, "rated": True}
    records = [game(None, 1200, 1200, 1.0), game(None, 1400, 1400, 1.0), game(None, 1300, 1300, 0.5),
               game("BOT", 1500, 1500, 0.0), game("BOT", 1500, 1500, None)]
    rows = script.summary(records, bootstrap=50)
    assert [r["opponents"] for r in rows] == ["people", "bots"]
    people, bots = rows
    assert people["games"] == 3 and people["label_mean"] == 1300 and people["above_labels"] > 0
    assert bots["games"] == 1 and bots["above_labels"] < 0, "an unfinished game does not count"
    assert "| people | 3 (3) | 83% | 1300 | 1300 |" in script.render(rows)
    assert script.render([]) == "No counted games yet."
    path = tmp_path / "g.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert script.main([str(path)]) == 0 and script.main([str(tmp_path / "none.jsonl")]) == 1


def test_run_bot_connects_again_when_lichess_drops_the_connection() -> None:
    """With reconnect_wait, a dropped connection or a closed event stream is waited out, and a challenge Lichess
    resends after the reconnect is not accepted twice."""
    from chess_engine.lichess_bot import run_bot

    challenge = {"type": "challenge", "challenge": _challenge() | {"id": "c1", "challenger": {"id": "fan", "name": "Fan"}}}
    drop = ConnectionError("Remote end closed connection without response")
    streams = [drop, drop, [challenge], [challenge,
               {"type": "gameStart", "game": {"gameId": "c1"}}]]

    class Dropping(FakeLichess):
        def get(self, url: str, **kwargs):
            if url.endswith("/api/stream/event"):
                item = streams.pop(0)
                if isinstance(item, Exception):
                    raise item
                return FakeResponse(lines=item)
            return super().get(url, **kwargs)

    fake = Dropping({"/api/bot/game/stream/c1": FakeResponse(lines=_game(True, ["a2a3"], "resign"))})
    logs: list[str] = []
    waits: list[float] = []
    assert run_bot(LichessClient(TOKEN, session=fake), ScriptedBot, username="humanbot", log=logs.append,
                   max_games=1, reconnect_wait=30, sleep=waits.append) == 1
    assert waits == [30, 30]
    assert logs[0].startswith("lost the connection to Lichess (Remote end closed")
    assert "Lichess closed the event stream; connecting again in 30 s" in logs
    assert [path for path, _ in fake.posts].count("/api/challenge/c1/accept") == 1
    fake = FakeLichess({"/api/stream/event": FakeResponse(lines=[])})
    assert run_bot(LichessClient(TOKEN, session=fake), ScriptedBot, username="humanbot", log=logs.append) == 0, \
        "without reconnect_wait it stops when the stream ends"
