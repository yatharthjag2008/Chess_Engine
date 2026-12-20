"""Run the human-like bot on a Lichess BOT account (step 20, optional).

Lichess's Bot API (https://lichess.org/api#tag/Bot): the account streams events (challenges, games starting),
accepts or declines challenges, then streams each game and posts its moves. This module is small and
single-threaded: one game at a time, the bot answering with the same move model as everywhere else.

    client = LichessClient(token)                     # a token of a BOT account, with the bot:play scope
    run_bot(client, make_bot, ChallengePolicy())      # until interrupted

The token is only sent to Lichess (in the Authorization header) and never printed or logged. Nothing here
runs in the tests against the real site: the client takes any object with ``get`` / ``post`` like
``requests.Session``, and the tests pass a fake one.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import chess

USER_AGENT = "human-chess-engine/0.1 (lichess bot)"
LICHESS = "https://lichess.org"

try:                                       # what a dropped stream raises: requests wraps most of it in OSError
    from urllib3.exceptions import HTTPError as _Urllib3Error
except ImportError:                        # pragma: no cover - urllib3 comes with requests
    _Urllib3Error = OSError
STREAM_DROPS = (OSError, json.JSONDecodeError, _Urllib3Error)
MAX_STREAM_DROPS = 5                       # reconnections to one game's stream before giving up
RECONNECT_DELAY = 1.0                      # seconds before reconnecting (the clock is running)


class LichessError(Exception):
    """Lichess refused a request (bad token, not a BOT account, game over, ...); ``status`` is the HTTP status."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class HttpSession(Protocol):
    def get(self, url: str, **kwargs: Any) -> Any: ...
    def post(self, url: str, **kwargs: Any) -> Any: ...


def _ndjson(lines: Iterator[bytes | str]) -> Iterator[dict]:
    """Objects from a newline-delimited JSON stream (keep-alive blank lines are skipped)."""
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        line = line.strip()
        if line:
            yield json.loads(line)


class LichessClient:
    """The few Bot API calls the bot needs."""

    def __init__(self, token: str, session: HttpSession | None = None, base_url: str = LICHESS,
                 timeout: float = 30.0) -> None:
        if not token:
            raise LichessError("a Lichess API token is required (set LICHESS_BOT_TOKEN)")
        if session is None:
            import requests

            session = requests.Session()
        self.session = session
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}

    def __repr__(self) -> str:          # never show the token
        return f"LichessClient({self.base_url!r})"

    def _check(self, response: Any, what: str) -> Any:
        if response.status_code >= 400:
            try:
                detail = response.json().get("error", "")
            except Exception:  # noqa: BLE001 - any non-JSON body
                detail = ""
            raise LichessError(f"{what}: HTTP {response.status_code}" + (f" ({detail})" if detail else ""),
                               response.status_code)
        return response

    @staticmethod
    def _twice(send: Callable[[], Any]) -> Any:
        """Send, and once more at once if the connection drops: after a long wait the kept-alive connection
        is often closed at Lichess's end, and the first request on it fails without an answer."""
        try:
            return send()
        except OSError:                                    # requests' ConnectionError is an OSError
            return send()

    def _get(self, path: str, stream: bool = False) -> Any:
        def send() -> Any:
            return self.session.get(self.base_url + path, headers=self._headers, stream=stream,
                                    timeout=None if stream else self.timeout)
        return self._check(self._twice(send), f"GET {path}")

    def _post(self, path: str, data: dict | None = None) -> Any:
        def send() -> Any:
            return self.session.post(self.base_url + path, headers=self._headers, data=data or {},
                                     timeout=self.timeout)
        return self._check(self._twice(send), f"POST {path}")

    def account(self) -> dict:
        return self._get("/api/account").json()

    def stream_events(self) -> Iterator[dict]:
        return _ndjson(self._get("/api/stream/event", stream=True).iter_lines())

    def stream_game(self, game_id: str) -> Iterator[dict]:
        return _ndjson(self._get(f"/api/bot/game/stream/{game_id}", stream=True).iter_lines())

    def accept(self, challenge_id: str) -> None:
        self._post(f"/api/challenge/{challenge_id}/accept")

    def decline(self, challenge_id: str, reason: str = "generic") -> None:
        self._post(f"/api/challenge/{challenge_id}/decline", {"reason": reason})

    def move(self, game_id: str, uci: str) -> None:
        self._post(f"/api/bot/game/{game_id}/move/{uci}")

    def challenge(self, username: str, limit: int, increment: int, rated: bool = True,
                  color: str = "random") -> str:
        """Challenge ``username`` to a standard game (``limit`` seconds + ``increment``); returns the challenge id
        (the game's id once accepted)."""
        body = self._post(f"/api/challenge/{username}", {
            "rated": "true" if rated else "false", "clock.limit": str(limit), "clock.increment": str(increment),
            "color": color, "variant": "standard"}).json()
        return (body.get("challenge") or body)["id"]

    def challenge_status(self, challenge_id: str) -> str:
        """``created`` (waiting), ``accepted``, ``declined``, ``canceled`` or ``offline``."""
        return self._get(f"/api/challenge/{challenge_id}/show").json().get("status", "created")

    def cancel_challenge(self, challenge_id: str) -> None:
        self._post(f"/api/challenge/{challenge_id}/cancel")

    def online_bots(self, count: int = 200) -> list[dict]:
        """Bots online now, with their ratings (``perfs``)."""
        return list(_ndjson(self._get(f"/api/bot/online?nb={count}", stream=True).iter_lines()))


# --------------------------------------------------------------------------- challenges


@dataclass
class ChallengePolicy:
    """Which challenges to accept (the rest are declined with Lichess's reason codes)."""

    speeds: list[str] = field(default_factory=lambda: ["blitz", "rapid", "classical"])
    rated: bool = True                 # accept rated games
    casual: bool = True                # accept casual games
    max_games: int = 1                 # games at the same time (this bot plays one at a time)


def challenge_decision(challenge: dict, policy: ChallengePolicy, active_games: int) -> str | None:
    """None to accept ``challenge`` (from the event stream), else Lichess's decline reason."""
    if challenge.get("variant", {}).get("key", "standard") != "standard":
        return "variant"
    if challenge.get("speed") not in policy.speeds:
        return "timeControl"
    rated = bool(challenge.get("rated"))
    if rated and not policy.rated:
        return "casual"
    if not rated and not policy.casual:
        return "rated"
    if active_games >= policy.max_games:
        return "later"
    return None


# --------------------------------------------------------------------------- one game


@dataclass
class GameSettings:
    """The bot's rating in a game: fixed, or the opponent's Lichess rating (plus ``offset``), kept in range."""

    rating: int = 1500
    match_opponent: bool = False
    offset: int = 0
    min_rating: int = 800
    max_rating: int = 2400

    def rating_for(self, opponent: int | None) -> int:
        if not self.match_opponent or opponent is None:
            return self.rating
        return min(max(opponent + self.offset, self.min_rating), self.max_rating)


BotFactory = Callable[[int], Any]       # rating -> a BotPlayer (anything with ``choose_move`` and ``rating``)


def _position(initial_fen: str, moves: str) -> chess.Board:
    board = chess.Board() if initial_fen in ("", "startpos") else chess.Board(initial_fen)
    for uci in moves.split():
        board.push_uci(uci)
    return board


@dataclass(frozen=True)
class GameRecord:
    """How a game went, for measuring the bot's strength."""

    game_id: str
    color: str                       # the bot's: "white" or "black"
    bot_rating: int                  # the dial setting it played at
    opponent: str
    opponent_rating: int | None      # the opponent's Lichess rating when the game started
    opponent_provisional: bool
    rated: bool
    speed: str | None
    status: str                      # Lichess's final status: mate, resign, outoftime, draw, aborted, ...
    winner: str | None               # "white", "black" or None (a draw, or no result)
    opponent_title: str | None = None   # "BOT" for a bot, a title such as "FM", or None (a person without one)

    @property
    def score(self) -> float | None:
        """The bot's score (1, 0.5, 0), or None when the game did not count (aborted, never started)."""
        if self.status in ("aborted", "noStart", "created", "started", "unknownFinish"):
            return None
        if self.winner is None:
            return 0.5
        return 1.0 if self.winner == self.color else 0.0


def play_game(client: LichessClient, game_id: str, username: str, make_bot: BotFactory,
              settings: GameSettings | None = None, log: Callable[[str], None] = lambda _: None) -> str:
    """Play one game to its end; returns Lichess's final status (``mate``, ``resign``, ``outoftime``, ...)."""
    return play_game_record(client, game_id, username, make_bot, settings, log).status


def play_game_record(client: LichessClient, game_id: str, username: str, make_bot: BotFactory,
                     settings: GameSettings | None = None, log: Callable[[str], None] = lambda _: None) -> GameRecord:
    """Play one game to its end; returns how it went."""
    settings = settings or GameSettings()
    events: Iterator[dict] | None = client.stream_game(game_id)
    full = next(events, None)
    if full is None or full.get("type") != "gameFull":
        raise LichessError(f"game {game_id}: the stream did not start with the game")
    white, black = full.get("white", {}), full.get("black", {})
    color = chess.WHITE if str(white.get("id", "")).lower() == username.lower() else chess.BLACK
    opponent = black if color == chess.WHITE else white
    bot = make_bot(settings.rating_for(opponent.get("rating")))
    clock = full.get("clock") or {}
    base = int(clock.get("initial", 180_000) / 1000)
    increment = int(clock.get("increment", 0) / 1000)
    log(f"game {game_id}: playing {'White' if color == chess.WHITE else 'Black'} against "
        f"{opponent.get('name', '?')} ({opponent.get('rating', '?')}) at {bot.rating}")
    initial = full.get("initialFen", "startpos")
    mine, theirs = ("wtime", "btime") if color == chess.WHITE else ("btime", "wtime")
    winner: list[str | None] = [None]

    def handle(state: dict) -> str | None:
        status = state.get("status", "started")
        if status not in ("created", "started"):
            winner[0] = state.get("winner")
            return status
        board = _position(initial, state.get("moves", ""))
        if board.turn != color or board.is_game_over():
            return None
        choice = bot.choose_move(board, opp_rating=opponent.get("rating"),
                                 clock=state.get(mine, base * 1000) / 1000,
                                 opp_clock=state.get(theirs, base * 1000) / 1000,
                                 base_seconds=base, increment=increment)
        try:
            client.move(game_id, choice.move.uci())
        except LichessError as exc:     # e.g. the opponent resigned meanwhile: the next state says so
            log(f"game {game_id}: move {choice.move.uci()} refused ({exc})")
        return None

    # Lichess sometimes drops a long stream mid-game ("Response ended prematurely"): open it again, and it starts
    # with the whole game so far (gameFull), so play goes on from there.
    result = handle(full.get("state", {}))
    drops = 0
    while result is None:
        try:
            if events is None:
                events = client.stream_game(game_id)
            event = next(events, None)
        except STREAM_DROPS as exc:
            drops += 1
            if drops > MAX_STREAM_DROPS:
                raise LichessError(f"game {game_id}: its stream kept dropping ({exc})") from exc
            log(f"game {game_id}: the connection dropped ({exc}); reconnecting")
            events = None
            time.sleep(RECONNECT_DELAY)
            continue
        if event is None:
            break
        if event.get("type") == "gameFull":
            result = handle(event.get("state", {}))
        elif event.get("type") == "gameState":
            result = handle(event)
    result = result or "aborted"
    log(f"game {game_id}: over ({result})")
    return GameRecord(game_id, "white" if color == chess.WHITE else "black", bot.rating,
                      str(opponent.get("name") or opponent.get("id") or "?"), opponent.get("rating"),
                      bool(opponent.get("provisional")), bool(full.get("rated")),
                      (full.get("speed") or None), result, winner[0], opponent.get("title") or None)


# --------------------------------------------------------------------------- the account


def run_bot(client: LichessClient, make_bot: BotFactory, policy: ChallengePolicy | None = None,
            settings: GameSettings | None = None, username: str | None = None, max_games: int | None = None,
            log: Callable[[str], None] = print, only_accepted: bool = False, record: Path | None = None,
            reconnect_wait: float | None = None, sleep: Callable[[float], None] = time.sleep) -> int:
    """Answer challenges and play games until the event stream ends or ``max_games`` games were played.

    With ``reconnect_wait`` (seconds) it does not stop when the event stream ends or the connection to Lichess
    drops: it waits and connects again (Lichess then resends pending challenges), for as long as it runs.

    Games are played one at a time (a challenge arriving meanwhile waits in the stream and is answered after
    the game). With ``only_accepted`` it plays only the games of challenges it accepted itself, leaving the
    account's other games (such as those of scripts/lichess_strength.py, running at the same time) alone.
    With ``record``, each finished game is appended to that JSON-lines file (a :class:`GameRecord`, its score and
    the time), as the strength test records its games. Returns the number of games played.
    """
    policy = policy or ChallengePolicy()
    username = username or client.account()["id"]
    played = 0
    accepted: set[str] = set()
    finished: set[str] = set()                             # games played (a resent gameStart is not replayed)
    while True:
        try:
            for event in client.stream_events():
                kind = event.get("type")
                if kind == "challenge":
                    challenge = event.get("challenge", {})
                    if str(challenge.get("challenger", {}).get("id", "")).lower() == username.lower():
                        continue                           # our own challenge to someone else
                    if challenge.get("id") in accepted:
                        continue                           # resent after a reconnect
                    who = challenge.get("challenger", {}).get("name", "?")
                    reason = challenge_decision(challenge, policy, active_games=0)
                    try:
                        if reason is None:
                            log(f"accepting {challenge.get('speed')} challenge from {who}")
                            client.accept(challenge["id"])
                            accepted.add(challenge["id"])
                        else:
                            log(f"declining challenge from {who} ({reason})")
                            client.decline(challenge["id"], reason)
                    except LichessError as exc:              # withdrawn meanwhile, say
                        log(f"challenge from {who}: {exc}")
                elif kind == "gameStart":
                    game_id = event.get("game", {}).get("gameId") or event.get("game", {}).get("id")
                    if (only_accepted and game_id not in accepted) or game_id in finished:
                        continue                           # another program's game on this account
                    try:
                        game = play_game_record(client, game_id, username, make_bot, settings, log)
                    except (LichessError, OSError) as exc:
                        log(f"game {game_id}: stopped ({exc})")
                    else:
                        if record is not None:
                            record.parent.mkdir(parents=True, exist_ok=True)
                            row = asdict(game) | {"score": game.score,
                                                  "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                            with record.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(row) + "\n")
                    finished.add(game_id)
                    played += 1
                    if max_games is not None and played >= max_games:
                        return played
        except OSError as exc:
            if reconnect_wait is None:
                raise
            log(f"lost the connection to Lichess ({exc}); connecting again in {reconnect_wait:g} s")
        else:
            if reconnect_wait is None:
                return played
            log(f"Lichess closed the event stream; connecting again in {reconnect_wait:g} s")
        sleep(reconnect_wait)
