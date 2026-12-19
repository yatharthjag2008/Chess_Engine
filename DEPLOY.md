# Running the bot for yourself and others

Everything runs on one machine: a Python process (FastAPI + the model) that also serves the web pages. There is no
database and no account system. Games live in memory, and the few files it writes (your adaptive rating, reviews,
styles, cached imports) go to `data/`.

## 0. The public website (GitHub Pages)

[yatharthjag2008.github.io/Chess_Engine](https://yatharthjag2008.github.io/Chess_Engine/) lets anyone play the bot
in their browser: the network is recomputed in JavaScript from an exported copy of the model, and chess.js knows the
rules. It is built from `site/` by `.github/workflows/pages.yml` on every push to `main`.

- **After training a new model**, export it and commit the result: `python scripts/build_site.py --export` (writes
  `site/model/`). The site checks itself against PyTorch's numbers in every browser that loads it.
- **Opening names** come from `third_party/chess-openings/` (the Lichess data set, CC0); after updating those files
  run `python scripts/build_openings.py` (writes `site/data/openings.json`; a test checks it is up to date).
The rating estimate's prior and temper (`site/data/rating.json`) are rebuilt with
`python scripts/build_rating_prior.py` after retraining or re-fitting the estimate (it needs the built dataset).
The website's strength dial (`site/data/dial.json`) is rebuilt with `python scripts/build_dial.py` after a new
Elo-dial validation (`scripts/elo_validation.py`) of the model the site runs.
- **To look before pushing**: `python scripts/build_site.py`, then `python -m http.server -d _site 8001` and open
  `http://localhost:8001`.
- **One-time setup on GitHub**: Settings → Pages → Build and deployment → Source: **GitHub Actions** (as for any
  Pages site published by a workflow).
- **Usage**: the site counts visits, unique users (each browser once) and actions such as games started and
  finished with GoatCounter (`site/js/analytics.js`; no cookies, nothing personal). See them on the GoatCounter
  dashboard, or all together with `python scripts/site_stats.py --days 30` after setting `GOATCOUNTER_TOKEN` to an
  API key (on goatcounter.com: your user name → API → New API key).

Only playing is on the website. Reviews, hints, the coach, adaptive difficulty and styles need Stockfish and the
Python server, so they run on your computer (below).

## 1. On your own computer

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS / Linux: source .venv/bin/activate)
pip install -e ".[dev]"
python scripts/check_setup.py          # Python, PyTorch, Stockfish, data folders
python scripts/serve.py                # then open http://127.0.0.1:8000
```

- **The model.** `bot.model` in `configs/default.yaml` names the trained model file
  (`checkpoints/laptop_64x6/best_model.pt` after step 6). Use another one with `--model path/to/model.pt`.
  Model files are not in git: train one (`python scripts/train.py --config configs/laptop.yaml`) or copy one in.
- **Stockfish** is needed for reviews, hints and the coach (playing works without it). Install it (`winget install
  Stockfish.Stockfish`, `brew install stockfish`, `sudo apt install stockfish`) or set `STOCKFISH_PATH`.
- Without a GPU everything runs on the CPU. The 64×6 model answers a move in a few milliseconds.

## 2. For other devices on your network

```bash
python scripts/serve.py --host 0.0.0.0 --port 8000
```

Then open `http://<this computer's address>:8000` on a phone or another computer on the same network. The web
pages call the API on the same address, so CORS needs no change. Add an origin to `api.cors_origins` only when a
page served from somewhere else calls the API.

Your operating system may ask to allow incoming connections for Python. Allow them on private networks only.

## 3. On a server

The app has **no login**: anyone who can reach it can start games, read reviews and train styles. Keep it on a
private network, or put it behind a reverse proxy that adds authentication and HTTPS (for example Caddy or nginx
with basic auth).

A minimal setup on a Linux server:

```bash
git clone <your copy of this repository> && cd Human_Chess_Engine
python3.11 -m venv .venv && . .venv/bin/activate && pip install -e .
sudo apt install stockfish
# copy your model file to checkpoints/laptop_64x6/best_model.pt (or pass --model)
python scripts/serve.py --host 127.0.0.1 --port 8000      # behind the proxy
```

To keep it running, use a service manager (for example a systemd unit whose `ExecStart` is the last line above,
with `WorkingDirectory` set to the project). One process serves everyone, and games are kept in memory, so a
restart ends the games in progress (`api.idle_minutes` and `api.max_games` limit memory use).

These server steps follow from how the app works. They were not tested on a real server during development; the
local and network setups above were.

## 4. On Lichess (optional)

`scripts/lichess_bot.py` plays on a Lichess **BOT** account. You create the account and its token yourself:

1. Create a new Lichess account for the bot (it must never have played a game) and upgrade it to a BOT account
   ([Lichess Bot API](https://lichess.org/api#tag/Bot)).
2. Create an API token for it with the `bot:play` scope.
3. Put the token in the environment, not on the command line:
   `set LICHESS_BOT_TOKEN=lip_...` (Windows) or `export LICHESS_BOT_TOKEN=lip_...` (macOS / Linux).
4. `python scripts/lichess_bot.py --rating 1500`, or `--match-opponent --offset -100`, or `--style some-player`.

It accepts standard challenges at the speeds you allow and plays one game at a time until you press Ctrl+C. The
token is only sent to Lichess, in the request header, and is never printed. Lichess's rules for bots apply (the
account must be marked as a bot and must not play on behalf of a person). It has been run on a real account
(2026-12): with `--match-opponent` it plays at each opponent's rating, kept within the measured dial's range;
`--only-accepted` plays only the challenges it accepted, so `lichess_strength.py` can use the account at the same
time. A game whose stream drops is reconnected (Lichess resends the whole game).

**Measuring the dial on Lichess.** `scripts/lichess_strength.py` uses the same BOT account to check whether the
website's dial labels match Lichess ratings. Give the token the `challenge:read` scope as well as `bot:play` (it
checks whether a challenge was accepted), then:

    python scripts/lichess_strength.py                       # dial 1000, 1500, 2000, 2400; 20 rated 3+2 games each
    python scripts/lichess_strength.py --report-only         # the report from the games so far

It plays as the website does (the calibrated dial and the blunder guard, so Stockfish is needed), challenging
established bots online rated within 150 of each label, one game at a time, and writes each label's performance
rating to `reports/lichess/<model>_strength/report.md`. 80 games of 3+2 take about 8-10 hours; stop it with Ctrl+C
and run the same command later to continue (finished games are kept; a game interrupted midway is lost on time).

What to expect, from the first run (2026-12-19):

- **Lichess allows about 200 challenges a day**, declined ones and refused ones included; then it answers HTTP 429
  and the script tries again every 10 minutes (up to 26 hours: the limit lifts 24 hours after the first challenge of the day). The first run got 54 games out of it.
- Many bots have played their 100 games against bots for the day. Lichess says when each may play again; the
  script remembers that (`busy.json`) and does not ask them before then.
- The folder keeps a copy of the dial it played (`dial.json`). A run with another dial needs a new folder:
  `--out reports/lichess/<model>_strength_2`. `scripts/calibrate_dial.py --analyze-only` then puts the labels on
  Lichess's scale from every `<model>_strength*` folder.
- `python scripts/lichess_errors.py reports/lichess/<model>_strength` judges every move of the games with Stockfish
  (accuracy, mistakes and blunders per 100 moves, for the bot and its opponents).
- The opponents are bots, which err far less per move than people of the same rating; see PROGRESS.md
  ("bots and people at one rating are not alike") before reading the labels as ratings against people.

## Publishing styles and ghosts to the website

A style (or a ghost) is trained with the full app (`python scripts/train_style.py ...`, see the README) and saved in
the style folder (`data/styles/`). To offer it on the website, export it next to the model and commit the result:

    python scripts/build_site.py --styles            # every trained style, or --styles ann me to pick
    git add site/styles && git commit -m "site: publish styles"

Each style becomes `site/styles/<name>.json` (about 30 kB: the adapter's numbers, its blend weight and PyTorch test
vectors) and `site/styles/index.json` lists them; the play page shows a Style choice as soon as the index is there.
Styles must be retrained if the site's model is re-exported. A style imitates a real person's games, so publish one
only for a player who is happy with it (yourself, or with their permission).

