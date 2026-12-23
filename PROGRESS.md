# Progress

See [PLAN.md](PLAN.md) for details on each step. Below the checklist, each step has its own section: what was
built, what was measured (with real runs), and the decisions behind it.

## Overview: what each step built

| Step | What it gives you | Headline result |
|---|---|---|
| 1. Project setup | Config files with validation, Stockfish detection, `check_setup.py` | one command checks the whole setup |
| 2. Data | Streaming Lichess download and parser, filters, Parquet game store | 50,000 blitz games (3.54M positions) kept from the first 36 MB of a month |
| 3. Encoding | Board → 20 planes, 1,858-move vocabulary, legal-move masks | round-trips every legal move |
| 4. Dataset | Game-level splits, compact shards with rating, clocks and outcome | 3.2M training positions, 164 MB on disk |
| 5. Model | ResNet whose every block is modulated by rating and clocks (FiLM), with a win/draw/loss head | 64×6 laptop model, 0.6M parameters |
| 6. Training | Training loop, balancing across ratings, checkpoints, resumable runs, charts | ~2 hours on a laptop CPU |
| 7. Evaluation | Move match by rating with confidence intervals, baselines, calibration | 41.7% top-1 vs. 37.6% for Stockfish |
| 8. Bot + terminal | Sampling from the model, games with clocks, `play.py`, bot matches | plays like humans, mistakes included |
| 9. API | FastAPI backend for games, moves, takebacks, PGN | one process, games in memory |
| 10. Web play | Board, clocks, what players of that rating play, result banner | plain HTML/JS, no build step |
| 11. Elo dial | Bots vs. Stockfish levels and each other, fitted Elo | strength rises with the dial, in steps |
| 12. Rating estimation | Rating with a range from a player's moves | weak: 253 Elo error from one game (60 with the opponent's rating) |
| 13. Game import | Pasted PGN, Lichess and Chess.com by username, cached | Chess.com's live API returned 404 here (open) |
| 14. Review engine | Stockfish per move, best / good / inaccuracy / mistake / blunder, accuracy, key moments | a blitz game in about a minute, cached |
| 15. Coach | Your level vs. +200 / +400, mistake explanations from board facts | levels rarely disagree yet (weak rating sense) |
| 16. Review page | Step through a game: coloured moves, eval graph, summary, coach | from the play page in one click |
| 17. Hints | Nudge → piece → move, vaguer when your level usually finds it; hinted games unrated | found moves: median find rate 54% vs. 6.5% missed |
| 18. Adaptive difficulty | Your level between games (Elo) or live within a game (capped) | settles where results are even |
| 19. Styles and ghosts | A small adapter per player, or yourself up to a date | better for 8 of 10 real players on unseen games |
| 20. Polish | README results, deployment guide, Lichess BOT account, coverage pass | 1,098 tests, 99% statement coverage |

**One finding runs through steps 7, 11, 12, 15, 17 and 18:** the laptop model plays like a human but barely
changes with the rating it is told. Everything built on that rating sense works and is tested, and gets better as
soon as a stronger model is trained (`configs/full.yaml`).

## Checklist

- [x] 1. Project setup
- [x] 2. Data download + streaming parser
- [x] 3. Board + move encoding
- [x] 4. Dataset builder
- [x] 5. Model
- [x] 6. Training pipeline
- [x] 7. Evaluation + baselines
- [x] 8. Bot move selection + CLI
- [x] 9. Backend API
- [x] 10. Web UI for playing
- [x] 11. Elo dial validation
- [x] 12. Rating estimation
- [x] 13. Game import
- [x] 14. Game review engine
- [x] 15. "Your level vs. next level" + mistake coach
- [x] 16. Review UI
- [x] 17. Tiered hints
- [x] 18. Adaptive difficulty
- [x] 19. Style imitation + ghost mode
- [x] 20. Polish

## Step 1: Project setup (done 2026-11-20)

**Built**
- `src/` layout package `chess_engine` with subpackages `data`, `encoding`, `model`, `training`,
  `eval`, `bot`, `review`, `api`. Placeholder modules (docstring only) name the step that fills them in.
- `pyproject.toml` is the single dependency list (installed with `pip install -e ".[dev]"`).
- Config system (`chess_engine.config`): YAML → validated, immutable pydantic models.
- Stockfish utility (`chess_engine.stockfish`): find → verify → clear error with OS-specific install steps.
- `scripts/check_setup.py`: one command that reports Python, packages, config and Stockfish status.
- Tests: imports of every module, config loading and validation, python-chess behaviour, Stockfish
  detection (using a fake UCI engine) and real-Stockfish tests that skip with instructions if it is missing.

**Decisions**
- **pyproject.toml rather than requirements.txt.** One source of truth, and the editable install makes
  `import chess_engine` work from scripts, tests and notebooks without `sys.path` hacks.
  Major versions are pinned to what was installed and tested (`>=tested,<next major`).
- **pandas 3.1.1 excluded.** On this Windows machine, Smart App Control blocked a DLL inside the
  pandas 3.1.1 wheel. 3.1.0 works. Remove the `!=3.1.1` once a newer release installs cleanly.
- **Config = default.yaml + override file.** `default.yaml` holds every setting (laptop-friendly:
  sample mode ON, small model). Other files (e.g. `full.yaml` for Colab/GPU) list only what changes
  and are deep-merged on top. Unknown keys are errors, so typos fail loudly.
- **pydantic for config validation** (rather than bare dataclasses): type checking, range checks and
  readable errors for free, and FastAPI (step 9) uses it anyway.
- **Relative paths resolve against the project root**, not the current directory, so scripts behave
  the same wherever they are launched from.
- **Rating buckets** are lower edges `[800, 1000, ..., 2200]`, giving 8 buckets:
  800–999, …, 2000–2199, 2200+. Games with a player under 800 are filtered out (`min_rating: 800`).
- **Time control** is filtered by Lichess speed category (`speeds: [blitz]`). Lichess defines the
  speed from base + 40 × increment: blitz is 180–479 s. The parser itself is step 2.
- **Excluded terminations**: `Abandoned`, `Rules infraction`, `Unterminated`.
- **Stockfish lookup order**: `STOCKFISH_PATH` env var → `stockfish.path` in config → `PATH` →
  common install locations. A wrong *explicit* path is an error rather than a silent fallback.
  The env var is the recommended way to set a machine-specific path, so committed configs stay portable.
- **Stockfish checks are tested with a fake UCI engine** (`tests/fixtures/fake_uci_engine.py`), so
  the verify logic is covered even on machines without Stockfish.
- Default Lichess month `2024-01` was a placeholder; step 2 chose `2026-10`.

## Step 2: Data download + streaming parser (done 2026-11-23)

**Built**
- `chess_engine.data.pgn_stream`: lazy PGN splitter (`iter_raw_games`), movetext tokenizer
  (`parse_movetext` → SAN moves, per-move `[%clk]` seconds, result), `TimeControl`/speed
  classification, `GameFilter` (built from config), `GameRecord`, `filter_games` and `FilterStats`.
- `chess_engine.data.sources`: open local `.pgn`/`.pgn.zst` or an HTTP(S) URL as a text stream
  decompressed on the fly; `HTTPRangeReader` resumes dropped connections with `Range` requests;
  `download_file` / `download_lichess_month` for full, resumable, SHA-256-verified downloads.
- `chess_engine.data.game_store`: `GameWriter` (Parquet, batched row groups, written to `.tmp`
  and renamed only when complete) and `prepare_games` (source → filter → Parquet + `.stats.json`).
- Scripts: `scripts/prepare_games.py`, `scripts/download_lichess.py`.
- Tests: an anonymized fixture of 16 real games from the 2026-10 dump (every speed + BOT games),
  plus a local HTTP test server with Range support and fault injection (dropped connections,
  503s, servers that ignore Range).

**Real sample run** (`python scripts/prepare_games.py`, default config, streamed from Lichess)

| | |
|---|---|
| Games read | 116,102 (first 36 MB of the ~31 GB 2026-10 file) |
| Games kept | 50,000 (43.1%), 3.54M positions, 10.1 MB Parquet |
| Time | 30 s on a laptop (parser alone: ~4,800 games/s) |
| Rejected: speed (not blitz) | 62,928 |
| Rejected: too short (< 20 plies) | 1,635 |
| Rejected: a player under 800 | 992 |
| Rejected: BOT account | 286 |
| Rejected: abandoned / rules infraction | 208 |
| Rejected: not rated | 53 |
| Time controls kept | 3+0 43%, 5+0 26%, 3+2 19%, 5+3 9% |
| Player-games per bucket | 800: 4.1k · 1000: 8.8k · 1200: 13.4k · 1400: 19.2k · 1600: 21.1k · 1800: 18.7k · 2000: 10.6k · 2200+: 4.2k |

Replaying the first 5,000 kept games with python-chess found 0 illegal moves.

**Decisions**
- **Month 2026-10** (latest complete month). Each file is ~30 GB, but sample mode only streams the
  start, so the month choice costs nothing on a laptop. More months can be listed in config.
- **Sample mode streams straight from the Lichess server** instead of downloading: 50k games need
  ~36 MB of a 31 GB file. Full runs use `download_lichess.py` first (resumable, checksum-verified),
  and `prepare_games.py` automatically uses a downloaded file in `data/raw/` when there is one.
- **Fast header-first filtering, no python-chess in step 2.** Headers are checked before the movetext
  is even tokenized, and moves are kept as SAN without replaying them (python-chess replay runs at
  ~550 games/s, ~9× slower than the parser). Step 4 has to replay every game anyway to get positions,
  so legality is checked there, once.
- **Moves stored as SAN lists, clocks as float seconds**, one row per game. SAN is what the file
  contains (no conversion cost) and is human-readable; step 4 converts while replaying.
- **BOT games excluded** (`exclude_titles: [BOT]`): the model should learn human moves only.
- **Clocks required** (`require_clocks: true`) and all-or-nothing per game: either every move has a
  `[%clk]` or the game is dropped, so step 4 can rely on a clock for every position.
- **"Rated" check**: Swiss events are named `Blitz swiss https://...` with no "Rated" prefix, so a game
  counts as rated if the event starts with "Rated" or it has a `RatingDiff` header. (The first real run
  wrongly rejected 589 rated Swiss games; now 53 remain, Swiss games without rating changes.)
- **Ratings**: both players must be ≥ `min_rating` (and ≤ `max_rating` if set); a `?` rating rejects.
- **Robust streaming**: dropped connections and 5xx errors are retried with exponential backoff and
  resumed at the exact byte, invalid UTF-8 is replaced instead of crashing, outputs are written to
  temporary files and renamed only when complete. Only a generic `User-Agent` is sent.
- **Test fixture is real data, anonymized**: player names and game ids replaced; the data is CC0.

## Step 3: Board + move encoding (done 2026-11-23)

**Built**
- `chess_engine.encoding.moves`: a fixed 1858-move vocabulary (`MOVE_VOCABULARY`), `move_to_index`,
  `index_to_move`, `legal_move_indices`, `legal_move_mask`, `masked_moves`.
- `chess_engine.encoding.board`: `encode_board` → `(20, 8, 8)` planes, `encode_boards` (batch),
  `decode_board` (inverse, for debugging and tests), `PLANE_NAMES` / `PLANE_INDEX`.
- `scripts/benchmark_encoding.py`: times each encoder on positions replayed from the step-2 output.
- Tests run on 312 positions: hand-picked edge cases (Kiwipete for both colours, promotions
  and underpromotions for both colours, en passant for both colours, partial castling rights,
  check, checkmate, stalemate, a 218-move position) plus seeded random games.

**Input planes** (all from the side to move's view)

| Planes | Content |
|---|---|
| 0–5 | my pawns, knights, bishops, rooks, queens, king |
| 6–11 | their pawns … king |
| 12 | white to move (all 1s or all 0s) |
| 13–16 | castling rights: my kingside, my queenside, their kingside, their queenside |
| 17 | en passant target square (only if the capture is legal) |
| 18 | fifty-move counter / 100 (capped at 1) |
| 19 | constant 1s |

**Speed** (`python scripts/benchmark_encoding.py --games 500`, 36,530 real positions, one laptop core):
`encode_board` 18 µs, `legal_move_mask` 96 µs (53 µs of it is python-chess generating legal moves),
`move_to_index` 1 µs, replaying a SAN move 26 µs. About 8,700 positions/s, so the 3.54M positions in
the 50k-game sample take ~7 minutes to encode on one core (step 4 can use several processes).

**Decisions**
- **Side-to-move perspective for both board and moves.** When Black is to move, the board is mirrored
  vertically and the colours swap roles, and Black's moves are mirrored the same way, so the network
  only ever learns "my move" and its policy head is shared between colours. Tested by checking that
  `board` and `board.mirror()` give identical piece planes and identical legal-move indices.
- **A white-to-move plane is still included.** Mirroring makes the colours look the same, but humans
  don't play them the same (opening repertoires, White's extra tempo), so the model can use it.
- **1858-move flat policy** (from→to pairs reachable by a queen or knight move, plus 66 underpromotions),
  the same size as Leela Chess Zero's, rather than AlphaZero's 8×8×73 = 4672 (most of which can never be
  legal). Queen promotion shares the plain from→to index: in any position only one piece can stand on
  the from-square, so there is no ambiguity, and `index_to_move` re-adds the queen promotion when a pawn
  reaches the last rank.
- **Castling = king moves two squares** (`e1g1`), python-chess's standard-chess convention. Chess960
  boards raise an error instead of being silently mis-encoded.
- **En passant only when the capture is legal.** python-chess sets `ep_square` after every double pawn
  push; encoding it only when a capture is possible makes identical positions encode identically.
- **No move history planes for now.** The position itself is enough to start with; history can be added
  as extra planes later without changing the move encoding.
- **Bitboards → planes with `numpy.unpackbits`** instead of looping over squares in Python.
- **`legal_move_mask` vectorized** with numpy lookup tables (121 → 96 µs per position); the rest is
  python-chess's move generator.
- **`encode_board` returns float32 by default**; `fifty_move_clock` is the only fractional plane, so the
  other 19 planes can be stored as bits/uint8 in step 4.

## Step 4: Dataset builder (done 2026-11-23)

**Built**
- `chess_engine.data.splits`: train/val/test assignment from a seeded hash of the game id.
- `chess_engine.encoding.compact`: a 99-byte stored form of a position (12 bitboards + flags + en passant
  + halfmove clock) and `planes_from_compact`, which rebuilds a whole batch of `encode_board` planes with numpy.
- `chess_engine.data.samples`: replays a game into one sample per position (`Samples`, a columnar container
  with ragged legal-move lists, `take`, `concat` and `legal_mask`).
- `chess_engine.data.shards`: `.npz` shard files (versioned, written to `.tmp` then renamed) and
  `ShardWriter`, which shuffles each shard with a fixed seed.
- `chess_engine.data.dataset_builder`: `build_dataset` (games Parquet → shards per split + `games.parquet`
  index + `manifest.json`), parallel across worker processes; the whole directory is built under `.tmp`
  and renamed when complete.
- `chess_engine.data.dataset`: `PositionDataset` reads a split and yields `Batch`es (planes, legal mask,
  target move, features), either fully in memory or one shard at a time.
- Scripts: `scripts/build_dataset.py`, `scripts/inspect_dataset.py` (decodes random samples back into
  boards and moves as a sanity check).

**One sample per position**

| Column | Content |
|---|---|
| `pieces`, `flags`, `ep`, `halfmove` | the board, compact form (decodes to exactly `encode_board`'s 20 planes) |
| `move` | policy index of the move the human played (the target) |
| `legal_count` + shared `legal_moves` | the position's legal moves (rebuilt into the 1858-entry mask per batch) |
| `rating`, `bucket`, `opp_rating` | the mover's rating and bucket, the opponent's rating |
| `clock`, `opp_clock`, `time_spent` | both players' time left before the move, and seconds spent on it |
| `base_seconds`, `increment`, `ply`, `result` | time control, move number, game result for the mover (+1/0/-1) |
| `game` | row in the dataset's `games.parquet` (game id, split, ratings, positions kept) |

**Real build** (`python scripts/build_dataset.py`, the 50k-game sample from step 2)

| Split | Games | Positions | Shards |
|---|---|---|---|
| train | 45,086 | 3,191,533 | 16 |
| val | 2,470 | 176,658 | 1 |
| test | 2,444 | 172,086 | 1 |

- All 50,000 games replayed with **0 illegal moves**, giving 3,540,277 positions, which matches step 2's count.
- **164 MB on disk** (46 bytes/position with zlib) and 189 bytes/position in memory, so the whole training
  split fits in ~0.6 GB of RAM.
- **Took 220 s** with 7 workers on an otherwise idle laptop (~16,000 positions/s). The first build, run while
  other programs kept the CPU ~95% busy, took 703 s with identical output.
- **Worker scaling is limited by the laptop's CPU**: on 5,000 games, 1 worker took 32 s, 4 took 21 s
  and 7 took 22 s. Encoding alone shows why: 37 s of CPU work on 1 worker becomes 70 s in total on 4, so each
  core runs about half as fast once several are busy. The Core Ultra 9 288V is power-limited and has only
  4 performance cores. A desktop or cloud machine with more cores should scale further.
- Loading: the whole training split (3.19M positions) loads in 2.2 s. Batches of 256 decode at
  ~130,000 positions/s (2 ms per batch), far faster than a network will train on a laptop.
- Encoding benchmark on the idle laptop (`benchmark_encoding.py --games 500`): `encode_board` 13.5 µs,
  `legal_move_mask` 42 µs, replay 27 µs per position (~18,000 positions/s per core, 2× the step-3 figures,
  which were also measured on a busy machine).
- 2,000 random test samples were checked against a fresh replay of their games: the planes, legal mask,
  target move and rating all match. The decoded boards look right in `inspect_dataset.py`.
- Positions per bucket (train): 800: 113k · 1000: 253k · 1200: 406k · 1400: 599k · 1600: 678k · 1800: 625k
  · 2000: 366k · 2200+: 152k. The lowest bucket has 6× fewer positions than the biggest. Step 6 should
  weight or resample by bucket so low ratings are not under-learned.
- Average 29.6 legal moves per position; median 2 s spent per move; 9% of positions have under 30 s on the clock.

**Decisions**
- **Split by game with a hash of `(seed, game_id)`**, not a shuffled list: every position of a game is in
  one split, re-running gives the same split, adding games never moves existing ones, and later steps
  (rating estimation on held-out games) can find the test games from their ids alone.
- **Compact boards instead of stored planes**: 99 bytes instead of 5 KB per position. Decoding is a few numpy
  operations per batch and is tested to match `encode_board` exactly on every test position.
- **Legal moves stored as lists, not masks**: ~30 int16s instead of 1858 bits per position, about 3× smaller
  and well compressed; masks are rebuilt per batch.
- **Shuffled within shards when written, then globally when training**: positions of one game are spread
  across a 200k-position shard (~2,800 games), so even shard-by-shard streaming gives well-mixed batches.
- **Clocks before the move** for both players, plus time spent on it. Lichess doesn't run the clock or add
  the increment on each side's first move, so the first two moves count as 0 s spent.
- **Every position is kept by default** (`skip_first_plies: 0`, `min_clock_seconds: 0`). The bot has to
  play openings and time scrambles like a human too; both filters are in the config for experiments.
- **The mover's rating and the opponent's rating are both stored**, plus the bucket. Buckets are also
  recomputable from the rating if the edges change.
- **Parallel encoding with ordered results**: worker processes encode batches of 500 games, results are
  collected in order with a bounded queue, so output is byte-identical for any worker count (tested)
  and memory does not grow with the number of games.
- **Shards are compressed and written on background threads** (zlib releases the GIL), so the main process
  keeps collecting worker results. Compression is ~9 s per 5,000 games on one core. On this laptop it was
  already hidden behind encoding, but it would become the bottleneck on a machine with many cores.
- **NumPy `.npz` shards** (compressed by default; `--no-compress` for faster loading) rather than
  Parquet. Samples are fixed-size numeric arrays that the training loop wants as numpy, and there is
  no per-row overhead.
- **Each dataset records its encoding** (plane names, number of moves, format version) in its manifest, and
  `PositionDataset` refuses to load a dataset built with a different encoding.

## Step 5: Model (done 2026-11-23)

**Built** (`chess_engine.model`)
- `features`: dataset batch → `ModelInputs` (board planes, mover's bucket, opponent's bucket, 5 clock
  features) and `Targets` (played move, legal mask, result as loss/draw/win).
- `layers`: `ConditionEncoder` (rating embedding + opponent embedding + clock features → MLP → one vector
  per position) and `ConditionedResidualBlock` (residual block modulated by that vector).
- `policy_map`: the 1858 vocabulary moves laid out as 73 move types × 64 from-squares (AlphaZero-style),
  so the policy head can be convolutional.
- `heads`: convolutional policy head (default), dense policy head (alternative), win/draw/loss value head.
- `network`: `RatingConditionedNet`, `build_model(cfg)`, `count_parameters`.
- `masking`: illegal moves masked out: `masked_logits`, `legal_probs` (with temperature),
  `legal_log_probs`, `policy_loss` (cross-entropy over legal moves only).
- `inference`: `MovePredictor` (`chess.Board` + rating → every legal move with its probability, plus
  win/draw/loss), `save_model` / `load_model` (weights + config + bucket edges + encoding in one file).
- `scripts/model_summary.py`: parameters per part, CPU speed, estimated epoch time.

**Architecture** (default config)

```
board planes (20x8x8) -> 3x3 conv stem (64) -> 6 residual blocks (64 channels) -> policy head -> 1858 logits
                                                  ^ FiLM in every block          -> value head  -> W/D/L
mover's bucket, opponent's bucket, clocks -> ConditionEncoder -> conditioning vector (64)
```

| Part | Parameters |
|---|---|
| condition encoder | 11,072 |
| stem | 11,648 |
| 6 residual blocks | 493,824 |
| policy head (conv) | 41,737 |
| value head | 74,771 |
| **total** | **633,052** |

**Checks**
- The convolutional head's gather is tested move by move against the raw 73-plane output, and every
  vocabulary move maps to a distinct (move type, square).
- **The network learns what it is for** (tiny models, a few seconds of training each, in `tests/test_model_learning.py`):
  - it memorizes a batch of real positions (over 90% top-1);
  - from the *same* position it learns a different move for each rating bucket, with both `add` and `film`;
  - it learns moves that depend on the opponent's rating combined with the clock;
  - with opponent/clock conditioning turned off it cannot tell those cases apart;
  - the value head learns that the higher-rated player wins.
- Untrained, the rating has no effect on the policy, by design (see decisions); every parameter receives
  gradients.
- `MovePredictor` covers every legal move, including castling, promotions and Black to move, sums to 1,
  gives the same results batched as one by one, and survives a save/load round trip.

**Speed** (`python scripts/model_summary.py --threads 4`, laptop CPU, batch 256): forward pass ~1,450
positions/s, training step ~380 positions/s, so **one epoch over the 3.19M training positions would take
~2.3 h on this laptop**. This is compute-bound (~180 MFLOP per position per training step), not overhead.
For comparison: 48 channels × 4 blocks trains at ~780 positions/s and 32 × 4 at ~1,250.
- 4 torch threads is the fastest setting here (8 is no faster: 4 performance cores).
- Channels-last memory layout gives only ~8%, and bfloat16 training is not supported by this CPU's oneDNN
  build.
- **Implication for step 6:** on the laptop, train on part of an epoch or use a smaller config for quick
  runs; the full sample (and anything bigger) belongs on a GPU (Colab), as PLAN.md anticipated.

**Decisions**
- **FiLM conditioning in every residual block** (default; `add` is available). The rating has to change
  *which* features matter, not just shift them, and putting it in every block lets it act at every depth.
  The modulation layers start at zero, so training starts from a plain ResNet and learns how much the
  rating matters; this keeps early training stable.
- **The opponent's rating and both clocks are inputs too** (both can be turned off in the config). Humans
  play differently against stronger opponents and in time trouble, and the bot needs to imitate that. At
  play time they are set from the actual game (default: equal ratings, full clocks).
- **Clock features are normalized two ways**: a fraction of the starting time *and* log-seconds, so the
  model sees both "used half my time" and "10 seconds left", which mean different things in 3+0 and 5+3.
- **Separate learned embedding per bucket** (8 × 32 numbers): simple, and the training data in every bucket
  is plentiful. Neighbouring buckets are not forced to be similar; that can be revisited if low-data
  buckets look noisy.
- **Convolutional policy head** (73 move types per square, gathered to the 1858 moves): 42k parameters instead
  of 3.8M for a dense head, weights shared across squares, and the spatial structure is kept. The dense
  head is still available (`policy_head: fc`) for comparison in step 7.
- **Value head included** (win/draw/loss for the mover, reading the conditioning too). It is an
  auxiliary training target that helps the trunk learn what matters in a position, and it will be useful for
  game review. Step 6 sets its loss weight.
- **The network outputs unmasked logits**; masking is a separate function, applied identically in the loss,
  in sampling and in inference. Illegal moves get the smallest finite value (not `-inf`), so nothing turns
  into NaN, also in float16.
- **Model files are self-describing and safe**: weights + config + bucket edges + encoding info, loaded with
  `weights_only=True` (an untrusted file cannot run code), and rejected if the encoding differs.

## Step 6: Training pipeline (done 2026-11-24)

**Built** (`chess_engine.training`)
- `device`: device choice (CUDA > MPS > CPU), seeding of every random generator, CPU threads, mixed precision
  (bf16 or fp16 on GPUs, fp32 on CPU).
- `schedule`: linear warmup, then constant / cosine / linear decay to `min_lr_fraction`, as a pure function of the step.
- `balancing`: rating-bucket weights `(n_b / mean)^-power`, normalized so the average weight per position is 1.
- `order`: the epoch's position order from `(seed, epoch)` only: a shuffle, or resampling by bucket.
- `loader`: dataset split -> `TrainBatch` tensors, decoded ahead on a background thread (pinned memory on CUDA).
- `losses`: weighted cross-entropy of the human move over the legal moves (label smoothing over legal moves
  only) + `value_loss_weight` x win/draw/loss cross-entropy.
- `metrics` / `validation`: running means, top-1/3/5 and value accuracy per rating bucket on fixed validation positions.
- `checkpoint`: model + optimizer + scheduler + grad-scaler + counters, written atomically, loaded with
  `weights_only=True`, newest `keep_checkpoints` kept.
- `run_log`: one directory per run (config snapshot, `run.json`, crash-safe `metrics.jsonl`).
- `train`: `Trainer` (validation every `eval_every_steps` and at each epoch end, `best_model.pt` export,
  checkpoints, resume, stop on `max_steps` / `max_minutes` / Ctrl+C) and `history` (curves from the log).
- `chess_engine.plotting`: the shared chart style for report PNGs.
- Scripts: `scripts/train.py`, `scripts/plot_training.py`. Config: the `training:` section, `configs/laptop.yaml`.
- Tests (about 100 new): every module, plus whole-pipeline checks: training lowers the loss and saves a usable model;
  **a run paused mid-epoch or at an epoch boundary and resumed gives bit-identical weights** to an uninterrupted
  run; and games -> dataset -> `Trainer` -> saved model learns that low-rated players open 1.e4 and high-rated
  ones 1.d4 from the identical start position, with both balancing modes.

**Reference run** (`python scripts/train.py --config configs/laptop.yaml --run-name laptop_64x6`, the default
64x6 model, 633k parameters, on the laptop CPU with 4 threads)

| | |
|---|---|
| Training | 10,000 steps x 256 = 2.56M positions (80% of one epoch of the 50k-game sample) |
| Schedule | AdamW, peak learning rate 1e-3 after 500 warmup steps, cosine decay to 5e-5 |
| Balancing | loss weights, power 0.5 (800-999 positions weigh 1.95, 1600-1799 positions 0.80) |
| Speed | 290-500 positions/s, about 2 hours of computing time |
| Sessions | 3: stopped by the time limit at step 1,969, by the session ending at step ~3,100 (resumed from step 3,000) |
| Validation (20k positions) | **top-1 41.4%, top-3 68.6%, top-5 79.6%**, move log-loss 1.931, result guessed 60.1% |
| Best model | the last step: validation loss improved at every check from step 2,000 on |

![Training curves](reports/training/laptop_64x6.png)

| Validation, step 10,000 | 800-999 | 1000-1199 | 1200-1399 | 1400-1599 | 1600-1799 | 1800-1999 | 2000-2199 | 2200+ |
|---|---|---|---|---|---|---|---|---|
| top-1 | 39.8% | 40.6% | 42.0% | 41.6% | 42.2% | 41.8% | 40.1% | 37.8% |
| top-5 | 78.2% | 78.6% | 79.7% | 79.3% | 80.7% | 79.8% | 79.4% | 77.0% |

- **No overfitting, and not converged:** training and validation loss lie on top of each other, and validation
  loss was still falling at the end (2.15 -> 2.13 over the last 2,000 steps, at a tiny learning rate). Less than
  one epoch of 50k games is the limit here, not the model: more data and steps (the GPU config) should keep improving it.
- **The rarest buckets are the hardest:** 2200+ (4.8% of the data) is lowest at 37.8% and 800-999 (3.5%) next.
  Balancing gives them 1.7-2x weight per position, but they still see far fewer positions. The step-7 evaluation
  looks at this on the test set with confidence intervals.
- Validation top-1 rose 32.1% (step 1,000) -> 35.0% (2,000) -> 38.2% (4,000) -> 40.0% (7,000) -> 41.4% (10,000).

**Decisions**
- **The data order is a function of `(seed, epoch)`**, so a checkpoint only needs the step counter to rebuild
  the exact batches still to come; there is no data-loader state to save. Together with checkpointing the
  optimizer, scheduler, grad scaler and RNG, a resumed run is bit-identical to an uninterrupted one (tested).
  This mattered in practice: the reference run was resumed twice.
- **A background decoding thread instead of DataLoader worker processes.** A batch decodes in ~2 ms, while a
  training step takes ~700 ms on this CPU, so one thread is plenty. Worker processes would each need a copy of the
  0.6 GB in-memory split, and starting processes is slow on Windows.
- **Bucket balancing by loss weights, power 0.5** (default). Power 1 would weigh an 800-999 position 3.5x;
  0.5 is a middle ground between "as in the data" and "every bucket equal", and normalizing the weights to an
  average of 1 keeps the loss scale and learning rate unchanged. Resampling (`sample`) is available; it changes
  which positions are seen rather than how much each counts.
- **No weight decay on embeddings, biases or batch-norm parameters.** Decaying a rating embedding would pull a
  rarely seen bucket towards "no rating" between its updates.
- **The best model is chosen by validation loss, not top-1.** The bot samples from the probabilities (step 8), so
  how well the whole distribution fits matters more than the favourite move alone.
- **Validation uses the first 20,000 validation positions**, always the same ones, so every check in every
  run is comparable; a pass takes ~15 s.
- **`max_minutes` counts wall-clock time of the session.** The first session lost three hours while the laptop
  slept and stopped at step 1,969 instead of 10,000. The resulting checkpoint made that harmless.
- **The first Ctrl+C stops at the end of the current step** (checkpoint + final model); the second aborts. A
  plain KeyboardInterrupt could land between the optimizer step and the step counter and save an inconsistent state.
- **Mixed precision only on GPUs** (`auto`): bf16 training is not supported by this CPU's oneDNN build, and
  fp16 on CPU is slower than fp32.
- **Tests train real (tiny) models on real (tiny) datasets**, with 2 torch threads and no worker processes, so
  the ~100 training tests take about 2 minutes.

## Step 7: Evaluation + baselines (done 2026-11-24)

**Built** (`chess_engine.eval`)
- `positions`: a 64-bit key per position (pieces, side to move, castling, legal en passant; move counters
  ignored) and boards rebuilt from stored samples.
- `predictions`: one pass of a model over a split -> a per-position `PredictionTable` (rank and probability of
  the human move, top-5 moves, entropy, win/draw/loss), saved as `.npz`; also accumulates a reliability
  histogram over every legal move. It can tell the model any rating instead of the real one.
- `move_matching`: top-1/3/5, log-likelihood and perplexity per rating bucket; breakdowns by game phase, the
  mover's clock and the number of legal moves.
- `bootstrap`: confidence intervals that resample whole games (also for paired differences).
- `baselines`: most common move in that position in the training games (overall, or at the same rating), with a
  random legal move where the position is new; random legal move (exact `1/legal moves`).
- `stockfish_baseline`: Stockfish's best move on a seeded sample of test positions, cached by depth + FEN.
- `cross_rating`: accuracy of the model told rating *m* on players of real rating *p*, and the best single rating
  for everyone (fixed-rating baseline).
- `calibration`: reliability tables and expected calibration error for every legal move, for the top move, and
  for the value head's expected score.
- `plots`, `report`, `evaluate` (the whole pipeline), `compare` (models on the same positions, paired intervals).
- Scripts: `scripts/evaluate.py`, `scripts/compare_models.py`. Config: the `evaluation:` section.
- Stockfish 19 installed (`winget install --id Stockfish.Stockfish`); the step-1 detection found it with no setup.
- Tests (about 60 new): every module against hand-computed values and direct recomputation, a fake UCI engine
  that plays the first legal move, a real-Stockfish mate-in-one, and the full pipeline end to end.

**Results** (`python scripts/evaluate.py laptop_64x6`: the step-6 model on the 172,086 positions of the 2,444
test games, 8.7 minutes; full report: [reports/eval/laptop_64x6_best_model/report.md](reports/eval/laptop_64x6_best_model/report.md))

![Top-1 accuracy by rating](reports/eval/laptop_64x6_best_model/accuracy_by_rating.png)

| Predictor | Top-1 (all test positions) |
|---|---|
| **model** | **41.7%** (95% CI 41.4-42.0); top-3 68.6%, top-5 79.6%, perplexity 6.8 of 29.7 legal moves |
| model told one rating for everyone (best: 1600-1799) | 42.0% (on 40,000 positions, where the model told the real rating also scores 42.0%) |
| Stockfish 19, depth 10 | 37.6% on 10,000 sampled positions (the model: 42.3% on the same ones) |
| most common move in the training games (opening book) | 12.6% (knows 14.4% of positions: 47.6% there vs. the model's 47.9%) |
| random legal move | 6.3% |

| Rating | 800-999 | 1000-1199 | 1200-1399 | 1400-1599 | 1600-1799 | 1800-1999 | 2000-2199 | 2200+ |
|---|---|---|---|---|---|---|---|---|
| model | 41.2% | 41.9% | 41.9% | 41.6% | 42.2% | 41.9% | 40.9% | 40.2% |
| model, Stockfish's sample | 41.3% | 42.6% | 42.9% | 42.1% | 42.4% | 43.0% | 41.9% | 39.3% |
| Stockfish (356-2,093 positions) | 32.6% | 32.1% | 36.0% | 36.7% | 38.6% | 38.6% | 41.6% | 42.2% |

- **The model predicts human moves better than Stockfish, by the most where players are weakest:** 9-10 points
  at 800-1199, even at 2000-2199, and Stockfish ahead at 2200+ (42.2% vs. 39.3% on 517 positions, about +-4 points
  of noise). Stockfish's match rate climbs steadily with rating, as expected: strong players play the engine
  move more often. This is the gap a human-like model exists to fill.
- **Rating conditioning barely works yet.** Telling the model each player's real rating is no better than one
  rating for everyone (42.0% vs. 42.0%). The cross-rating matrix is nearly flat: the only clear effect is for
  2200+ players, predicted at 41.7% when the model is told "2200+" and 38.3% when told "800-999"; for players
  under 1800 the rating the model is told moves accuracy by under 1 point. The rating is used (2200+ shows it),
  but weakly. Likely causes: training stopped at 80% of one epoch of 50k games (validation loss was still
  falling), the FiLM layers start at zero so the rating has to earn its influence, and imitating *this* rating
  rather than "a typical human" is a small extra signal that needs much more data per bucket. This is the main
  thing to fix before the Elo dial (step 11) can work: train longer on more games (GPU), and check the matrix again.
- **Probabilities are well calibrated** (expected calibration error 0.0007 over all 5.1M legal-move predictions,
  0.010 for the top move), which matters because the bot will sample from them.
- **The model has learned the openings:** on the 14% of test positions that also occur in training games it matches
  the human move as often as the book of those games does (47.9% vs. 47.6%). Accuracy is highest in the opening
  (45.6% for moves 1-10), lowest in the middlegame (38.8% for moves 26-40), and drops as the number of legal
  moves grows (63% with up to 10, 35% with over 40). Time pressure changes little (41.0% under 15 s vs. 42.3% over 2 min).
- The value head guesses the game result from a position 61.3% of the time (draws are 5% of results) with a
  well calibrated expected score (calibration error 0.008).

**Decisions**
- **Held-out test split only.** Model selection used the validation split, so the test games were never looked at
  before this evaluation.
- **Confidence intervals resample whole games**, not positions: positions of one game share a player and an
  opening, so treating them as independent would make intervals too narrow (a test shows game-correlated data gets
  a 4x wider interval). Model-vs-baseline differences use paired intervals on the same positions.
- **The most-common-move baseline falls back to a random legal move** for positions not in the training games, and
  its coverage is reported, because an opening book is only meaningful where it has an entry.
- **Stockfish at depth 10 on a 10,000-position seeded sample** (3.5 minutes): depth 10 is far stronger than any
  human here, and the first run with 2,000 positions gave only 90-415 positions per rating, too few for a per-rating
  trend. Answers are cached by depth + FEN in `data/cache/`, so other models reuse them.
- **The fixed-rating baseline is the same network** told one rating for everyone, so the comparison isolates what
  rating conditioning adds; the cross-rating matrix shows the same thing per rating group.
- **Calibration over every legal move** is accumulated during the prediction pass as a histogram: 5.1M
  move probabilities would be too many to store.
- **Reports are committed** (`reports/eval/<run>_<model>/`: `report.md`, `results.json`, four charts) with paths
  relative to the project; the 10 MB `predictions.npz` next to them is git-ignored and can be regenerated.
- **Charts use one fixed colour per predictor** (the model is always blue) and a light-to-dark ramp for rating
  buckets, from `chess_engine.plotting`.

## Step 8: Bot move selection + CLI (done 2026-11-24)

**Built** (`chess_engine.bot`)
- `sampling`: the bot's probabilities from the model's: filters (`top_k`, `top_p`, `min_prob`, never removing the
  likeliest move), then `temperature` (`p^(1/T)`; 0 = always the likeliest move).
- `player`: `BotPlayer.choose_move(board, opp_rating, clocks, time control)` returns the move, the model's probability
  for it, the chance the bot had of choosing it, every candidate and the win/draw/loss estimate; `load_bot` builds
  one from the config (`bot:` section) or a model file; ratings 400-3000 are accepted.
- `game`: `Game` with SAN/UCI input (a bare `e7e8` promotes to a queen), checkmate / stalemate / insufficient
  material, threefold repetition and fifty-move draws applied automatically, resignation, time forfeit (a draw if the
  opponent cannot mate), takebacks, move list and PGN.
- `clock`: `ChessClock` / `TimeControl` (`3+2`), clocks start after both first moves and add the increment, as on
  Lichess; the time source is injectable for tests.
- `cli`: `TerminalGame`, the terminal game loop (board with the last move marked, Unicode pieces when the terminal
  can show them, `help` / `undo` / `flip` / `moves` / `resign` / `quit`, clocks, optional bot "thinking").
- `selfplay`: bot-vs-bot games and match scores with intervals and an Elo estimate.
- Scripts: `scripts/play.py` (play the bot), `scripts/bot_match.py` (bots of different ratings play each other).
- Tests (41 new + 4 script tests): sampled moves follow the adjusted probabilities, seeded bots repeat, the rating
  and clocks reach the model, every game ending, clock arithmetic with a fake time source, whole scripted terminal
  games (including a time forfeit), and the scripts with a small model file.

**Playing it** (`python scripts/play.py --rating 1200 --show-thinking`, the step-6 model): the bot opens like a
club player (1. e4 e5 2. Nf3 Nc6, the moves 1200s choose 48% and 69% of the time) and sometimes plays the
less common moves they also play, e.g. 3. Bc4 h6, a move players rated ~1200 choose 6% of the time.

**Bot vs. bot** (`python scripts/bot_match.py --ratings 900 1500 2100 --games 40`, no clocks, colours alternating,
about a minute per 40 games)

| Pairing | Result for the higher-rated bot | Score (95% interval) | Elo difference |
|---|---|---|---|
| 1500 vs. 900 | +8 =23 -9 | 48.8% (39-59%) | -9 |
| 2100 vs. 1500 | +9 =23 -8 | 51.2% (41-61%) | +9 |
| 2100 vs. 900 | +10 =30 -0 | **62.5% (56-69%)** | **+89** |

- **The rating dial works only at the extremes so far**, exactly as the step-7 cross-rating matrix predicted: the 2100
  bot never lost to the 900 bot, but 600-point gaps in the middle make no measurable difference. The model needs
  more training before the dial is useful (step 11 measures it properly, also against Stockfish levels).
- **Most games end in draws by stalemate or bare kings** (10 stalemates and 11-18 insufficient-material draws per
  40 games). The bots imitate human moves but never resign, and human blitz games that reach a won endgame usually
  end by resignation or on time, so the model has seen few endgames played out to mate. A resignation rule (e.g.
  from the value head) would make bot games more human; it belongs with the adaptive features later.

**Decisions**
- **Default: play moves exactly as often as humans of that rating do** (`temperature: 1`). That is what makes the bot
  human-like, mistakes included; `temperature < 1` makes it play its rating's *typical* move more often, and 0 makes
  it deterministic (strongest, least human). Step 11 will measure how temperature moves its strength.
- **Filters before temperature, and the likeliest move always survives**, so no combination of settings can leave the
  bot without a move, and `min_prob` refers to the model's own probabilities, not to sharpened ones.
- **The bot is told the opponent's rating and both clocks**, so a bot in time trouble plays like a human in time
  trouble. In untimed games both sides are told they have the full base time (3+0 by default).
- **Draws by repetition and the fifty-move rule end the game when they happen**, as on Lichess, not one move early
  as python-chess's `claim_draw` would; a game against the bot cannot go on forever.
- **Game and clock logic live in the library, not the script**, so the API (step 9) and the web UI (step 10) reuse
  `Game`, `ChessClock` and `BotPlayer` unchanged.
- **The bot is charged its real thinking time** on the clock (a few milliseconds per move); simulating human
  thinking time is not part of the model yet.

## Step 9: Backend API (done 2026-11-24)

**Built** (`chess_engine.api`)
- `schemas`: request and response bodies (pydantic) with validation: rating 400-3000, colour, time control (`3+2`),
  sampling overrides, a legal starting FEN; responses give moves in both UCI (for a board widget) and SAN.
- `store`: in-memory games under random 16-character ids; games idle for `idle_minutes` are dropped, and at
  `max_games` the least recently used one makes room; thread-safe.
- `service`: `GameService`, the game logic without HTTP: create (the bot opens if it has White), play a move (with
  the bot's reply in the same call by default), bot move, resign, takeback, PGN, and server-side clocks (flag fall
  checked on every request, both clocks passed to the bot).
- `app`: `create_app`, the FastAPI app; the model is loaded once at startup.
- Script: `scripts/serve.py` (uvicorn). Config: the `api:` section. Dev dependency: `httpx` (FastAPI's test client).
- Tests (about 40 new): validation, the store's expiry and cap with a fake time source, the service, and every
  endpoint over HTTP with a small in-memory model, including a game to checkmate, a time forfeit, takebacks,
  CORS and the error format.

**Endpoints** (all under `/api`, JSON; interactive docs at `/docs`)

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | status, model file, games in memory |
| POST | `/api/games` | start a game: `rating`, `color` (white/black/random), `your_rating`, `time_control`, `temperature`, `top_k`, `top_p`, `seed`, `fen` |
| GET | `/api/games/{id}` | the state: FEN, turn, moves (SAN + UCI), legal moves, clocks, outcome, the bot's last move with its candidates |
| GET | `/api/games/{id}/legal-moves` | the side to move's legal moves |
| POST | `/api/games/{id}/moves` | `{"move": "e4"}`; the bot replies in the same response unless `"reply": false` |
| POST | `/api/games/{id}/bot-move` | the bot plays (after a move sent with `"reply": false`) |
| POST | `/api/games/{id}/resign` | you resign |
| POST | `/api/games/{id}/takeback` | undo your last move and the bot's reply (untimed games) |
| GET | `/api/games/{id}/pgn` | the game as PGN |

Errors always look like `{"error": "<code>", "detail": "<message>"}`: 404 `game_not_found`; 409 `game_over`,
`not_your_turn`, `not_bots_turn`, `nothing_to_take_back`, `timed_game`; 422 `illegal_move`, `invalid_request`.

**Smoke test** (`python scripts/serve.py`, the step-6 model, a 5+0 game at rating 1200 over curl): the server
starts in a few seconds, each move round trip with the bot's reply takes well under a second on the laptop CPU,
the clocks run (the bot spends ~0.05 s per move), and the bot's candidates come back with every reply
(after 1. e4: e5 48%, c5 11%, d5 11%).

**Decisions**
- **One model for the whole server, one `BotPlayer` per game.** Loading the model takes a few seconds and ~10 MB of
  memory; each game only needs its own rating, sampling settings and random generator.
- **The bot replies in the same request by default** (`reply: true`), so a client needs one round trip per move;
  `reply: false` + `/bot-move` lets a UI show your move first and then ask for the bot's.
- **Game logic in a service class, not in the route functions**, so it is tested without HTTP and the routes stay
  one line each. The terminal game (step 8) and the API share `Game`, `ChessClock` and `BotPlayer`.
- **Clocks live on the server** and a flag fall is checked on every request, so a client cannot cheat or forget
  the time; timed games do not allow takebacks (the clocks would need rewinding).
- **Games are in memory only.** This is a local, single-user server; finished games are kept by saving their PGN.
  Ids are random (`secrets.token_urlsafe`) so one game cannot be guessed from another.
- **Local by default** (`127.0.0.1`) with CORS limited to the local origins the web UI (step 10) will use.
- **`httpx` for the test client.** Starlette 1.10 prints a deprecation warning suggesting a package named `httpx2`
  instead; that package was not installed (it is new and was not vetted), so API tests show one harmless warning.

## Step 10: Web UI for playing (done 2026-11-24)

**Built** (`web/`, served by the step-9 app at `/`)
- `index.html` + `css/style.css`: the play page: board with both players' names and clocks, a new-game form (bot
  rating 800-2400, side, time control), the move list, Flip / Take back / Resign, and a panel showing what players
  of the bot's rating chose in the position before its last move (with the probability bars). Colour tokens with a
  dark mode; the board keeps classic wood colours in both; it fits a phone (checked at 375 px) and a desktop.
- `js/board.js`: a dependency-free chessboard: renders a FEN in either orientation with coordinates, last-move and
  check highlights; moves by click (piece, then target) or drag (mouse, pen, touch); shows legal targets; asks
  which piece to promote to. It does not know the rules: the legal moves come from the server.
- `js/api.js`: the API calls, with server errors turned into readable messages.
- `js/app.js`: the page logic: start a game (your move shows at once, then the bot's reply), clocks counted down
  locally from the server's time (red under 20 s; at zero the page asks the server, which ends the game), result
  banner with Download / Copy PGN and New game, resign with a confirming second click, takeback (untimed games),
  the game id in the URL (`#game=<id>`) so a reload continues the game, remembered settings, `f` / `Esc` keys.
- `tests/`: the page's own tests, run by pytest in headless Chrome / Edge (`tests/test_web_js.py`, skipped
  without a browser): 12 board unit tests, and 19 end-to-end tests that load the real page against the real
  FastAPI app (small model) on a local port: starting games as White and Black, clicking and dragging moves,
  the bot's replies, clocks, flag checks, resign, takeback, checkmate, resume from the URL, errors.

![The play page](reports/web/play_page.png)

**Checked by looking at it** (headless-Chrome screenshots of real games on the step-6 model), which found and fixed
three bugs the first tests missed: the promotion overlay's dark backdrop always covered the board (a `display`
rule overrode the `hidden` attribute), the candidate-move bars were empty (inline spans ignore `width`), and the
keyboard handler failed on key events aimed at the page itself. Each now has a regression test. The tests also
caught square colours being swapped (a1 must be dark).

**Decisions**
- **Plain HTML, CSS and JavaScript modules, no build step and no libraries.** The page is about 1,000 lines in total; a
  chessboard library would bring a licence to check, a CDN or vendored files, and code that duplicates what
  the server already knows (legal moves). The board renders Unicode chess symbols, so there are no image files.
- **The server is the single source of truth.** The page never decides legality, results or time: it shows the
  last state from the API and sends what the player does. Clocks tick locally only for display.
- **Your move is shown before the bot answers** (`reply: false`, then `/bot-move`), so the board responds
  instantly even if the bot takes a moment.
- **Served by the API app at `/`**, so page and API share one origin (no CORS needed) and one command
  (`python scripts/serve.py`) runs everything.
- **Testing in a real browser without Node.js:** pytest serves the page and the API and reads the results from
  headless Chrome's DOM; screenshots were used to look at the result (headless Chrome will not go below a 504 px
  viewport, so phone width was checked inside a 375 px iframe).

## Step 11: Elo dial validation (done 2026-11-24)

**Built** (`chess_engine.eval`)
- `players`: one interface for match players: `BotAgent` (the human-like bot) and `StockfishPlayer` (Stockfish 19
  limited with `UCI_LimitStrength` / `UCI_Elo`, one process kept open), plus a `Judge` (full Stockfish at a fixed
  node count) that evaluates positions.
- `arena`: one game between any two players; the judge ends clearly decided games (one side ahead by 800 centipawns
  for 8 plies in a row) and decides games that reach the move limit.
- `elo_validation`: the schedule (every bot setting against every Stockfish level, and bot against bot), a
  resumable JSON-lines game log, and `analyze` (scores per pairing, measured strength per dial setting).
- `elo_fit`: maximum-likelihood Elo ratings anchored to the Stockfish levels, bootstrap intervals (games resampled
  within each pairing), rank correlation, Elo per dial point and the chance each step up is really stronger.
- `elo_report`: the dial-vs-measured chart, the score matrix and the Markdown report.
- Script: `scripts/elo_validation.py` (run or resume, then report; `--analyze-only`). Config: `elo_validation:`.
- Tests (about 30 new): scripted players and judges for every adjudication rule, the fit recovering known ratings
  from simulated games, resuming an interrupted log, and the script end to end with a fake engine.

**Results** (`python scripts/elo_validation.py`, the step-6 model, bots at 800/1100/1400/1700/2000/2300 sampling at
temperature 1; 460 games in 29 minutes; full report:
[reports/elo/laptop_64x6_best_model/report.md](reports/elo/laptop_64x6_best_model/report.md))

![Dial vs. measured strength](reports/elo/laptop_64x6_best_model/dial_vs_measured.png)

| Dial | 800 | 1100 | 1400 | 1700 | 2000 | 2300 |
|---|---|---|---|---|---|---|
| measured (Stockfish scale) | 311 | 319 | 656 | 912 | 833 | 981 |
| 95% interval | -49 to 496 | 13 to 495 | 431 to 793 | 726 to 1043 | 660 to 938 | 821 to 1116 |
| score vs. Stockfish 1320 | 0% | 0% | 0% | 10% | 5% | 10% |
| score vs. the next setting up | 48% | 10% | 18% | 60% | 30% | |

- **Strength does rise with the dial** (rank correlation 0.94; about 49 Elo of measured strength per 100 points on the
  dial), but in steps, not smoothly. 1100 -> 1400 (+337) and 1400 -> 1700 (+256) are clear in every bootstrap
  resample, and 2000 -> 2300 (+148) in 99%. 800 and 1100 play alike (+8), and 2000 measured *below* 1700 (-78; the
  1700 bot won their match 12-8). This matches the step-7 cross-rating finding: the model separates ratings
  mainly at the ends and around the middle of its range.
- **The bots are far weaker than Stockfish's weakest setting.** Even the 2300 bot scored 10% against Stockfish 1320
  (50 ms per move), and every bot lost every game to Stockfish 1900. So the absolute numbers are extrapolated from
  lopsided scores and mean little; the bot-vs-bot games carry the real information. Stockfish's UCI_Elo scale is
  also not the Lichess blitz scale (it was calibrated against engines at longer time controls). Two reasons the
  bots are weak in absolute terms: at temperature 1 they play the occasional rare move humans play (the mistakes
  included), and a 42%-move-match model after 2 hours of CPU training is still far from human-level understanding.
- **85% of games were decided by the judge**: without adjudication most would have dragged on (the bots never
  resign), which step 8 already showed.

**Decisions**
- **Stockfish levels as fixed anchors, plus bot-vs-bot games.** Anchors put every bot on one known scale; neighbouring
  bots playing each other measure the dial directly, which turned out to be the informative part.
- **A judge instead of resignation rules inside the bot.** The bot imitates humans move by move; deciding when a game is
  lost is a measurement concern here, so it lives in the arena, not in `BotPlayer`.
- **Maximum likelihood with a weak prior**, because whitewashes (0/20) would otherwise push ratings to infinity; the
  prior (800 Elo wide) only matters for those players, whose intervals stay wide.
- **Every game is logged as it finishes**, with a recovery from half-written lines, so a 30-minute run survives
  interruptions (the log is committed as the raw evidence next to the report).
- **What this means for the project:** the dial works enough to give clearly different opponents at 1100, 1400,
  1700 and 2300, but not a smooth 100-point resolution. The fix is the same as step 7's: a model trained longer on
  more games (the GPU config), then re-run this check (`python scripts/elo_validation.py`, ~30 minutes).

## Step 12: Rating estimation (done 2026-11-24)

**Built** (`chess_engine.eval`)
- `rating_estimation`: per-move log-likelihood at every rating bucket in one batched model pass; bucket centres
  (900, 1100, ..., 2300) interpolated to a 600-2800 grid; a prior from the training players' rating distribution
  (smoothed, with a 1% uniform floor) or flat; a tempered posterior summarized as mean, median and a central range;
  `estimate_rating` for one or several games of a player (their evidence adds up).
- `player_games`: one player's moves from PGN text (by name or colour), with the positions, the opponent's rating,
  both clocks before each move (from `[%clk]`) and the time control.
- `rating_eval`: per-move likelihoods for every held-out position at every bucket, grouped into player-games (one
  side of one game); estimates and scores (error, bias, range coverage) against two baselines; fitting the
  temper on validation games; convergence with the number of moves.
- `rating_report`: three charts and the Markdown report.
- Scripts: `scripts/estimate_rating.py` (PGN -> estimate with a range), `scripts/evaluate_rating_estimation.py`.
- Tests (about 40 new): the maths against hand-computed cases, the likelihoods against the predictor, PGN reading
  (names, colours, clocks, custom positions, broken games), synthetic players with known ratings (including
  correlated moves, which the temper must correct), and both scripts.

**Results** (`python scripts/evaluate_rating_estimation.py`: the step-6 model on 4,888 player-games from the
2,444 test games, one game per estimate, 35 moves on average; scoring both splits at 8 ratings took 33 minutes,
cached afterwards; full report: [reports/rating/laptop_64x6_best_model/report.md](reports/rating/laptop_64x6_best_model/report.md))

![Estimated vs. true](reports/rating/laptop_64x6_best_model/estimated_vs_true.png)

| | Mean error (Elo) |
|---|---|
| **estimate from the moves of one game** | **253** (median 213, bias +23) |
| guess the average rating (1629) | 286 |
| guess the opponent's rating | **61** |

| True rating | 800-999 | 1000-1199 | 1200-1399 | 1400-1599 | 1600-1799 | 1800-1999 | 2000-2199 | 2200+ |
|---|---|---|---|---|---|---|---|---|
| error | 566 | 434 | 293 | 176 | 125 | 190 | 318 | 535 |
| bias | +566 | +434 | +280 | +109 | -32 | -176 | -318 | -535 |
| inside the 80% range | 18% | 50% | 79% | 95% | 98% | 90% | 66% | 12% |

- **The estimate barely moves away from the middle.** It beats "everyone is average" (253 vs. 286 Elo) and points in
  the right direction, but an 800 player is estimated ~570 too high and a 2200+ player ~540 too low. The cause is
  the one steps 7 and 11 found: the model's move probabilities change little with the rating it is given, so a
  game's moves carry little evidence about the rating and the prior dominates. More moves hardly help (269 Elo
  after 5 moves, 253 after a whole game), which says the same thing.
- **The opponent's rating is a far better guess (61 Elo)**, because Lichess pairs players of similar strength.
  The estimate deliberately does not use it as evidence (it answers "what do these moves say?"), but when it is
  known it is the better answer.
- **The ranges are honest on average** (80% ranges contain the true rating 79% of the time with a temper of 1.19)
  but not per rating: too narrow at the extremes (18% at 800-999), too wide in the middle (98% at 1600-1799),
  again because the evidence is weak and the prior pulls towards the middle.

**Decisions**
- **Bayesian estimate on a fine rating grid**, interpolating between the 8 bucket centres: it gives a range, not just a
  number, combines any number of games by adding log-likelihoods, and handles a prior cleanly.
- **The prior is the training players' rating distribution** (not flat): with weak evidence it is the honest starting
  point, and it is what makes the estimate beat the average baseline at all. Flat is available (`prior: flat`).
- **The opponent's rating is a model input, not evidence about the player.** When the PGN has it, the model is told it
  (it changes what humans play); otherwise the opponent is assumed to be as strong as each candidate rating.
- **A fitted temper instead of trusting the raw sum.** Moves of one game are correlated (one opening, one style), so
  the summed log-likelihood overstates the evidence; dividing it by a temper chosen on validation games makes the
  stated range coverage true on held-out games. Here the fitted value is small (1.19) because there is little
  evidence to overstate.
- **Honest baselines in every table**, so a weak result is visible as weak.
- **What would fix it:** the same as for the dial: a model whose predictions depend more on the rating (more training
  data and steps, possibly a stronger rating signal in the architecture), then re-running
  `scripts/evaluate_rating_estimation.py`.

## Step 13: Game import (done 2026-11-24)

**Built** (`chess_engine.data.game_import`)
- Pasted PGN -> `ImportedGame`s: players, ratings, result, date, time control, speed (Chess.com's `600` and daily
  `1/86400` included), rated flag, link, a stable id (Lichess game id, Chess.com game number, or a hash), the PGN
  with its `[%clk]` clocks. Non-standard variants (Chess960, ...) and duplicates are dropped.
- `fetch_lichess`: `GET /api/games/user/{name}` as PGN with clocks; speed and rated filters passed to the API.
- `fetch_chesscom`: the monthly archives (`/pub/player/{name}/games/archives`) from newest to oldest until enough
  games pass the filters; standard chess only; only archive links on the Chess.com API host are followed.
- `HttpClient`: retries on network errors, HTTP 429 and 5xx with exponential backoff, honours `Retry-After`,
  turns 404 into "no such player"; a generic `User-Agent` that names the software, never the user.
- Username validation per site, which also guarantees a name can never change the URL it is put into.
- `import_games` (one entry point, config defaults, the same filters for every source), `ImportCache` (identical
  online imports reused for `cache_minutes`, on disk under `data/imports/`), `player_side`, `pgn_text`.
- Script: `scripts/import_games.py` (listing + saved PGN; `--estimate` runs the step-12 rating estimate on the
  player's own moves). API: `POST /api/import/pgn`, `GET /api/import/{lichess|chess.com}/{username}`,
  `POST /api/rating-estimate` (PGN + player name or colour -> estimate and range, per game too).
- Tests (about 40 new): a local fake API server (`tests/fake_api.py`) stands in for both sites: query parameters,
  headers, retries, `Retry-After`, 404 / 403 / 503 handling, archive order and filters, the foreign-link guard,
  the cache's expiry, the script and every endpoint. No test touches the internet.

**Live check** (3 recent games each from well-known public accounts, generic User-Agent): Lichess worked
(`python scripts/import_games.py --lichess DrNykterstein --max 3` listed three blitz games with ratings and
clocks). **Chess.com answered 404 ("no such player") for an account that exists**, so the Chess.com import is
tested against the fake server only, and why the real API refused this request is still open. It may treat
unfamiliar clients differently; their API documentation asks for a `User-Agent` with contact details, which this
project deliberately does not send. Try it with your own username (`--chesscom <name>`); if it fails the same way,
adding a contact address to `USER_AGENT` in `game_import.py` is the likely fix.

**Decisions**
- **One `ImportedGame` shape for every source**, carrying the original PGN, so later steps (review, rating estimate)
  read a single format.
- **Filters are applied in the request where the site supports it** (Lichess `perfType`, `rated`) and again locally,
  so pasted PGN, Lichess and Chess.com behave the same.
- **Bounded, polite fetching:** a game limit, at most 12 Chess.com monthly archives, retries with backoff that
  honour `Retry-After`, and a cache so repeated imports do not hit the sites.
- **Usernames are validated before any request**, both to give a clear error and so a crafted name cannot reach
  another path on the API.
- **Only the software is named in requests**, never the user, as the project's privacy rule requires.

## Step 14: Game review engine (done 2026-11-25)

**Built** (`chess_engine.review`)
- `scoring`: Lichess's formulas: win % from centipawns (`50 + 50(2 / (1 + e^(-0.00368 cp)) - 1)`, capped at +-1000
  cp, mates 100 / 0), move accuracy (`103.17 e^(-0.0435 * win % lost) - 3.17`, +1, clamped), and game accuracy (the
  mean of a volatility-weighted mean and the harmonic mean of the move accuracies).
- `classify`: best (the engine's move, or at most 2 win-% points lost) / good / inaccuracy (10+) / mistake (20+) /
  blunder (30+), with symbols and PGN NAGs.
- `engine`: `StockfishAnalyzer` (fixed depth, 3 lines per position, positions cached; finished games scored
  without the engine).
- `analyzer`: `review_game` analyses every position once and judges each move by the mover's win chance with the
  best move against after the move played (the played move's own line when the engine considered it); per-side
  summary (accuracy, average centipawn loss, moves per class); key moments (the 5 biggest losses, in game order,
  with a one-line explanation and the better move); eval-graph data; JSON round trip.
- `annotate`: annotated PGN (`[%eval]` per move, `?!` `?` `??`, the better move as a variation).
- `run`: `run_review` (configured Stockfish, disk cache keyed by moves + start position + depth + lines +
  thresholds). Script: `scripts/review_game.py` (a PGN file, or the latest game of a Lichess / Chess.com user via
  step 13). API: `POST /api/review`, `GET /api/games/{id}/review` (503 `stockfish_unavailable` without Stockfish).
- Tests (about 40 new): a scripted analyser gives exact evaluations for every rule (classes, the move the engine did
  not consider, key-moment selection, plurals), real Stockfish checks the chess (mate in one, the scholar's-mate
  blunder), plus the PGN export, the cache, the script and the endpoints.

**A real review** (`python scripts/review_game.py tests/fixtures/lichess_real.pgn --index 2`, a real 89-ply blitz
game from the fixture, Stockfish 19 at depth 14 with 3 lines): 61 seconds (about 0.7 s per position on this laptop;
reviews are cached afterwards).

```
White: accuracy 89%, average loss 49 cp, 2 inaccuracies
Black: accuracy 85%, average loss 59 cp, 4 inaccuracies

Key moments:
  23... Qb6?! dropped Black's chances from 40% to 20%. Better was Qd7.
  25... Qa6?! dropped Black's chances from 19% to 6%. Better was Qc6.
  26. Nb4?! dropped White's chances from 94% to 76%. Better was Bxc5.
  26... Qa4?! dropped Black's chances from 24% to 5%. Better was Qb7.
  38. Ne6?! dropped White's chances from 98% to 80%. Better was Ne5+.
```

The real run also showed "2 inaccuracys" in the summary line; that is fixed and tested.

**Decisions**
- **Judge moves by win % lost, not centipawns** (as Lichess does): +3 -> +6 and -0.5 -> -3.5 are both "300 cp", but
  only the second changes the game. Centipawn loss is still reported (capped at 1000 per side).
- **Lichess's published formulas and thresholds** for accuracy and classes, so numbers are comparable with what
  players already know.
- **One analysis per position, reused for two moves**: the analysis of the position after a move is also the
  "before" of the next move, which halves the engine time. When the move played is one of the engine's lines,
  its own evaluation from the same search is used, which keeps "before" and "after" consistent.
- **Key moments are errors only** (inaccuracy or worse), the biggest losses, shown in game order, with a template
  sentence; the step-15 coach builds on these.
- **Reviews are cached**, because a game takes about a minute at depth 14 on a laptop and is usually looked at more
  than once (the review page, the coach).

## Step 15: "Your level vs. next level" + mistake coach (done 2026-11-25)

**Built** (`chess_engine.review`)
- `level_compare`: the likeliest moves at your rating and at +200 / +400 (one batched model call, the real opponent's
  rating kept), each valued by Stockfish (reusing the review's engine lines, analysing only moves they do not
  cover). A position is flagged only when a higher level's favourite move **differs** from your level's **and** keeps
  at least 8 more win-% points. Per game: every move compared, the biggest flagged gaps (at most 5, in game order),
  and how often you played your level's favourite and the next level's favourite ("next-level match %").
- `features`: one-move facts that can be checked on the board: what a move captures (en passant included), mate,
  pieces attacked and undefended or attacked by a cheaper piece, pieces a move leaves hanging.
- `coach`: template explanations. Mistakes: missed mate -> allowed mate -> left a piece hanging -> missed material ->
  "X was stronger (+0.3 instead of -0.2)", then the drop in winning chances. Level moments: "Players around 1300
  usually play Nf6 here (40%). Players around 1500 prefer g6 (35%), which keeps 46% winning chances instead of 0%",
  then what you played. `coach_game` merges both per move into a report (summary, match rates, notes), as JSON or text.
- `run_coach` (review + coach in one call; the rating comes from the caller, else the PGN, else the step-12 estimate),
  `scripts/coach_game.py`, `POST /api/coach`.
- Tests (about 20 new): stand-in predictors with fixed per-rating choices and scripted evaluations make every rule
  exact (agreement, disagreement below and above the gap, merged notes); real board positions for every explanation
  template (each move checked for legality).

**A real run** (`python scripts/coach_game.py tests/fixtures/lichess_real.pgn --index 2 --color black`: the step-6
model, Stockfish depth 14, the game reviewed in step 14, Black rated 1109; 21 seconds with the cached review):

```
Coach report for Black (rated about 1109)
  Black: accuracy 85%, average loss 59 cp, 4 inaccuracies
  You played your level's favourite move 50% of the time, and the 1309-level move 52%.

19... Rae8?!  Ne6 was stronger (-0.4 instead of -1.6). Your winning chances dropped from 46% to 35%.
23... Qb6?!  Qd7 was stronger (-1.1 instead of -3.8). Your winning chances dropped from 40% to 20%.
...
```

- **The mistake coach works; the level comparison rarely has anything to say yet.** In this game the levels
  (1109, 1309, 1509) picked the same favourite move in 42 of Black's 44 positions (and in 42 of White's 45), and only
  one disagreement crossed the 8-point threshold. That is the weak rating conditioning found in steps 7, 11 and 12
  showing up again: the model plays nearly the same at every rating, so "what would the next level play?" usually
  has the answer "the same move". The feature is in place and will say more as soon as the model separates
  ratings better.
- None of these inaccuracies was a hanging piece or a missed tactic, so the generic template ("X was stronger")
  explained all four; the specific templates are exercised by the tests on positions built for them.

**Decisions**
- **Two conditions, not one**: the levels must disagree *and* the stronger move must matter by Stockfish. Disagreements
  that do not change the evaluation are style, not lessons; engine improvements that stronger humans would not find
  either are not shown as "next level" (they appear as mistakes instead, if they cost enough).
- **Compare favourite moves**, not whole distributions: "players at your level usually play X, stronger players Y" is
  the message a player can act on.
- **The opponent's real rating stays fixed** across levels, so the comparison asks what a stronger player would do
  against this same opponent.
- **Template explanations from board facts only**, in a fixed priority order; when no specific fact applies, the
  explanation says so plainly with numbers instead of inventing a reason.
- **Reuse the review**: level moves are valued from the review's engine lines when possible, and the whole review is
  cached, so coaching an already reviewed game takes seconds.

## Step 16: Review UI (done 2026-11-25)

**Built** (`web/review.html`, `web/css/review.css`, `web/js/review.js`; Play / Review links on both pages)
- **Choosing a game**: paste PGN (one or more games), or fetch recent games from Lichess or Chess.com by username
  (the step-13 import endpoints). Games are listed with players, ratings, result, speed, date and length; your side
  is found from the username, or picked with "I played White / Black".
- **The review** (`POST /api/review`): your side at the bottom; the move list coloured by class, errors always with
  their symbol (?! ? ??), never colour alone. Stepping by buttons, arrow / Home / End keys, or clicking a move.
- **This move**: verdict, evaluation and win chance before and after, Stockfish's better move ("Show on board" shows
  the position before the move with its squares marked) and its top alternatives.
- **Eval graph**: White's win chance per ply as an inline SVG area, errors marked, a tooltip per ply, click to jump,
  a line at the current move.
- **Summary**: accuracy, average loss and moves per class for both players; key moments jump to their move.
- **Coach** (`POST /api/coach`, run in the background after the review): your rating and where it came from, how
  often you played your level's and the next level's favourite move, the note on each of your moves, "Next note",
  coaching again at another rating, and an on-demand performance estimate from the game (`/api/rating-estimate`).
- **From the play page**: the result banner has "Review this game" (`review.html#game=<id>` reviews the bot game
  from the side you played).
- Busy and error states: buttons disabled while a request runs, a spinner, and plain hints for a missing Stockfish
  or an unreachable server; a failed review hides the previous one.
- Reviews now include `fen_after` for each move, so the page shows every position without a chess library.
- Tests: 18 end-to-end tests against the real app (a scripted analyser with one blunder, so no Stockfish is needed,
  and a temporary data directory) and 6 unit tests on a hand-made review (Black to move first, a clean game,
  Stockfish's own move, no moves).

![The review page](reports/web/review_page.png)

**Checked with screenshots** (a real bot game reviewed by Stockfish at depth 14): the key moments named the move
twice, a heading had no space above it, the rating box was unstyled and the "good" dot was invisible in dark mode;
all fixed. At 390 px the page is one column with no horizontal scroll (checked inside an iframe, as headless
Chrome will not open a window narrower than 504 px).

**Decisions**
- **One page, no build step**, like the play page: plain ES modules and an inline SVG graph, no chart library.
- **The coach runs after the review is shown**, so the board, graph and summary are usable while it works; the
  rating estimate only runs when asked, as it is the slowest call.
- **"Show on board" goes back to the position before the move**: the better move only makes sense there, and the
  next step returns to the game.
- **The level comparison is shown as it is**: with the current model it rarely disagrees (step 15), so most moves
  get "Nothing to add about this move" rather than invented advice.

## Step 17: Tiered hints (done 2026-11-25)

**Built** (`chess_engine.bot.hints`)
- **Themes** from one-move board facts (no search): mate, check, win material (takes a hanging piece), capture,
  promotion, save a piece, defend a loose piece, threat (newly attacks a loose piece), castle, quiet.
- **Find rate**: how often players at your rating play Stockfish's best move here (the model's probability at your
  rating, against the bot's rating, with the clocks). It sets how much the first hint gives away: at least 35% →
  only the kind of move ("there is a forcing move here: look at checks, captures and threats"); 10-35% → the theme
  ("one of your opponent's pieces can be won"); under 10% → the theme and the piece type ("... It's a knight move.").
- **Three tiers**: nudge → point (the piece, its square marked) → show (the move, both squares marked, and why:
  "Play Nxd5: it wins material."). An "only move" (best keeps 15+ win-% points more than the runner-up) adds
  "Careful: only one move keeps your position together", or "Only one move makes the most of it" when winning.
- `HintEngine`: Stockfish (depth 12, 2 lines) + the model, one shared engine for the API's threads, positions cached
  so the next tier is instant. `HintBudget`: a limit of positions per game (default 3, 0 = off, up to 20); asking
  again in the same position goes a tier further for free; a takeback does not give a hint back.
- **Hinted games are unrated**: the game state has `hints {limit, used, left, rated}`, and the PGN gets
  `[Hints "n"]` and `[Annotator "unrated: hints used"]` (adaptive difficulty, step 18, will skip such games).
- `POST /api/games/{id}/hint` (next tier, or a chosen one; a hint is counted only once it is ready, so a missing
  Stockfish costs nothing); `hint_limit` when starting a game; errors `no_hints_left`, `not_your_turn`, `game_over`.
- Terminal: `hint` / `hint show` in `scripts/play.py` (`--hints N`). Web: a Hints setting in the new-game form, a
  Hint button (`h` key) with hints left, a hint panel ("Which piece?" → "Show the move"), squares marked on the
  board, an Unrated badge. `scripts/hint.py` prints all tiers for a FEN, or the nudge for every position of a game.
- Tests (about 45 new): every theme on a built position (each move checked for legality), the detail thresholds,
  the texts, the engine with a scripted analyser, the budget, the endpoint and its errors, the terminal, the script,
  and the web page end to end (tiers, marks surviving a flip, running out, hints off).

![A hint on the play page](reports/web/hint_panel.png)

**A real run** (`python scripts/hint.py --pgn tests/fixtures/lichess_real.pgn --index 3 --color black --rating
1109`: Stockfish depth 12, the step-6 model, the game coached in step 15):

```
13... Nxf2    best hxg6     51% missed  There is a forcing move here: look at checks, captures and threats.
16... Qf6     best Qd8       1% missed  One of your pieces is in danger: save it. It's a queen move.
21... e4      best h6       13% missed  You can attack their bishop.
24... Qe4     best Rxe3+     1% missed  Look for a strong check. It's a rook move.

31 positions; found Stockfish's move in 7 (23%).
Nudge detail: vague 8, theme 8, piece 15
```

- **The find rate does what the vagueness needs**: the 7 moves the player found had a median find rate of 54%
  (20-99%), the 24 missed ones 6.5% (21 of them under 20%). Hard-to-find moves get the more specific nudges.
- **One weak spot, again the model**: in the scholar's-mate position (`Qxf7#` available) the model says players
  rated 1200 find the mate only 4% of the time, so the nudge names the piece ("There is a checkmate! It's a queen
  move."). Being too generous on easy moves is the safe direction for a hint, but it is another sign of the weak
  rating conditioning found in steps 7, 11, 12 and 15.
- Two wordings were fixed after this run: a winning only-move no longer says "keeps your position together", and
  a mate's show text is just "checkmate" (not "checkmate, and a capture").
- Found by the web tests: a hint from the previous game reappeared in a new game (both start from the same
  position); hints are now tied to the game as well as the position.

**Decisions**
- **Hints are about Stockfish's move**, explained with board facts only; the model decides how vague to be, not
  what to suggest, so a hint never steers you to a human-typical mistake.
- **One hint per position, not per tier**: going from a nudge to the move in the same position counts once, so
  the limit is "positions you needed help in".
- **Any hint makes the game unrated**, even an unused nudge: simple, visible (badge, PGN header), and it keeps
  adaptive difficulty honest.
- **Quicker analysis than a review** (depth 12, 2 lines): a hint should arrive in about a second.

## Step 18: Adaptive difficulty (done 2026-11-25)

**Built** (`chess_engine.bot.adaptive`)
- **Three modes per game**: *off* (the bot plays at the rating you choose), *between games* (the bot plays at your
  rating, which is updated like Elo after every rated game) and *live* (the bot starts at the chosen rating and
  adapts during the game, at most 200 points either way).
- **Between games**: your rating moves by K × (score − expected score) against the bot's rating, with K = 80 for
  your first 5 games and 40 after; the next bot is your rating rounded to 50, within 800-2400. Only rated games
  count: a game with hints (step 17) does not.
- **Live**: after each bot move the model's value head gives the bot's expected score in the position it moved
  from; averaged over its last 3 moves, below 0.35 makes the bot 50 points stronger and above 0.65 50 points
  weaker, at most every 4 bot moves and not during its first 6. A live game counts against the bot's mean rating.
- **Your profile** (`data/adaptive.json`): rating, games, the last 50 rated games; atomic writes, an unreadable
  file starts fresh. `GET /api/adaptive`, `POST /api/adaptive/reset`.
- API: `adaptive` when starting a game; the state has `adaptive {mode, start_rating, changes, your_rating,
  result}` and `bot_rating` is the bot's current rating; the PGN gets `[Adaptive "live"]` and the bot's ratings
  (`[BotRatings "1500 1550"]`). Terminal: `scripts/play.py --adaptive between|live` prints each change and your
  new rating. Web: a Difficulty choice (Fixed / Your level / Live), your rating in the form, the bot's current
  rating with an arrow when live mode has moved it, your new rating in the result banner.
- `scripts/adaptive_sim.py`: a stand-in player of known strength (Stockfish at an Elo, or the bot at a fixed
  rating) plays the adaptive bot, adjudicated by Stockfish, with a throwaway profile.
- Tests (about 30 new): Elo updates, the profile file, every live rule (opening, window, interval, cap, range, no
  value head), recording only rated finished games once, the API and terminal end to end (a stand-in model that
  always thinks it is losing makes live mode exact), the simulation, and the web page (between games from the
  form to the result line, the bot's label).

![The Difficulty setting](reports/web/difficulty.png)

**Simulations** (`scripts/adaptive_sim.py`, the step-6 model, alternating colours, Stockfish adjudication):

| Stand-in player | Mode | Games | What happened |
|---|---|---|---|
| bot fixed at 1000 | between, starting at 1600 | 30 | fell to 1400-1450 by game 9 and stayed there; the player scored 9/15 in the last 15 games |
| Stockfish 1500 | between, starting at 1200 | 30 | the player won all 30; the bot climbed steadily, 1200 → 1900 |
| Stockfish 1500 | live, starting at 1200 | 8 | the bot raised itself in every game (1-3 steps, up to +150), and still lost every game |

- **The mechanism works**: between games, the bot's rating goes to where the results are even and stays there,
  moving by one step at a time; live mode reacts within a game when the bot is losing.
- **The level it finds is in the model's units, not in Elo.** The bot at "1000" and the bot at "1425" play about
  evenly, and Stockfish 1500 beats the bot at "1900". This is the weak rating conditioning of steps 7, 11, 12, 15
  and 17 again: the rating dial changes the bot's style more than its strength. Adaptive difficulty still does
  its job (it finds the setting where you score about half), but the number it shows should not be read as your
  Elo until the model is trained longer on more data.
- Two fixes came from the checks: FormData leaves out disabled fields, so the "Your level" mode (which disables
  the rating slider) would have sent rating 0; and the Difficulty labels were shortened so they fit on one line.

**Decisions**
- **Elo, not a custom rule**: well understood, symmetric, and with a larger K at first it reaches your level in a
  handful of games.
- **Live mode uses the model's own value head**, not Stockfish: it is free (computed with every bot move) and
  needs no engine; the cap and the interval keep the bot from swinging within a game.
- **Only games without hints count**, and a game counts once, when it ends (by a move, resignation or time).
- **One local profile**: this is a single-player app on your machine; the file is easy to reset or delete.

## Step 19: Style imitation + ghost mode (done 2026-11-25)

**Built** (`chess_engine.style`)
- **A style adapter** on the frozen rating model (`adapter`): an offset to the conditioning vector, a shift to
  every residual block's FiLM modulation and a bias per move (moves are encoded from the mover's side, so one
  preference covers both colours): about 2,700 parameters for the step-6 model, all starting at zero, so an
  untrained style is exactly the rating model. The base keeps its weights and batch-norm statistics.
- **Training** (`data`, `train`): the player's positions encoded like the training data (their rating, the
  opponent's, the clocks), held-out games (15%, by game) to pick the best epoch and stop early, so a style is never
  worse than the rating model on unseen games. A few seconds to a minute on a CPU.
- **Blending** (`predictor`): the bot's move probabilities are `w × style + (1 − w) × rating model`, with
  `w = 0.25 + 0.75 × games / 200` (1 from 200 games), so a style from a handful of games only nudges the bot.
  `StylePredictor` has the predictor's interface, so the bot, hints and the API use it unchanged.
- **Ghost mode** is a style trained on your games up to a date (`--until`), so you can play your past self.
- **Styles on disk** (`store`, `build`): one file per style in `data/styles/` with what it was trained on (player,
  games, dates, typical rating, held-out scores); safe names; a style only loads into the model shape it was made
  for. `scripts/train_style.py` (from a PGN or a player's recent Lichess / Chess.com games; `--list`, `--delete`),
  `scripts/evaluate_styles.py` (rating model vs style on each player's held-out games).
- Play: `GET /api/styles`, `style` when starting a game (the state and the PGN name it), `scripts/play.py --style`,
  and a Style choice in the browser's new-game form (hidden until a style exists; the bot's name shows whose
  style it plays).
- Tests (about 30 new): an untrained adapter changes nothing, only the adapter learns, training learns a player
  with a fixed repertoire and never ends worse than the base on held-out games, dates and cutoffs, the style file
  and its errors, blending, a bot in a style plays the style's favourite opening (API, terminal and web page).

**A real check** (`python scripts/evaluate_styles.py --pgn <10 players' games> --top 10`: the 10 players with the
most games in the step-2 sample, 24-72 blitz games each, one style per player, the step-6 model):

| Player | Games | Held-out loss | Held-out top-1 |
|---|---|---|---|
| adalar_fayi | 72 | 2.563 → 2.468 | 25.4% → 24.5% |
| Dahir_UD | 28 | 1.874 → 1.819 | 48.3% → 51.7% |
| kant41 | 26 | 1.876 → 1.851 | 41.7% → 45.7% |
| gmnick111 | 26 | 1.843 → 1.801 | 43.9% → 46.6% |
| alooodedik | 25 | 1.838 → 1.838 | 51.5% → 51.5% |
| ers1234m | 25 | 1.897 → 1.819 | 41.4% → 42.3% |
| Michael_Tal_fromTemu | 25 | 1.809 → 1.809 | 45.3% → 45.3% |
| onlychess1954 | 25 | 2.230 → 2.147 | 33.3% → 39.6% |
| ChVen | 25 | 1.881 → 1.868 | 42.8% → 42.8% |
| Melchz | 24 | 2.069 → 1.963 | 28.6% → 30.5% |

- **Styles help, a little, even from 25 games**: the held-out loss is lower for 8 of 10 players (by 0.05 on
  average) and the top-1 match rises by 1.8 points on average (up to +6.3). For the other two, early stopping kept
  the untrained adapter, so the style is exactly the rating model there, as designed.
- **Small, honest numbers**: each player has only 3-11 held-out games (the sample covers one day), and most of
  these games were probably in the rating model's own training data, which favours the rating model. With a
  player's full history (hundreds of games, from `--lichess`) the style gets full weight and more to learn from.
- Ghost mode was checked only by the tests (the sample spans a single day, so there is no "past" to cut at); it is
  the same training with a date filter.

**Decisions**
- **Adapters, not fine-tuning or a player-embedding table**: a style needs no retraining of the rating model, is
  tiny on disk, cannot damage the model, and starts exactly at "a player of this rating", learning only the
  difference.
- **Blend by number of games** (the plan's "fewer than ~200 games"): a style trained on 20 games is mostly the
  rating model with a lean towards the player's habits; at 200 games it is the style alone.
- **Held-out games choose the epoch**, so overfitting a small set of games can only stop training early, never
  make the bot imitate the player worse than the rating model does.

## Step 20: Polish (done 2026-11-25)

**Built**
- **README**: a feature table (what to run for each feature), *results at a glance* with a link to every report,
  the main limitation stated plainly, fresh screenshots, and the project structure brought up to date.
- **DEPLOY.md**: your own computer, other devices on your network, a server (behind a proxy: the app has no
  login), and a Lichess BOT account. What was and was not tested is said in the guide.
- **Lichess BOT account** (`chess_engine.lichess_bot`, `scripts/lichess_bot.py`, optional): streams events,
  accepts or declines challenges by variant, speed and rated/casual (with Lichess's reason codes), plays one game
  at a time with the clocks fed to the model, at a fixed rating or matched to the opponent, in any trained style.
  The token is read from `LICHESS_BOT_TOKEN` only, sent only in the request header, and never printed; the script
  refuses accounts that are not BOT accounts. Tested against a fake Lichess; not run on a real account (that
  needs your account and token).
- **Coverage pass**: 97% before it, 99% after (7,857 statements; the rest are mostly defensive branches). New
  tests for clocks stopping at mate and resignation, failed hints not being counted, timed terminal hints, model
  and style files from other versions, failed saves leaving no temporary file, and every one of the 25 scripts
  having usage notes and a working `--help`.
- **Cleanup**: an unused import, the empty `bot/styles.py` placeholder from step 1 (styles live in
  `chess_engine.style`), and the one test warning (Starlette asking for `httpx2`, which the project does not use)
  filtered with a note. `check_setup.py` now also lists what you can use with your setup (a trained model,
  Stockfish, styles, your adaptive rating).
- PROGRESS has an overview table at the top; PLAN's code map is in step order.

**Final state**: 1,098 tests pass in about 4 minutes (Python, plus the browser tests in headless Chrome), with no
warnings and 99% statement coverage.

**Decisions**
- **The Lichess integration stays optional and small**: one game at a time, the same move model as everywhere,
  no extra dependency (`requests` was already there), and nothing in the tests touches the real site.
- **Honest docs over polished claims**: the README leads with what works and what does not yet (the model's weak
  sense of rating), and points to the full training config as the next step rather than to more features.

## After the plan: the public website (2026-11-25)

**Built**: a GitHub Pages site ([yatharthjag2008.github.io/Chess_Engine](https://yatharthjag2008.github.io/Chess_Engine/),
published by `.github/workflows/pages.yml`) where anyone can play the bot without installing anything.
- `chess_engine.web_export` writes the model as plain numbers (batch norm folded into the convolutions, 632k floats,
  2.5 MB) with a manifest: the move vocabulary, the rating buckets, the clock scaling, and PyTorch's predictions for
  six test positions (start, Black to move, mate threats, promotions, castling, en passant).
- `site/js/engine.js` recomputes the network in plain JavaScript (convolutions, FiLM, both heads) and encodes positions
  exactly like the Python code; `site/js/site.js` is the page: rating, side, the bot sampling moves as often as players
  of that rating do, "what players at this rating play", take back, resign, PGN download. The rules come from chess.js
  1.4.0 (BSD-2, vendored in `site/vendor/`).
- **Checked**: in headless Chrome the JavaScript reproduces PyTorch's move probabilities and win/draw/loss to within
  0.001 for both the trained model and a freshly exported test model with non-trivial batch-norm statistics; the page
  runs the same check whenever it loads and says so. Tests also play through a game, a takeback, a resignation,
  playing Black and a checkmate. Screenshots at desktop and 390 px phone width.
- **Decision**: a plain-JavaScript forward pass instead of an ONNX runtime: no extra download or dependency, and the
  network is small (about 30 million multiply-adds per move, a fraction of a second).

## The website, round two (2026-11-25)

Basic features players expect, each built in its own series of commits with browser tests.

- **Look**: SVG pieces (the cburnett set, GPLv2+), a green board with dots and capture rings, moves that slide.
- **Premoves**: queue a move while the bot thinks; played when your turn comes if still legal (both play pages).
- **Sounds** (`site/js/sounds.js`): synthesized with Web Audio, so there are no audio files. A knock for a move, a
  heavier one for a capture, tones for check, promotion, castling, the start and the end of a game (win, loss and
  draw differ), a tick for a premove and a blip when one is dropped. On/off (key m) and volume are remembered.
  Audio starts on the first click or key press, as browsers require.
- **Captured pieces** (`site/js/material.js`): next to each player, the pieces they took (small icons grouped by
  kind, cheapest first) and the material lead ("+3") on the side ahead. Counted from the game's start position, so a
  pawn that promoted is not shown as captured. Screen readers get it in words ("Captured 2 pawns and a knight; 5
  ahead.").
- **Stepping through the game**: click a move, use the arrow keys (Home / End for the start and the game) or the
  step buttons to look at any earlier position while the game is kept as it is. The board is outlined and locked
  meanwhile (a click on it returns); captures, the check and "what players at this rating play" follow the position
  shown, so you can look back at what the bot weighed on any of its moves.
- **Games survive a reload** (`site/js/storage.js`): after every change the game is saved in the browser (start
  position, moves, side, rating, how it ended, the bot's thinking) and replayed with chess.js when the page opens. If
  the page was reloaded while the bot was thinking, it moves; a finished game comes back finished. The new-game
  choices are remembered too. Storage never breaks the page (private windows, full quota); tested with a real reload.
- **Clocks** (`site/js/clock.js`): 1, 3, 5 or 10 minutes a side (or none). The clock of the side to move runs from
  White's first move; red when low, tenths under ten seconds. A flag fall loses, or draws when the other side cannot
  checkmate (a lone king, or king and one minor piece against a lone king). The bot takes a human-like time (quick in
  the opening, about a thirtieth of its clock later, hurried when short), and the network is given both clocks, as it
  was in training, so a bot in time trouble chooses like players in time trouble. Clocks survive a reload with the
  time away charged, as on a server; there is no take back against the clock.
- **Arrows and circles** (`web/js/board.js`, so both play pages have them): right-click a square to circle it,
  right-drag to draw an arrow (shown faintly while dragging), Shift for red, Alt for blue, both for yellow; the same
  shape again removes it, in another colour recolours it. Knight moves are drawn as an L. A left-click or a new
  position clears them; a right-click that cancels a premove draws nothing. Drawn as SVG over the squares, turning
  with the board.
- **Opening names** (`scripts/build_openings.py`, `site/js/openings.js`): the Lichess opening data set (3,865 lines,
  CC0, in `third_party/chess-openings/`) is played out with python-chess and each name filed under the position it
  reaches, so transpositions are found (3,864 positions, 456 kB, loaded in the background). The name and ECO code
  show above the moves, follow the position when looking back, stay once the game leaves the book, and go into the
  PGN's ECO and Opening headers. A test rebuilds the table and checks the committed one matches.
- **From a position**, a second game mode (`site/js/position.js`): paste a FEN or a PGN (a PGN keeps its moves in
  the list) or pick a practice position (basic mates, king and pawn, the Lucena position, three opening positions),
  choose a side and play the bot from there; it moves first when it is its turn. Mistakes are explained under the
  box (an invalid FEN, an unreadable PGN, a position already over) and the game in progress is left alone. The PGN
  records the start (SetUp / FEN), captures count from it, and such games survive a reload. Copy FEN copies the
  position shown, and Play from here starts a new game from any earlier position of a game.

All of this was built in 8 series of 8 commits, each tested in headless Chrome (site/tests/unit_tests.js for the
modules, play_tests.js for the page, reload_tests.js for a real reload).

## The website, round three: the local app's features in the browser (2026-11-26)

GitHub Pages only serves files, so the website had only the play page; review, coach, hints, styles and adaptive
difficulty all called the Python backend. Round three ports them to the browser, one at a time, so the site needs no
server (the model already runs there, `site/js/engine.js`).

- **Adaptive difficulty** (`site/js/adaptive.js`, a port of `src/chess_engine/bot/adaptive.py` with the same
  defaults; its tests check the Python numbers). Difficulty on the new-game form:
  - *Fixed*: the rating you choose.
  - *Follow my level*: your rating is kept like an Elo rating in this browser (K 80 for the first five games, then
    40) and the next bot plays at it, rounded to 50. The result banner shows the change and the next bot.
  - *Live*: the bot starts at the rating you choose and, from its seventh move, plays 50 stronger when its own value
    head says it is losing (expected score below 0.35, averaged over its last three moves) or 50 weaker when winning
    (above 0.65), at most every four moves and never more than 200 from the start. The result counts against the
    rating it played at on average.
  - Games from a position do not count (a won position says little about your level). Your last ten rated games are
    listed, and the rating can start again. The mode and the live state survive a reload; the PGN gets an Adaptive
    header (and the live changes).
- **Rating estimates** on a new **Analyse** page (`site/analyse.html`, `site/js/analyse.js`):
  - `site/js/rating.js` ports `rating_estimation.py`: each move is scored at all eight rating buckets with the
    network in the browser (log-softmax over the legal moves, the opponent's rating from the PGN or else assumed
    equal), interpolated to a 600-2800 grid, tempered and combined with the data prior. The prior (from the
    dataset's players) and the temper fitted on held-out games (1.19) come from `site/data/rating.json`, written by
    `scripts/build_rating_prior.py`; a test checks the committed file is what the script builds.
  - Checked three ways: the estimate from made-up likelihoods equals Python's (a test vector in the file); a move's
    likelihood equals PyTorch's probability (the export's test positions); and for a real Lichess game the page
    gives Python's `estimate_rating` result within 2 Elo (player01 1754, 80% range 1421-2060).
  - `site/js/games.js` reads pasted PGN like `player_games.py`: several games, each side's moves with the position
    before, ratings, time control (Chess.com's `600` too) and the clocks before each move from `[%clk]`.
  - Paste games, or fetch a player's last 10 from Lichess (PGN with clocks) or Chess.com (newest monthly archives
    first, standard chess only, never another host) straight from the browser (`site/js/imports.js`). Name a
    player to get only their side and one estimate from all their games. Bad names, unknown players, rate limits
    and blocked requests are explained, with pasting as the fallback.
  - On the play page, **Analyse this game** hands the game over (through local storage) and the Analyse page
    estimates how strong you played.
  - Each move takes eight network passes (see "Speed" below for how long that takes); the page reports progress
    and stays responsive. The Analyse page's tests run in real time.
- **Stockfish in the browser** (`site/vendor/stockfish/`, `site/js/stockfish.js`): Stockfish.js 18, the lite
  single-threaded WebAssembly build (7.3 MB) from the npm package `stockfish@18.0.8`, unmodified and checked against
  the package's published hashes, with its GPLv3 license. The single-threaded build needs none of the cross-origin
  isolation headers GitHub Pages cannot send. It runs in a Web Worker behind the interface of the Python
  `StockfishAnalyzer`: a fixed depth, three MultiPV lines best first, centipawns for the side to move with mates as
  +-(10000 - n), finished games scored without the engine, a cache, one search at a time. Pages that use a worker
  are tested in real time (headless Chrome's virtual time does not wait for it) and post their results back to the
  test server.
- **Game review** (`site/js/review.js`, `site/review.html`, `site/js/review_page.js`): `scoring.py`,
  `classify.py` and `analyzer.py` ported; a scripted analyzer reproduces the Python review of 1. e4 e5 2. Qh5 Nc6
  3. Bc4 Nf6?? 4. Qxf7# to the last digit (Black's accuracy 49.23%). The page is the local app's review page
  (`web/css/review.css` is shared): board and stepper, the eval graph with errors marked (click to jump), summary,
  key moments, each move's verdict with Stockfish's top lines and the better move shown on the board. Depth 10, 12
  or 14 (the full app's). With the real engine the test finds 3...Nf6?? a blunder and 4.Qxf7# the best move.
  **Review this game** on the play page (and Review on the result banner) hands the game over and reviews it from
  your side.
- **The coach** (`site/js/coach.js`, on the Review page): `level_compare.py`, `coach.py` and `features.py` ported.
  For the side at the bottom, at the rating you type, else the game's, else estimated from your moves, each move is
  compared with the model's favourite at your rating and at +200 / +400; where the levels disagree and Stockfish
  says the stronger choice keeps at least 8 win-% points more, the move gets a note. Mistakes are explained by the
  same five rules (mate in one missed, allows mate, leaves a piece hanging, missed winning material, a stronger
  move), word for word as in Python (tested on six positions and on a whole game). The panel shows how often you
  played your level's and the next level's favourite move; Next note jumps between notes.
- **Hints** (`site/js/hints.js`, on the play page): `hints.py` ported. Hint (or `h`) gives a nudge, then the
  piece (its square marked), then the move; asking again in the same position goes one tier further for free.
  The nudge is vaguer for moves players at your rating usually find (the model's probability: 35% or more) and
  names the piece type for rarely found ones (under 10%), and warns when only one move works (15 win-% points
  ahead of the second). Ten positions give the Python themes and texts word for word. 1, 3, 5 or 20 hints per
  game, or off; a hinted game is unrated (badge, PGN headers, no adaptive rating change). Stockfish (depth 12,
  two lines) starts on the first hint.
- **Styles and ghosts** (`web_export.export_style`, `build_site.py --styles`, `engine.js`): a trained adapter (an
  offset to the conditioning vector, a shift to each block's modulation, a bias per move) is exported with its
  blend weight and PyTorch test vectors; the browser applies it and blends it with the base model as the Python
  `StylePredictor` does, and a fresh export matches PyTorch in the browser. The play page shows a Style choice once
  `site/styles/index.json` exists; the bot's name and the PGN say whose style; it survives a reload. Training stays
  in Python (PyTorch). No style is published yet: none is trained on this machine, and which players to imitate
  publicly is the owner's choice (DEPLOY.md says how).

With this, every feature of the plan runs on the website except training new styles and ghosts. The browser tests
grew to: the modules (41), the play page (57), the Analyse page (8), Stockfish (7), the Review page (7), a style
export (4) and a real reload.
- **Speed of the network in the browser** (measured with `scripts/bench_site.py`, which times
  `site/tests/bench.html` in headless Chrome on this laptop, a Core Ultra 9 288V with 4 fast and 4 low-power
  cores). A rating estimate scores every move at all eight ratings, so one side of a real 60-move game is 480 passes:

  | | per pass | one side of a 60-move game |
  |---|---|---|
  | first version | 69.5 ms | 41 s |
  | 3x3 convolutions on padded boards, weights unrolled (`engine.js`) | 24.6 ms | 17 s |
  | and background workers (`pool.js`, `rating_worker.js`) | | 5.3 s |

  The workers (one per core but one, at most eight, each with its own copy of the model) take one move at a time.
  Here the speed-up stops at four workers (18.7 s with one, 8.4 s with two, 5.1 s with four, 5.2 s with six): the
  four fast cores do the work, so machines with more fast cores should gain more. Workers and the page give
  identical estimates, and the page scores the moves itself if workers cannot start. Faster passes also speed up
  the bot's own moves and the coach.
- **The opponent's rating in rating estimates** (`opponent_log_prior` in `rating_estimation.py`,
  `build_rating_prior.py`, the Analyse page). Step 12 kept the opponent's rating out of the evidence on purpose;
  when a game records it, it is now used as a prior centred on it (several games multiply), with its own width and
  temper fitted on the validation games (the smallest error among settings whose 80% ranges are calibrated to
  within 2 points) and scored once on the test games:

  | held-out test games (4,888 player-games) | average error | 80% range holds the truth |
  |---|---|---|
  | the moves alone (step 12) | 252.6 Elo | 79% |
  | guessing the opponent's rating | 60.6 Elo | |
  | the moves with the opponent prior (sigma 70, temper 2.0) | 60.3 Elo | 83% |

  So the gain is almost entirely the opponent's rating: the moves move the answer by about a point on average.
  The Analyse page therefore shows both estimates for each player (with the opponent's rating, and from the moves
  alone) and says where the accuracy comes from; in the browser they match Python within 2 Elo on a real game
  (player01, rated 1825: 1790 with the opponent's rating, 1754 from the moves). The opponent prior is never used for
  games against the bot, whose rating is chosen rather than paired (the play page's PGN has no ratings). A better
  rating sense in the model (the bigger training run) is what would make the moves count.
- **An honest strength dial** (`chess_engine/eval/dial.py`, `scripts/build_dial.py`, `site/js/dial.js`). Step 11
  measured what each dial setting really plays like (bots against Stockfish levels and each other): the settings
  800 to 2300 spanned only about 670 Elo, 800 and 1100 played alike, and 2000 measured below 1700. The website's
  slider now shows strength instead of the model's input:

  1. the six measurements are made non-decreasing by weighted isotonic regression (each weighted by the precision
     of its 95% interval), which pools 1700 and 2000 (912 and 833) at 868;
  2. labels differ by exactly the measured Elo differences, anchored so that the input 1500 keeps the label 1500;
  3. a chosen strength is turned back into the lowest input that plays that well.

  | the model is told | 800 | 1100 | 1400 | 1700 | 2000 | 2300 |
  |---|---|---|---|---|---|---|
  | measured (Stockfish's scale) | 311 | 319 | 656 | 912 | 833 | 981 |
  | honest label | 1085 | 1093 | 1429 | 1641 | 1641 | 1755 |

  So the dial offers 1100-1750 in steps of 50; strength 1700, for example, means imitating players rated about
  2156. The note under the slider says what the numbers mean, the thinking panel says which players the bot is
  imitating, the PGN gets a `BotImitates` header, and adaptive difficulty stays within the range.
  **What is and is not measured:** the differences are (Elo differences carry over between scales); the anchor is
  not: the measurements are on Stockfish's Elo scale at 50 ms a move, not against people, so "1500" is assumed to
  mean what the training data's 1500s play. Each measurement is also uncertain by about +-200 Elo (20 games per
  pairing), so the curve is a best estimate; more validation games would tighten it. The local app (`scripts/serve.py`)
  still uses the plain dial. A model with a stronger rating sense (the bigger training run) would widen the range.
- **Phone check, screenshots and the real sites** (2026-11-26).
  - `scripts/site_screenshots.py` drives headless Chrome through its DevTools protocol (a small client on the
    standard library, as no WebSocket library is installed), sets each page up as a visitor would leave it, in real
    time so Stockfish and the workers finish, saves desktop (1280) and phone (390) screenshots to
    `reports/web/site/`, and fails if a page is wider than the screen. Nothing overflows; the one problem found was
    the Review page's game box at half width, now fixed. The README picture is the play page's top from this script.
  - **Chess.com from the browser works**: Hikaru's last 10 games in about a second, all with clocks and ratings.
  - **Lichess refuses headless browsers**: its games export answers `HeadlessChrome` with its HTML 404 page, the
    same page it gives for an unknown player, so the site said "no player of that name" for a real account. The
    request is allowed cross-site (`Access-Control-Allow-Origin: *`), so ordinary browsers should be served, but
    that could not be confirmed here without disguising the test browser, which was not done. A 404 is now checked
    against Lichess's user endpoint (JSON, which does answer): unknown player, known player whose games were
    refused, or a refused request, each said plainly, with pasting the PGN as the way round.
  - **Real games broke the opponent prior twice.** Hikaru (2838) against an opponent rated 578 (a casual challenge)
    was put at 650, and ten games of his read "about 2800 (80% range 2790-2800)", which is just the end of the
    estimate's scale (his opponents were rated 3100-3400). A mixture prior did not help: with 10% of the test
    games given random opponent ratings, those games stayed about 500 Elo off at any mixture weight, because the
    moves carry too little evidence to overrule the prior. Switching to the moves whenever the two disagree costs
    too much on real games (60 -> 89 Elo). So the page now:
    - warns when the opponent's rating is outside the moves-alone 95% range (after bringing it within the model's
      outer buckets, 900-2300, beyond which the moves cannot tell ratings apart): 3.9% of real test games, 36% of
      games given a random opponent rating (`build_rating_prior.py` measures both); the warning gives both
      explanations, a game that was not rating-paired or moves that undersell the player;
    - leaves such opponents out of a combined estimate (their moves still count);
    - says "2800 or more" / "600 or less" when an estimate reaches an end of the scale.
    Hikaru's ten games now read "2800 or more ... (5 games left out where the opponent's rating did not fit the
    moves)", with the 578 game flagged.

## The bot's blunders, and a dial matched to real players (2026-12-05)

Players on Reddit reported the bot hanging pieces at every setting: a fork on move 5 at the top setting, the
Stafford trap in 12 moves, a 1200 bot losing its queen. Four steps, each measured:

1. **Why it blundered** (`scripts/sampling_study.py`, `reports/sampling/`). The bot sampled at temperature 1: on
   100,000 held-out positions it played a move the model itself gives under 5% on 22.0% of moves (about 9 a game),
   and matched the real player's move only 28.0% of the time. In the two Reddit games it played the model's
   favourite 10 of 25 and 9 of 12 times; 8 of its moves were under 10%. Temperature 0.5 with a 5% minimum: 37.7%
   match, no picks under 5%, still not the favourite 31% of the time. That became the default everywhere.
2. **Careful sampling flattened the dial** (`reports/elo/laptop_64x6_best_model_t05_min5`): every setting from 800
   to 2300 then measured 1018-1145 on Stockfish's scale (rank correlation 0.09): the ratings had differed mostly
   through loose sampling. A **strength ladder** (`elo_validation.py --ladder`, `reports/elo/..._ladder`), loose at
   the bottom and careful at the top, restored the order (rank correlation 1.00, 791 to 1143).
3. **Per move, the model errs more than the players it imitates** (`scripts/accuracy_match.py`,
   `reports/accuracy/`). On the same positions (800 per rating band, Stockfish depth 10), even always playing its
   favourite it blundered 9.1 times per 100 moves imitating 2200+ players, who blunder 1.4 times; accuracy 81-86%
   against the players' 86.5-90.6%. No sampling setting can make it better than its favourite move.
4. **A blunder guard, fitted per rating** (`chess_engine/bot/guard.py`, `site/js/guard.js`, `scripts/fit_guard.py`).
   Before each move Stockfish judges every move the bot might play (one search for the best value, one limited to
   those moves); an inaccuracy, mistake or blunder keeps only a fitted share of its chance. Fitted on 6,400
   validation positions so the bot's inaccuracies, mistakes and blunders per 100 moves and its accuracy match the
   players' of each band:

   | rated | players: accuracy / blunders per 100 | bot with the guard | bot without |
   |---|---|---|---|
   | 800-999 | 86.4% / 4.5 | 86.5% / 4.5 | 84.6% / 6.1 |
   | 1400-1599 | 87.1% / 3.6 | 86.6% / 3.6 | 83.0% / 7.8 |
   | 1800-1999 | 88.6% / 1.8 | 88.2% / 1.8 | 81.5% / 8.0 |
   | 2200+ | 90.2% / 1.4 | 88.6% / 1.1 | 79.7% / 9.4 |

   On 3,200 test positions it never saw: 87.7% accuracy across bands against the players' 87.8%, and 2.6 blunders
   per 100 moves against 3.3 (each band's numbers are noisy at 400 positions). The remaining gap is small slips
   below the inaccuracy line at the top ratings (about 1.5 accuracy points at 2200+).

The website's dial (`site/data/dial.json`, from `fit_guard.py`) now runs 900-2300, and a strength is simply the
rating the bot imitates and is matched to; Stockfish (already used for hints and reviews) runs in the browser for
the check, skipped if it cannot start or the bot is in time trouble.

The local app, the terminal game and the Lichess bot use the same fit (`bot.guard`, on by default, and
`bot.guard_dial` in the config; `chess_engine.bot.guard.guard_from_config`): for its current rating (so live adaptive
difficulty is followed) the bot takes the fitted carefulness and guard, with one Stockfish judge shared by all games
and closed with the app. A temperature you set yourself is kept, still guarded; `--no-guard` (play.py,
lichess_bot.py) or `bot.guard: false` turns it off, and without Stockfish it is off with a message. Measured on this
laptop, the guard adds about 20-170 ms to a bot move (more candidates to judge at low ratings).

**The guarded bot's strength against Stockfish** (`elo_validation.py --guard`, `reports/elo/..._guarded`; the same
setup as the earlier runs: Stockfish 1320/1600/1900 at 50 ms a move, 20 games a pairing, neighbours too; 460 games,
82 minutes):

| dial | 900 | 1200 | 1500 | 1800 | 2100 | 2300 |
|---|---:|---:|---:|---:|---:|---:|
| measured (Stockfish scale) | 1081 | 1230 | 1227 | 1270 | 1559 | 1562 |
| ladder without the guard | 791 (800) | 979 (1100) | 1009 (1400) | 1093 (1700) | 1117 (2000) | 1143 (2300) |

The guard makes every setting stronger, the top by about 400 points, and the order holds (rank correlation 0.94,
34 Elo per 100 dial points), but in two plateaus: 1200-1800 play alike (intervals about +-90), and so do 2100 and
2300. The measured numbers are on Stockfish's scale, not Lichess's, so they are for comparing settings, not for
reading off a Lichess rating.

## The dial calibrated to game strength (2026-12-06)

The guarded dial matched real players move by move, but not in games: 1200-1800 played alike against Stockfish,
and so did 2100 and 2300, because real players' accuracy barely differs across ratings (about 84.5% to 90%), so
matching it does not separate their strengths. The project's rating estimator could not judge this: it scores
moves with the same model the bot samples from, so it would mostly report back the rating the bot imitates.

`scripts/calibrate_dial.py` measures strength instead. A **strength path** runs from looser than the fitted 900
setting with no guard (positions 500, 700: imitating 900 players), through the per-move fitted settings (900-2300,
now written by `fit_guard.py` to `reports/accuracy/<model>/fitted_dial.json`), to ever stricter settings whose guard
keeps no errors (2500-2900: imitating 2300 players). Each new path bot played Stockfish (1320-2500) and its path
neighbours, 20 games a pairing, and the guarded run's 460 games were reused (840 games, 2 hours 4 minutes):

| path position | 500 | 700 | 900 | 1200 | 1500 | 1800 | 2100 | 2300 | 2500 | 2700 | 2900 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| measured | 416 | 887 | 1104 | 1237 | 1230 | 1271 | 1558 | 1555 | 1676 | 1842 | 2144 |
| label | 683 | 1153 | 1370 | 1500 | 1500 | 1537 | 1823 | 1823 | 1943 | 2108 | 2410 |

The measurements, made non-decreasing, give the labels: the fitted 1500 setting keeps 1500 and every other label is
1500 plus the measured Elo difference. The website's dial (`site/data/dial.json`) now runs 800-2400, each label
playing at the lowest path position with that strength: 800-1100 imitate 900 players more loosely than they play,
with no blunder check (the guarded 900 setting turned out to play like 1370); 1400-1800 run through the fitted
settings (skipping the plateau); 1900-2400 imitate 2300 players with an ever stricter guard. The local app, the
terminal game and the Lichess bot read the same dial, and a label's rating imitated (`input`) now reaches the model.

What this does not settle: the anchor (1500 = the fitted 1500 setting) is an assumption, the steps are Elo
differences on Stockfish's scale at 50 ms a move, and the weakest measurement (path 500: 78 to 594) is wide, so
labels 800-1100 are the least certain. Off the fitted settings the bot no longer errs like the players it imitates:
more often at the bottom, less often at the top. The test that would settle the anchor is rated games on Lichess.


### Checking the calibrated dial with fresh games (2026-12-06)

To check the labels independently, four of them played new games exactly as the website plays them (the calibrated
dial, the label's rating imitated, the guard), against Stockfish 1320-2500 and each other: 460 games, 61 minutes
(`reports/elo/laptop_64x6_best_model_dial_check/`). If the dial is right, a label should measure about
1233 + (label - 1500) on Stockfish's scale (1233 is where the calibration put label 1500):

| label | expected | measured | 95% interval | off by |
|---:|---:|---:|---:|---:|
| 1000 | 733 | 697 | 428 to 874 | -36 |
| 1500 | 1233 | 1300 | 1169 to 1391 | +67 |
| 2000 | 1733 | 1568 | 1468 to 1667 | -165 |
| 2400 | 2133 | 2149 | 2030 to 2260 | +16 |

The scale holds: rank correlation 1.00, 98 Elo of measured strength per 100 points on the dial, and 1000 to 2400
spans 1452 Elo for a promised 1400. Three of four labels land inside their intervals, within 70 Elo. Label 2000 plays
about 165 weaker than it says (its interval just misses): it sits at path 2569, between path 2500 (measured 1676)
and 2700 (1842), and this run measured that stretch lower; the steps around it are uneven (1000 -> 1500 +603,
1500 -> 2000 +268, 2000 -> 2400 +581 for promised 500/500/400). So the dial is right on average and at its ends,
with an error of about 100-170 Elo possible at any one label, the size of the measurement noise; pooling this run's
games into the calibration would even it out but would leave no independent check. The anchor and the scale
(Stockfish's, not Lichess's) are still assumptions only rated games can test.

### Measuring the dial on Lichess: the tool (2026-12-06)

The Stockfish games leave the anchor and the scale open; only Lichess ratings can settle them. The project's
Lichess bot only answered challenges, so `scripts/lichess_strength.py` (with
`chess_engine.eval.lichess_strength`) now sends them: for each dial label (1000, 1500, 2000, 2400 by default) the
BOT account challenges established bots online rated within 150 of the label (at least 500 blitz games, not
provisional, those played least so far first) to rated 3+2 games, playing as the website does, until each label
has 20 counted games. Each label's performance rating (the rating at which its results against the opponents'
Lichess ratings are what Elo expects, with one virtual draw so a perfect score stays finite, and a bootstrap
interval) then says where it plays on Lichess. The client gained `challenge`, `challenge_status`,
`cancel_challenge` and `online_bots`, and a game now returns a record of who won. Tested against a fake Lichess;
not yet run, because it needs a BOT account and its token (`bot:play` and `challenge:read` scopes).

On 2026-12-06 about 250 established bots were online across 800-2800 in blitz, enough near every label. Their
ratings come from a pool that is mostly bots: the Maia bots, which imitate humans of 1100, 1500 and 1900, were
rated about 1390, 1470 and 1680 there, so that pool squeezes human ratings together and the result is the closest
scale to Lichess players, not exactly theirs.

### Refining the dial where the check found it uneven (2026-12-07)

The first check left label 2000 about 165 Elo weak, in a stretch measured at only a few path positions. Five more
positions went in there (1950, 2200, 2400, 2600, 2800), each against the Stockfish levels near its expected
strength and its path neighbours (540 games, 1 hour 56 minutes), and the first check's 460 games were pooled in at
the path positions their labels played (1000 -> 635, 1500 -> 1500, 2000 -> 2569, 2400 -> 2893); 1,840 games in all.

| path position | 1800 | 1950 | 2100 | 2200 | 2300 | 2400 | 2500 | 2569 | 2600 | 2700 | 2800 | 2900 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| measured | 1284 | 1366 | 1554 | 1453 | 1525 | 1538 | 1634 | 1561 | 1598 | 1806 | 1975 | 2134 |

Path 2100 to 2600 is one plateau (about 1450-1630: imitating 2100-2300 players with ever fewer errors kept does not
make the bot stronger), and the strength rises only past it, where the guard keeps no inaccuracies and the sampling
gets close to the likeliest move. The old dial had spread labels 1800-2000 over that plateau. The new dial
(`site/data/dial.json`) runs 800-2350, since the strongest setting measured 2134-2150 (label about 2380), and labels
1800-2350 sit at path 2435-2876. The anchor moved slightly: label 1500 now stands for 1261 on Stockfish's scale.

A fresh check (labels 1500, 1800, 2000, 2200; 460 new games, 84 minutes;
`reports/elo/laptop_64x6_best_model_dial_check2/`), expecting 1261 + (label - 1500):

| label | expected | measured | 95% interval | off by |
|---:|---:|---:|---:|---:|
| 1500 | 1261 | 1258 | 1137 to 1362 | -3 |
| 1800 | 1561 | 1535 | 1455 to 1619 | -26 |
| 2000 | 1761 | 1678 | 1604 to 1753 | -83 |
| 2200 | 1961 | 1965 | 1866 to 2056 | +4 |

Rank correlation 1.00 and 98 Elo per 100 dial points again; the largest error fell from 165 to 83 Elo, and three of
four labels are within 26. Label 2000 is still the weakest (its interval misses by 8): it sits at path 2678, on the
steep climb out of the plateau, where small changes in the settings move the strength most. Measured steps 277 /
143 / 287 for promised 300 / 200 / 200. The scale is still Stockfish's; the Lichess test is what settles the anchor.


## More data on a free GPU, and counting how the site is used (2026-12-11)

### Training on Google Colab

The laptop model (41.7% top-1) was undertrained, not too small: it saw 50,000 games for 80% of one epoch and its
validation loss was still falling. `notebooks/colab_train.ipynb` trains a bigger model (128 channels x 10 blocks)
on 1,000,000 games, 20x the laptop sample, on a free Colab T4 with `configs/colab.yaml`:

- The ~70M positions (~3 GB of shards) do not fit a free machine's memory, so training streams the shards
  (`in_memory: false`).
- Free sessions end after a few hours. The games, the built dataset (as one tar) and the run live on Google
  Drive, so Run all in a new session copies the data back in minutes and resumes from the last checkpoint
  (one every 1,000 steps, about 1M positions).
- The dataset can be built on a CPU runtime, which saves GPU time: Run all builds it, then the train cell says to
  switch to T4 and Run all again. The curves and evaluate cells skip with a note when there is nothing to show.
- Colab's Stop button: each command runs in its own process group, so Stop reaches it only through the
  notebook's `run()`, which sends exactly one Ctrl+C. `train.py` then finishes the step, checkpoints and exits;
  a second Stop ends it at once (SIGTERM, then SIGKILL). Commands run under bash, because Colab's `/bin/sh` is
  dash, which exits on Ctrl+C and hid `train.py`'s clean exit code. Tested on Linux (WSL) with one to three Stops.
- The long build prints a progress line every 2 minutes (`TQDM_MININTERVAL=120`, redraws split on `\r`).

The first run (`colab_128x10`) started on 2026-12-11. Expected: 2-3 hours to build the data, 2-4 hours to train,
over about two sessions. When it finishes, it is compared with `laptop_64x6` on the same test games (the
train/val/test split hashes game ids, so neither model trained on them), and the dial is re-checked before the
bot or the site switch to it. In the browser a pass of the bigger model takes about 9-15 ms (below).

### Counting games and unique users

GoatCounter counts a path once per visitor every 8 hours, so several games in a row at the same settings counted
as one. Actions now send `no_session`, so every game counts. A browser's first visit sends `visitor/new` once (a
flag kept in the browser; no identifier is sent), which counts unique users from 2026-12-11.
`scripts/site_stats.py` adds up visits, unique users and games from GoatCounter's API (needs `GOATCOUNTER_TOKEN`).
Not yet checked live: `no_session` is thinly documented (two games in a row should add 2), and the script's
paging has not met the real API.

### The website's network in WebAssembly SIMD (2026-12-11)

Nearly all of a network pass is its 3x3 convolutions. In plain JavaScript they were near what one core does one
number at a time (about 3.4 billion multiply-adds a second at best; four rearrangements of the loops gained at most
1.3x). `site/js/simd.js` now runs them in WebAssembly SIMD, four numbers per instruction: a module of about 700 bytes
written out instruction by instruction in JavaScript (no compiler, no build step), doing im2col and then a matrix
product that keeps 2 output channels x 16 squares of sums in registers. `engine.js` copies the convolution weights
into its memory when the model loads; browsers without WebAssembly SIMD (before Safari 16.4, Chrome 91, Firefox 89)
keep the JavaScript convolutions.

Measured with `scripts/bench_site.py` (headless Chrome, this laptop; the 128x10 row uses an untrained model of the
Colab size, which runs at the same speed as a trained one, and varied 9-15 ms between runs with the laptop's load):

| | per pass, JavaScript | per pass, SIMD | one side of a 60-move game, with workers |
|---|---:|---:|---:|
| laptop_64x6 (the site's model) | 13.0 ms | 2.0 ms | 2.05 s -> 0.37 s |
| 128x10 (the Colab model) | 79-110 ms | 9-15 ms | about 2.1 s |

So the Colab-size model on the site would be as fast as the small one was before this change. The sums are float32
rather than JavaScript's float64, so probabilities move by under 1e-5: an engine test compares the two paths (same
likeliest move, differences under 1e-5, over 24 positions and ratings), and the PyTorch test vectors still pass for
the trained model and a freshly exported one.

### Half the download: float16 weights (2026-12-11)

`scripts/build_site.py --export` now writes `model.bin` as float16 (`--float32` keeps the old format): the site's
model goes from 2.53 to 1.26 MB, and a 128x10 model would be 7.2 MB instead of 14.3, which matters because most
visitors arrive on phones. `engine.js` tells the two formats apart by the file's size and turns float16 back into
float32 numbers when the model loads. On 50,000 test positions, rounding the laptop model to float16 kept the
likeliest move in 99.94% of positions and top-1 against the human move at 41.83%, and moved the sampling
distribution by 0.03% on average (0.18% at most). The test vectors come from a copy of the model holding exactly the
rounded numbers (`half_precision_model`), so the browser still checks its arithmetic exactly; styles exported for a
float16 site are checked against that same model.

### One command to switch the website to a new model (2026-12-11)

Moving the site to a newly trained model used to mean six scripts in the right order, two of which named the laptop
model in their code. `scripts/switch_model.py <model file>` now runs them all:

1. `accuracy_match.py --save` and 2. `fit_guard.py`: the carefulness and blunder guard per rating, fitted to this
   model's moves;
3. `evaluate_rating_estimation.py`: the temper of the "estimate my rating" feature for this model;
4. `calibrate_dial.py`: the dial measured in games. For a model with no earlier games it now calibrates from
   scratch: all 16 path positions against the Stockfish levels around the laptop model's measurements there (and
   one stronger), plus every neighbour pair, 59 pairings and 1,180 games. The laptop model's dial is rebuilt byte
   for byte as before;
5. the site files: `site/data/dial.json`, `bot.model` in `configs/default.yaml`, `site/model/` and
   `site/data/rating.json` (`build_rating_prior.py` now follows `bot.model` instead of a fixed folder), then the
   site's tests.

Each step is skipped once its result exists and is newer than what it used, so the run (most of a day on a laptop)
can be stopped and continued; `--plan` lists the steps and which are done. Run on the current model, steps 1-4 were
already done and step 5 rewrote the site files to the same bytes. The site's dial test now rebuilds the dial from
the reports of whichever model `bot.model` names.

## The Colab model on the site, and the dial measured on Lichess (2026-12-18 to 12-19)

### Training finished: `colab_128x10_500k`

500,000 games (31.5M positions), two passes, 61,638 steps at batch 1024 in float16 on a free T4. The first tries
kept restarting at step 0: Google Drive was 99% full, and a checkpoint deleted through Colab's Drive mount goes
to Drive's bin, which still counts against the 15 GB, so new checkpoints were silently dropped. The notebook now
checkpoints every 5,000 steps (about 10 minutes) instead of every 1,000, refuses to train with under 0.8 GB free on
Drive, warns while training when it falls under 0.15 GB, and says loudly when it sets aside a run folder that has
no checkpoints.

### Better than the laptop model, at every rating

On the same 172,086 test positions (`scripts/compare_models.py`; none of their games was in either model's
training or validation games):

| | laptop_64x6 | colab_128x10_500k |
|---|---:|---:|
| parameters | 633,052 | 3,578,012 |
| top-1 / top-3 / top-5 | 41.7% / 68.6% / 79.6% | **51.4%** / 79.4% / 88.9% |
| perplexity | 6.83 | 4.50 |
| rating sense (top-1 gain from the real rating) | +0.0 pts | +0.4 pts (+0.1 to +0.7) |
| rating estimate from one game (average error) | 253 Elo | 205 Elo |

The gain is +9.7 points (+9.5 to +10.0) overall and grows with rating: +7.2 at 800-999, +12.2 at 2200+
([report](reports/compare/laptop_64x6_best_model_vs_colab_128x10_500k_best_model/report.md)).
`scripts/switch_model.py` then refitted the guard, the rating estimate and the dial (1,180 games against Stockfish,
overnight) and moved the site, the local app and the Lichess bot to it. Three site tests failed afterwards and were
fixed: the dial's 1500 label had landed on input 1200 (1200 and 1500 measured alike, and 1500.0000000000002 is not
1500; `input_for` now compares with a tolerance and keeps the anchor on a plateau), and two tests held numbers
specific to the laptop model.

### The dial on Lichess: 230-620 too high

`scripts/lichess_strength.py` played rated 3+2 games from the BOT account against established Lichess bots rated
within 150 of each label. 54 games were played before Lichess's challenge limit stopped the run (about 200 challenges
a day, counting the declined ones and the many refused because the other bot had played its 100 bot games that day):

| dial label | games | +/=/- | avg. opponent | Lichess performance (95%) |
|---:|---:|---:|---:|---:|
| 1000 | 14 | 0/1/13 | 1238 | 774 (631 to 909) |
| 1500 | 14 | 1/0/13 | 1493 | 1100 (860 to 1295) |
| 2000 | 13 | 0/1/12 | 1914 | 1454 (1306 to 1600) |
| 2400 | 13 | 0/0/13 | 2527 | 1776 (1648 to 1951) |

Nothing was broken: the games ran 23-152 plies with ordinary openings and ended in 52 mates, a stalemate and a draw.
The labels were simply too high, and more so at the top: performance rose 71 Elo per 100 dial points
([report](reports/lichess/colab_128x10_500k_best_model_strength/report.md)). A game stream that dropped mid-game
had also ended the first attempt; the bot now reconnects (Lichess resends the whole game when a stream is reopened).

**Relabelled on Lichess's scale.** Each tested label played at a known position on the strength path, and that
position has a measured strength on Stockfish's scale. The four Lichess performances lie close to a straight line
in it: **label = 235 + 0.709 x strength**, each performance within 20 Elo of the line. `calibrate_dial.py` now fits
that line (weighted by each performance's interval) whenever the model has Lichess runs
(`reports/lichess/<model>_strength*`, each with a copy of the dial it played) and writes every label as the Lichess
rating its setting plays at. The anchor at 1500 is gone; the settings are unchanged, only their numbers:

| setting (path position) | label before | label now |
|---:|---:|---:|
| 510 (loose, imitating 900 players) | 1000 | 764 |
| 1500 (imitating 1500 players) | 1500 | 1119 |
| 2327 (imitating 2300 players, guarded) | 2000 | 1474 |
| 2613 (strict) | 2400 | 1758 |
| 2878 (strictest, keeps no errors) | not offered | 2000 |

The website's dial runs **800-2000** (it was 1000-2400). The strongest settings were measured against Stockfish
but never offered, because the labels stopped at 2400; on Lichess's scale they reach about 2000.

What this does and does not settle:

- These are Lichess **bot** ratings. Bots mostly play each other, so their pool can drift from the human one, and the
  numbers suggest it does: the settings that make mistakes as often as real 900-2300 players now carry the labels
  1040-1450, a much narrower range. Labels between about 1100 and 1450 imitate real players; below, the bot picks
  more loosely, and above, a stricter Stockfish check removes mistakes. One likely reason, and a direction for the
  error: most opponents were engines, which punish every mistake, while people miss many. A bot that errs like a
  person should score worse against engines than against people, so against people the same settings probably play
  somewhat above their new labels. Maia, which plays a rating's most likely move instead of sampling, sits higher
  (Maia 1500: about 1470). Only games against people can measure that gap.
- At scores near 0% a performance leans on the one virtual draw added to each label, and labels 1800-2000 lie past
  the strongest tested one (1758) on the straight line. A second run with the new labels plays opponents near the
  new numbers, where scores near 50% give much tighter performances:
  `python scripts/lichess_strength.py --labels 900 1200 1500 1800 --out reports/lichess/colab_128x10_500k_best_model_strength_2`,
  then `python scripts/calibrate_dial.py --analyze-only` fits both runs.
- The strength test now keeps the dial it played (`dial.json` in its folder) and refuses a folder whose games were
  played with another dial. When Lichess limits challenges it tries again every 10 minutes for up to 26 hours,
  instead of stopping after 40 minutes. The limit is about 200 challenges a day, and run 1 needed 200 for its 55
  games (61 declined, most of the rest refused by bots that had played their 100 bot games that day). So bots at
  their daily limit are not asked again until Lichess says they are free, a bot that declines is left alone for
  6 hours and one that does not answer for an hour (all kept in `busy.json`).

### How the bot played in those games: bots and people at one rating are not alike

`scripts/lichess_errors.py` judges every move of a strength run with Stockfish (depth 10, the review's thresholds,
as `accuracy_match.py` uses for real players). For the 54 games
([errors](reports/lichess/colab_128x10_500k_best_model_strength/errors.md)):

| old label (avg. opponent) | bot: avg. loss / blunders per 100 | opponents: avg. loss / blunders per 100 |
|---|---:|---:|
| 1000 (1238) | 85 cp / 2.6 | 54 cp / 1.1 |
| 1500 (1493) | 56 cp / 2.4 | 38 cp / 0.5 |
| 2000 (1914) | 47 cp / 0.5 | 18 cp / 0.0 |
| 2400 (2527) | 33 cp / 0.0 | 11 cp / 0.0 |

Real players on the same thresholds (validation games, `reports/accuracy/colab_128x10_500k`) lose on average 78 cp
and blunder 3.5 times per 100 moves at 1400-1599, and 49 cp and 1.1 at 2200+. So the Lichess bots rated about 1240
blundered about as rarely as 2200+ players, and those rated about 1490 lost fewer centipawns per move than 2200+
players do. The old "1500" setting blundered less often (2.4) than real 1500 players (3.5), and still lost 13 of 14
to bots rated about 1490.

Errors in a game depend on its course (a lost position leaves few to make, a winning one is easier to play), so
these compare roughly. But the gap is large: at one Lichess rating, bots err far less per move than people and are
weaker some other way, such as planning. A bot that errs like a person gets punished by them. That makes the
Lichess bot pool a poor stand-in for people. The labels now say what was measured (ratings against Lichess bots),
and the site's note says that people may find the bot somewhat stronger. How much stronger can only be measured
in games against people.

### The model's sense of rating, measured as the bot uses it

The comparison's "rating sense" tells the model a different rating for the mover but keeps the opponent's real
one, and on Lichess the two are close, so the model could still read the level from the opponent. The bot is told
one rating for both sides. `predict_split(..., conditioned_opponent=True)` moves both; on 20,000 test positions with
the Colab model:

| | top-1 gain from the real rating | log-likelihood gain | favourite move differs, 800-999 vs 2200+ |
|---|---:|---:|---:|
| the mover's rating only | +0.40 pts | +0.018 | 35.2% |
| both ratings | +0.56 pts | +0.026 | 33.9% |

So the opponent's rating was hiding only a little. The model does play differently by rating (a different favourite
move in a third of positions), but people of every rating play the same move most of the time, so knowing the
rating predicts few more of their moves. That points more to the data than to how the rating is fed in (every
residual block is already modulated by both ratings and the clocks), though a model built around skill, as Maia-2
is, might still find more.

### Measuring against people: what is in place (2026-12-19)

Two sources, both waiting for games:

- **The website** counts each finished game's strength with its result (`game-end/<result>/<strength>`, anonymous
  as before), and `scripts/site_stats.py` shows players' scores per strength. A strength where players score about
  50% is right for them; but the site does not know their ratings, so this says whether a label is too easy or too
  hard for the people choosing it, not by exactly how much.
- **The Lichess BOT account** answers challenges, from people too: `scripts/lichess_bot.py --match-opponent
  --only-accepted --record reports/lichess/<model>_challenges/games.jsonl` plays at each challenger's rating and
  writes every game down, and `scripts/lichess_people.py` adds up its performance against people and against bots
  separately. `--only-accepted` lets it run beside `lichess_strength.py` on the same account.

Lichess hides bot accounts' game histories from the API (404), so how the bots we played do against people could not
be looked up, and the monthly database (which does have bot games: rated blitz games between a person and a bot are about 1 in 2,400 of all games)
streamed too slowly here (0.3 MB/s) to collect enough.

**Decision (2026-12-19): the labels stay on the scale measured on Lichess (800-2000)** until games against people say
otherwise. It is the only scale measured in rated games; the old labels (anchored on Stockfish games) were 230-620 too
high there. If it is wrong, it is wrong the safer way: a bot a little stronger than its number, rather than a "1500"
that players rated 1100 beat. The site's note already says it may play somewhat stronger against people. Switching
back is one command (`calibrate_dial.py --analyze-only --lichess` with no folders, then copy the dial to the
calibration folder), should the people's games call for it.

### Second Lichess run: the new labels hold (2026-12-19 to 12-20)

The run suggested above played 10 rated 3+2 games at each of the new labels 900/1200/1500/1800, against Lichess
bots within 150 of each ([report](reports/lichess/colab_128x10_500k_best_model_strength_2/report.md)). It waited
out the challenge limit left by run 1 and finished in the night of 2026-12-20:

| dial label | games | +/=/- | avg. opponent | Lichess performance (95%) | off by |
|---:|---:|---:|---:|---:|---:|
| 900 | 10 | 4/1/5 | 939 | 907 (682 to 1110) | +7 |
| 1200 | 10 | 4/2/4 | 1250 | 1250 (1069 to 1443) | +50 |
| 1500 | 10 | 6/1/3 | 1511 | 1612 (1423 to 1838) | +112 |
| 1800 | 10 | 3/1/6 | 1766 | 1663 (1473 to 1815) | -137 |

Every label's interval contains it, the labels are off by +8 on average (run 1: 230-620 too high), and performance
rises 88 Elo per 100 dial points (run 1, on the old labels: 71). With scores between 35% and 65% these performances
lean far less on the virtual draw than run 1's near-0% ones. Endings were ordinary: 34 mates, 4 draws, a resignation
and a stalemate.

**Refitted on both runs (94 games).** `calibrate_dial.py --analyze-only` now fits the line through all eight
performances: **label = 289 + 0.673 x strength** (was 235 + 0.709 x strength from run 1 alone). The settings are
unchanged; their labels move by at most about 40:

| setting (path position) | label after run 1 | label now |
|---:|---:|---:|
| 604 (loose, imitating 900 players) | 900 | 920 |
| 1662 (imitating 1662 players) | 1200 | 1205 |
| 2356 (imitating 2300 players, guarded) | 1500 | 1489 |
| 2634 (strict) | 1800 | 1773 |
| 2900 (strictest, keeps no errors) | 2017 | 1980 |

The dial now runs **800-1950**, since the strictest setting no longer reaches 2000. The 1500 and 1800 labels miss
in opposite directions (+112, -137), where the line puts those settings at 1489 and 1773: either noise (10 games give
an interval of about ±200) or the bot pool flattening near 1600-1700. More games at 1500-1800 would tell them apart,
but neither miss is outside its interval, so the straight line stays.

These are still ratings against Lichess bots. How the labels sit against people waits for the site's counted games
and the accepted challenges (above).

### Counting games given up (2026-12-23)

The first numbers from the site (`site_stats.py`, 2026-12-05 to 12-22): 209 visits, 43 unique users, 138 games
started and 77 finished, of which players won 50, drew 8 and lost 19. A resignation already counts as a loss, but a
game left unfinished by starting another was not counted at all, and a losing game is the likeliest to be left that
way, so players' scores per strength flattered them by an unknown amount. The site now counts such a game as
`game-abandoned/<state>/<strength>`: `unplayed` if the player had not moved yet, else their material at that moment
(`ahead` or `behind` by 2 or more, or `level`). `site_stats.py` shows them beside each strength's score, and the score
again with the games given up while behind counted as losses. A tab closed for good is still not counted: the game
is saved and would carry on at the next visit, so it cannot be told apart from a break.

### On phones, and the player's own rating (2026-12-23)

**Phones.** Most visitors come from phones. In one column (900px and narrower) the play page showed the whole New
game form between the board and the Moves panel, so Hint, Resign and the move buttons were about two screens down
during a game. The game panels now come right under the board (they are hidden until a game starts, so the form
still comes first before one), and the review page likewise puts the move looked at and the coach first and the
form for another game last. Touch screens get a one-line tip instead of the keyboard and right-click help. No page
is wider than a phone screen (`site_screenshots.py` checks; its phone run now emulates touch).

**Your rating (optional).** Players' scores per strength cannot say how far a label is off without knowing who
played. After a game the site now asks, once, for the player's rating (Lichess, Chess.com or FIDE/national); with
it, each standard game without hints is also counted as `rated/<site>/<rating to 100>/<outcome>/<strength>`, the
outcome being win, draw, loss or `gave-up-<level|ahead|behind>`, and the game just finished counts as soon as the
rating is given. "No thanks" is remembered and never asked again; the privacy note links to changing or forgetting
it. `site_stats.py` shows, per strength and rating site, the players' average rating, their score (given up while
behind counted as a loss) and the rating the bot performed at against them. Ratings from different sites are on
different scales, so each site is kept apart.
