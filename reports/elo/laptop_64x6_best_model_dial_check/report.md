# Elo-dial validation: laptop_64x6_best_model

## Summary

- 460 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, Stockfish 2200, Stockfish 2500, and bot against bot (adjacent).
- Rank correlation between the dial and measured strength: **1.00** (1 = strength always rises with the dial). A linear fit gives **98 Elo of measured strength per 100 points on the dial**.
- From 1000 to 2400 on the dial, measured strength goes from 697 to 2149 (+1452 Elo for +1400 on the dial).
- 73% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 | vs Stockfish 2200 | vs Stockfish 2500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 697 | 428 to 874 | 0% | 0% | 0% | 0% | 0% |
| 1500 | 1300 | 1169 to 1391 | 40% | 25% | 0% | 0% | 0% |
| 2000 | 1568 | 1468 to 1667 | 65% | 45% | 18% | 8% | 5% |
| 2400 | 2149 | 2030 to 2260 | 100% | 85% | 55% | 62% | 32% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 1000 -> bot 1500 | +603 | 100% |
| bot 1500 -> bot 2000 | +268 | 100% |
| bot 2000 -> bot 2400 | +581 | 100% |

![Scores](score_matrix.png)

## Every pairing

| pairing | games | +/=/- (first player) | score | judged | avg. plies |
|---|---:|---:|---:|---:|---:|
| bot 1000 vs Stockfish 1320 | 20 | 0/0/20 | 0% | 15 | 46 |
| bot 1000 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 16 | 46 |
| bot 1000 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 16 | 42 |
| bot 1000 vs Stockfish 2200 | 20 | 0/0/20 | 0% | 19 | 36 |
| bot 1000 vs Stockfish 2500 | 20 | 0/0/20 | 0% | 17 | 35 |
| bot 1500 vs Stockfish 1320 | 20 | 8/0/12 | 40% | 13 | 66 |
| bot 1500 vs Stockfish 1600 | 20 | 5/0/15 | 25% | 17 | 70 |
| bot 1500 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 11 | 62 |
| bot 1500 vs Stockfish 2200 | 20 | 0/0/20 | 0% | 15 | 69 |
| bot 1500 vs Stockfish 2500 | 20 | 0/0/20 | 0% | 14 | 54 |
| bot 2000 vs Stockfish 1320 | 20 | 13/0/7 | 65% | 13 | 56 |
| bot 2000 vs Stockfish 1600 | 20 | 8/2/10 | 45% | 12 | 84 |
| bot 2000 vs Stockfish 1900 | 20 | 3/1/16 | 18% | 14 | 87 |
| bot 2000 vs Stockfish 2200 | 20 | 1/1/18 | 8% | 8 | 72 |
| bot 2000 vs Stockfish 2500 | 20 | 1/0/19 | 5% | 13 | 67 |
| bot 2400 vs Stockfish 1320 | 20 | 20/0/0 | 100% | 18 | 52 |
| bot 2400 vs Stockfish 1600 | 20 | 16/2/2 | 85% | 18 | 85 |
| bot 2400 vs Stockfish 1900 | 20 | 10/2/8 | 55% | 15 | 99 |
| bot 2400 vs Stockfish 2200 | 20 | 12/1/7 | 62% | 16 | 101 |
| bot 2400 vs Stockfish 2500 | 20 | 4/5/11 | 32% | 8 | 114 |
| bot 1000 vs bot 1500 | 20 | 1/0/19 | 5% | 19 | 44 |
| bot 1500 vs bot 2000 | 20 | 3/2/15 | 20% | 15 | 72 |
| bot 2000 vs bot 2400 | 20 | 1/1/18 | 8% | 14 | 66 |

**How games ended:** adjudicated (decisive advantage) 336, checkmate 107, threefold repetition 7, insufficient material 7, stalemate 3

## Setup and caveats

- Model `checkpoints/laptop_64x6/best_model.pt`; bots play as on the website: the fitted dial `site/data/dial.json` sets each rating's carefulness, and the blunder guard (Stockfish depth 10) judges the moves they might play, keeping only the fitted share of the chance of inaccuracies, mistakes and blunders.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
- Run time: 61 minutes.
