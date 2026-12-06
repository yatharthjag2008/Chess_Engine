# Elo-dial validation: laptop_64x6_best_model

## Summary

- 840 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, Stockfish 2200, Stockfish 2500, and bot against bot (path neighbours).
- Rank correlation between the dial and measured strength: **0.98** (1 = strength always rises with the dial). A linear fit gives **54 Elo of measured strength per 100 points on the dial**.
- From 500 to 2900 on the dial, measured strength goes from 416 to 2144 (+1727 Elo for +2400 on the dial).
- 71% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 | vs Stockfish 2200 | vs Stockfish 2500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 416 | 78 to 594 | 0% | - | - | - | - |
| 700 | 887 | 702 to 1008 | 10% | - | - | - | - |
| 900 | 1104 | 1004 to 1183 | 15% | 5% | 0% | - | - |
| 1200 | 1237 | 1156 to 1329 | 38% | 10% | 0% | - | - |
| 1500 | 1230 | 1138 to 1316 | 40% | 15% | 2% | - | - |
| 1800 | 1271 | 1197 to 1364 | 48% | 10% | 5% | - | - |
| 2100 | 1558 | 1478 to 1653 | 70% | 35% | 22% | - | - |
| 2300 | 1555 | 1461 to 1631 | 75% | 42% | 22% | - | - |
| 2500 | 1676 | 1592 to 1759 | - | 50% | 12% | 10% | 5% |
| 2700 | 1842 | 1754 to 1946 | - | 45% | 50% | 20% | 18% |
| 2900 | 2144 | 2028 to 2285 | - | 70% | 70% | 48% | 52% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 500 -> bot 700 | +471 | 100% |
| bot 700 -> bot 900 | +217 | 100% |
| bot 900 -> bot 1200 | +133 | 100% |
| bot 1200 -> bot 1500 | -7 | 46% |
| bot 1500 -> bot 1800 | +41 | 80% |
| bot 1800 -> bot 2100 | +287 | 100% |
| bot 2100 -> bot 2300 | -3 | 45% |
| bot 2300 -> bot 2500 | +121 | 100% |
| bot 2500 -> bot 2700 | +165 | 100% |
| bot 2700 -> bot 2900 | +302 | 100% |

![Scores](score_matrix.png)

## Every pairing

| pairing | games | +/=/- (first player) | score | judged | avg. plies |
|---|---:|---:|---:|---:|---:|
| bot 900 vs Stockfish 1320 | 20 | 3/0/17 | 15% | 11 | 58 |
| bot 900 vs Stockfish 1600 | 20 | 1/0/19 | 5% | 11 | 68 |
| bot 900 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 12 | 49 |
| bot 1200 vs Stockfish 1320 | 20 | 7/1/12 | 38% | 14 | 62 |
| bot 1200 vs Stockfish 1600 | 20 | 2/0/18 | 10% | 16 | 65 |
| bot 1200 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 12 | 65 |
| bot 1500 vs Stockfish 1320 | 20 | 8/0/12 | 40% | 17 | 68 |
| bot 1500 vs Stockfish 1600 | 20 | 3/0/17 | 15% | 11 | 64 |
| bot 1500 vs Stockfish 1900 | 20 | 0/1/19 | 2% | 13 | 63 |
| bot 1800 vs Stockfish 1320 | 20 | 9/1/10 | 48% | 14 | 71 |
| bot 1800 vs Stockfish 1600 | 20 | 2/0/18 | 10% | 14 | 76 |
| bot 1800 vs Stockfish 1900 | 20 | 1/0/19 | 5% | 12 | 74 |
| bot 2100 vs Stockfish 1320 | 20 | 14/0/6 | 70% | 18 | 59 |
| bot 2100 vs Stockfish 1600 | 20 | 5/4/11 | 35% | 13 | 101 |
| bot 2100 vs Stockfish 1900 | 20 | 4/1/15 | 22% | 13 | 82 |
| bot 2300 vs Stockfish 1320 | 20 | 15/0/5 | 75% | 17 | 65 |
| bot 2300 vs Stockfish 1600 | 20 | 8/1/11 | 42% | 15 | 95 |
| bot 2300 vs Stockfish 1900 | 20 | 4/1/15 | 22% | 16 | 85 |
| bot 900 vs bot 1200 | 20 | 6/2/12 | 35% | 14 | 65 |
| bot 1200 vs bot 1500 | 20 | 11/1/8 | 57% | 16 | 80 |
| bot 1500 vs bot 1800 | 20 | 8/1/11 | 42% | 17 | 72 |
| bot 1800 vs bot 2100 | 20 | 1/2/17 | 10% | 14 | 91 |
| bot 2100 vs bot 2300 | 20 | 8/5/7 | 52% | 12 | 82 |
| bot 500 vs Stockfish 1320 | 20 | 0/0/20 | 0% | 18 | 30 |
| bot 700 vs Stockfish 1320 | 20 | 2/0/18 | 10% | 15 | 50 |
| bot 2500 vs Stockfish 1600 | 20 | 9/2/9 | 50% | 11 | 83 |
| bot 2500 vs Stockfish 1900 | 20 | 2/1/17 | 12% | 15 | 78 |
| bot 2500 vs Stockfish 2200 | 20 | 2/0/18 | 10% | 14 | 67 |
| bot 2500 vs Stockfish 2500 | 20 | 1/0/19 | 5% | 11 | 64 |
| bot 2700 vs Stockfish 1600 | 20 | 9/0/11 | 45% | 14 | 81 |
| bot 2700 vs Stockfish 1900 | 20 | 10/0/10 | 50% | 16 | 91 |
| bot 2700 vs Stockfish 2200 | 20 | 2/4/14 | 20% | 12 | 82 |
| bot 2700 vs Stockfish 2500 | 20 | 2/3/15 | 18% | 13 | 90 |
| bot 2900 vs Stockfish 1600 | 20 | 14/0/6 | 70% | 15 | 78 |
| bot 2900 vs Stockfish 1900 | 20 | 14/0/6 | 70% | 17 | 92 |
| bot 2900 vs Stockfish 2200 | 20 | 8/3/9 | 48% | 13 | 118 |
| bot 2900 vs Stockfish 2500 | 20 | 10/1/9 | 52% | 17 | 112 |
| bot 500 vs bot 700 | 20 | 1/0/19 | 5% | 19 | 44 |
| bot 700 vs bot 900 | 20 | 3/1/16 | 18% | 16 | 65 |
| bot 2300 vs bot 2500 | 20 | 5/2/13 | 30% | 14 | 76 |
| bot 2500 vs bot 2700 | 20 | 5/4/11 | 35% | 10 | 78 |
| bot 2700 vs bot 2900 | 20 | 4/2/14 | 25% | 12 | 78 |

**How games ended:** adjudicated (decisive advantage) 594, checkmate 202, threefold repetition 23, insufficient material 13, stalemate 5, fifty-move rule 3

## Setup and caveats

- Model `checkpoints/laptop_64x6/best_model.pt`; each bot is one position on a strength path (its rating imitated, carefulness and blunder guard are in `calibration.md`), from loose sampling without the guard to the guard keeping no errors.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
- Run time: 124 minutes.
