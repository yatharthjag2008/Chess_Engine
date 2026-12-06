# Elo-dial validation: laptop_64x6_best_model

## Summary

- 460 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, and bot against bot (adjacent).
- Rank correlation between the dial and measured strength: **0.94** (1 = strength always rises with the dial). A linear fit gives **34 Elo of measured strength per 100 points on the dial**.
- From 900 to 2300 on the dial, measured strength goes from 1081 to 1562 (+481 Elo for +1400 on the dial).
- 70% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 |
|---|---:|---:|---:|---:|---:|
| 900 | 1081 | 937 to 1183 | 15% | 5% | 0% |
| 1200 | 1230 | 1114 to 1320 | 38% | 10% | 0% |
| 1500 | 1227 | 1130 to 1307 | 40% | 15% | 2% |
| 1800 | 1270 | 1187 to 1352 | 48% | 10% | 5% |
| 2100 | 1559 | 1477 to 1643 | 70% | 35% | 22% |
| 2300 | 1562 | 1469 to 1675 | 75% | 42% | 22% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 900 -> bot 1200 | +149 | 100% |
| bot 1200 -> bot 1500 | -3 | 45% |
| bot 1500 -> bot 1800 | +43 | 82% |
| bot 1800 -> bot 2100 | +289 | 100% |
| bot 2100 -> bot 2300 | +3 | 52% |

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

**How games ended:** adjudicated (decisive advantage) 322, checkmate 117, threefold repetition 9, insufficient material 7, stalemate 3, fifty-move rule 2

## Setup and caveats

- Model `checkpoints/laptop_64x6/best_model.pt`; bots play as on the website: the fitted dial `site/data/dial.json` sets each rating's carefulness, and the blunder guard (Stockfish depth 10) judges the moves they might play, keeping only the fitted share of the chance of inaccuracies, mistakes and blunders.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
- Run time: 82 minutes.
