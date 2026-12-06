# Elo-dial validation: laptop_64x6_best_model

## Summary

- 460 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, and bot against bot (adjacent).
- Rank correlation between the dial and measured strength: **0.09** (1 = strength always rises with the dial). A linear fit gives **1 Elo of measured strength per 100 points on the dial**.
- From 800 to 2300 on the dial, measured strength goes from 1056 to 1097 (+42 Elo for +1500 on the dial).
- 71% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 |
|---|---:|---:|---:|---:|---:|
| 800 | 1056 | 913 to 1161 | 20% | 0% | 0% |
| 1100 | 1106 | 996 to 1211 | 35% | 5% | 0% |
| 1400 | 1145 | 1036 to 1253 | 30% | 0% | 0% |
| 1700 | 1018 | 902 to 1113 | 22% | 0% | 0% |
| 2000 | 1130 | 1022 to 1215 | 25% | 10% | 0% |
| 2300 | 1097 | 985 to 1184 | 15% | 0% | 0% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 800 -> bot 1100 | +50 | 76% |
| bot 1100 -> bot 1400 | +39 | 80% |
| bot 1400 -> bot 1700 | -127 | 0% |
| bot 1700 -> bot 2000 | +113 | 97% |
| bot 2000 -> bot 2300 | -33 | 22% |

![Scores](score_matrix.png)

## Every pairing

| pairing | games | +/=/- (first player) | score | judged | avg. plies |
|---|---:|---:|---:|---:|---:|
| bot 800 vs Stockfish 1320 | 20 | 4/0/16 | 20% | 12 | 46 |
| bot 800 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 12 | 62 |
| bot 800 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 12 | 60 |
| bot 1100 vs Stockfish 1320 | 20 | 7/0/13 | 35% | 12 | 53 |
| bot 1100 vs Stockfish 1600 | 20 | 1/0/19 | 5% | 15 | 78 |
| bot 1100 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 15 | 61 |
| bot 1400 vs Stockfish 1320 | 20 | 6/0/14 | 30% | 14 | 75 |
| bot 1400 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 12 | 62 |
| bot 1400 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 14 | 65 |
| bot 1700 vs Stockfish 1320 | 20 | 4/1/15 | 22% | 13 | 70 |
| bot 1700 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 14 | 66 |
| bot 1700 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 15 | 67 |
| bot 2000 vs Stockfish 1320 | 20 | 5/0/15 | 25% | 16 | 68 |
| bot 2000 vs Stockfish 1600 | 20 | 2/0/18 | 10% | 17 | 68 |
| bot 2000 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 15 | 62 |
| bot 2300 vs Stockfish 1320 | 20 | 3/0/17 | 15% | 15 | 73 |
| bot 2300 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 11 | 72 |
| bot 2300 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 13 | 56 |
| bot 800 vs bot 1100 | 20 | 9/0/11 | 45% | 19 | 54 |
| bot 1100 vs bot 1400 | 20 | 7/0/13 | 35% | 14 | 59 |
| bot 1400 vs bot 1700 | 20 | 12/1/7 | 62% | 13 | 59 |
| bot 1700 vs bot 2000 | 20 | 4/2/14 | 25% | 16 | 77 |
| bot 2000 vs bot 2300 | 20 | 8/1/11 | 42% | 16 | 64 |

**How games ended:** adjudicated (decisive advantage) 325, checkmate 130, threefold repetition 3, fifty-move rule 1, insufficient material 1

## Setup and caveats

- Model `checkpoints/laptop_64x6/best_model.pt`; bots sample with temperature 0.5.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
- Run time: 42 minutes.
