# Elo-dial validation: laptop_64x6_best_model

## Summary

- 1,840 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, Stockfish 2200, Stockfish 2500, and bot against bot (path neighbours).
- Rank correlation between the dial and measured strength: **0.98** (1 = strength always rises with the dial). A linear fit gives **52 Elo of measured strength per 100 points on the dial**.
- From 500 to 2900 on the dial, measured strength goes from 432 to 2134 (+1703 Elo for +2400 on the dial).
- 71% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 | vs Stockfish 2200 | vs Stockfish 2500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 432 | 139 to 633 | 0% | - | - | - | - |
| 635 | 687 | 453 to 880 | 0% | 0% | 0% | 0% | 0% |
| 700 | 896 | 742 to 1046 | 10% | - | - | - | - |
| 900 | 1111 | 980 to 1198 | 15% | 5% | 0% | - | - |
| 1200 | 1249 | 1156 to 1315 | 38% | 10% | 0% | - | - |
| 1500 | 1261 | 1186 to 1331 | 40% | 20% | 1% | 0% | 0% |
| 1800 | 1284 | 1214 to 1351 | 48% | 10% | 5% | - | - |
| 1950 | 1366 | 1242 to 1449 | 38% | 30% | 15% | - | - |
| 2100 | 1554 | 1496 to 1633 | 70% | 35% | 22% | - | - |
| 2200 | 1453 | 1355 to 1528 | 60% | 28% | 5% | - | - |
| 2300 | 1525 | 1464 to 1599 | 75% | 42% | 22% | - | - |
| 2400 | 1538 | 1465 to 1620 | 72% | 32% | 10% | 2% | - |
| 2500 | 1634 | 1562 to 1715 | - | 50% | 12% | 10% | 5% |
| 2569 | 1561 | 1485 to 1674 | 65% | 45% | 18% | 8% | 5% |
| 2600 | 1598 | 1509 to 1673 | - | 25% | 12% | 15% | - |
| 2700 | 1806 | 1727 to 1899 | - | 45% | 50% | 20% | 18% |
| 2800 | 1975 | 1875 to 2061 | - | 68% | 52% | 40% | 20% |
| 2893 | 2150 | 2036 to 2265 | 100% | 85% | 55% | 62% | 32% |
| 2900 | 2134 | 2026 to 2236 | - | 70% | 70% | 48% | 52% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 500 -> bot 635 | +255 | 91% |
| bot 635 -> bot 700 | +209 | 97% |
| bot 700 -> bot 900 | +216 | 100% |
| bot 900 -> bot 1200 | +137 | 100% |
| bot 1200 -> bot 1500 | +12 | 58% |
| bot 1500 -> bot 1800 | +23 | 72% |
| bot 1800 -> bot 1950 | +81 | 93% |
| bot 1950 -> bot 2100 | +189 | 100% |
| bot 2100 -> bot 2200 | -102 | 2% |
| bot 2200 -> bot 2300 | +73 | 96% |
| bot 2300 -> bot 2400 | +13 | 57% |
| bot 2400 -> bot 2500 | +96 | 98% |
| bot 2500 -> bot 2569 | -73 | 16% |
| bot 2569 -> bot 2600 | +36 | 71% |
| bot 2600 -> bot 2700 | +209 | 100% |
| bot 2700 -> bot 2800 | +169 | 100% |
| bot 2800 -> bot 2893 | +175 | 99% |
| bot 2893 -> bot 2900 | -16 | 45% |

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
| bot 1500 vs Stockfish 1320 | 40 | 16/0/24 | 40% | 30 | 67 |
| bot 1500 vs Stockfish 1600 | 40 | 8/0/32 | 20% | 28 | 67 |
| bot 1500 vs Stockfish 1900 | 40 | 0/1/39 | 1% | 24 | 62 |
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
| bot 635 vs Stockfish 1320 | 20 | 0/0/20 | 0% | 15 | 46 |
| bot 635 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 16 | 46 |
| bot 635 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 16 | 42 |
| bot 635 vs Stockfish 2200 | 20 | 0/0/20 | 0% | 19 | 36 |
| bot 635 vs Stockfish 2500 | 20 | 0/0/20 | 0% | 17 | 35 |
| bot 1500 vs Stockfish 2200 | 20 | 0/0/20 | 0% | 15 | 69 |
| bot 1500 vs Stockfish 2500 | 20 | 0/0/20 | 0% | 14 | 54 |
| bot 2569 vs Stockfish 1320 | 20 | 13/0/7 | 65% | 13 | 56 |
| bot 2569 vs Stockfish 1600 | 20 | 8/2/10 | 45% | 12 | 84 |
| bot 2569 vs Stockfish 1900 | 20 | 3/1/16 | 18% | 14 | 87 |
| bot 2569 vs Stockfish 2200 | 20 | 1/1/18 | 8% | 8 | 72 |
| bot 2569 vs Stockfish 2500 | 20 | 1/0/19 | 5% | 13 | 67 |
| bot 2893 vs Stockfish 1320 | 20 | 20/0/0 | 100% | 18 | 52 |
| bot 2893 vs Stockfish 1600 | 20 | 16/2/2 | 85% | 18 | 85 |
| bot 2893 vs Stockfish 1900 | 20 | 10/2/8 | 55% | 15 | 99 |
| bot 2893 vs Stockfish 2200 | 20 | 12/1/7 | 62% | 16 | 101 |
| bot 2893 vs Stockfish 2500 | 20 | 4/5/11 | 32% | 8 | 114 |
| bot 635 vs bot 1500 | 20 | 1/0/19 | 5% | 19 | 44 |
| bot 1500 vs bot 2569 | 20 | 3/2/15 | 20% | 15 | 72 |
| bot 2569 vs bot 2893 | 20 | 1/1/18 | 8% | 14 | 66 |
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
| bot 1950 vs Stockfish 1320 | 20 | 7/1/12 | 38% | 11 | 67 |
| bot 1950 vs Stockfish 1600 | 20 | 6/0/14 | 30% | 14 | 72 |
| bot 1950 vs Stockfish 1900 | 20 | 2/2/16 | 15% | 10 | 71 |
| bot 2200 vs Stockfish 1320 | 20 | 12/0/8 | 60% | 16 | 58 |
| bot 2200 vs Stockfish 1600 | 20 | 5/1/14 | 28% | 13 | 87 |
| bot 2200 vs Stockfish 1900 | 20 | 1/0/19 | 5% | 14 | 82 |
| bot 2400 vs Stockfish 1320 | 20 | 14/1/5 | 72% | 16 | 65 |
| bot 2400 vs Stockfish 1600 | 20 | 6/1/13 | 32% | 17 | 92 |
| bot 2400 vs Stockfish 1900 | 20 | 2/0/18 | 10% | 16 | 75 |
| bot 2400 vs Stockfish 2200 | 20 | 0/1/19 | 2% | 14 | 68 |
| bot 2600 vs Stockfish 1600 | 20 | 5/0/15 | 25% | 13 | 75 |
| bot 2600 vs Stockfish 1900 | 20 | 2/1/17 | 12% | 14 | 82 |
| bot 2600 vs Stockfish 2200 | 20 | 3/0/17 | 15% | 15 | 91 |
| bot 2800 vs Stockfish 1600 | 20 | 13/1/6 | 68% | 16 | 80 |
| bot 2800 vs Stockfish 1900 | 20 | 10/1/9 | 52% | 16 | 90 |
| bot 2800 vs Stockfish 2200 | 20 | 5/6/9 | 40% | 13 | 91 |
| bot 2800 vs Stockfish 2500 | 20 | 3/2/15 | 20% | 12 | 80 |
| bot 1800 vs bot 1950 | 20 | 8/0/12 | 40% | 17 | 68 |
| bot 1950 vs bot 2100 | 20 | 5/0/15 | 25% | 17 | 81 |
| bot 2100 vs bot 2200 | 20 | 12/2/6 | 65% | 13 | 83 |
| bot 2200 vs bot 2300 | 20 | 9/3/8 | 52% | 13 | 81 |
| bot 2300 vs bot 2400 | 20 | 9/2/9 | 50% | 15 | 93 |
| bot 2400 vs bot 2500 | 20 | 10/1/9 | 52% | 14 | 84 |
| bot 2500 vs bot 2600 | 20 | 11/1/8 | 57% | 14 | 72 |
| bot 2600 vs bot 2700 | 20 | 7/2/11 | 40% | 15 | 66 |
| bot 2700 vs bot 2800 | 20 | 5/3/12 | 32% | 12 | 84 |
| bot 2800 vs bot 2900 | 20 | 4/4/12 | 30% | 11 | 87 |

**How games ended:** adjudicated (decisive advantage) 1311, checkmate 432, threefold repetition 58, insufficient material 26, stalemate 10, fifty-move rule 3

## Setup and caveats

- Model `checkpoints/laptop_64x6/best_model.pt`; each bot is one position on a strength path (its rating imitated, carefulness and blunder guard are in `calibration.md`), from loose sampling without the guard to the guard keeping no errors.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
- Run time: 116 minutes.
