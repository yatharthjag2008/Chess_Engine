# Elo-dial validation: colab_128x10_500k_best_model

## Summary

- 1,180 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, Stockfish 2200, Stockfish 2500, and bot against bot (path neighbours).
- Rank correlation between the dial and measured strength: **0.99** (1 = strength always rises with the dial). A linear fit gives **64 Elo of measured strength per 100 points on the dial**.
- From 500 to 2900 on the dial, measured strength goes from 725 to 2513 (+1787 Elo for +2400 on the dial).
- 71% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 | vs Stockfish 2200 | vs Stockfish 2500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 | 725 | 374 to 878 | 0% | - | - | - | - |
| 700 | 1138 | 1026 to 1232 | 25% | - | - | - | - |
| 900 | 1131 | 1016 to 1212 | 28% | 0% | - | - | - |
| 1200 | 1253 | 1137 to 1353 | 48% | 15% | - | - | - |
| 1500 | 1242 | 1144 to 1328 | 35% | 8% | - | - | - |
| 1800 | 1458 | 1372 to 1530 | 78% | 20% | 5% | - | - |
| 1950 | 1467 | 1389 to 1546 | 70% | 28% | 20% | - | - |
| 2100 | 1682 | 1611 to 1768 | 90% | 57% | 22% | - | - |
| 2200 | 1698 | 1624 to 1793 | 82% | 62% | 38% | - | - |
| 2300 | 1711 | 1634 to 1785 | 88% | 55% | 40% | - | - |
| 2400 | 1841 | 1774 to 1910 | - | 72% | 22% | 30% | - |
| 2500 | 2014 | 1940 to 2104 | - | 68% | 68% | 45% | - |
| 2600 | 2111 | 2031 to 2205 | - | 85% | 72% | 40% | - |
| 2700 | 2391 | 2312 to 2480 | - | 90% | 75% | 82% | 60% |
| 2800 | 2406 | 2329 to 2480 | - | 95% | 90% | 75% | 57% |
| 2900 | 2513 | 2439 to 2605 | - | 95% | 88% | 80% | 72% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 500 -> bot 700 | +413 | 100% |
| bot 700 -> bot 900 | -7 | 42% |
| bot 900 -> bot 1200 | +122 | 99% |
| bot 1200 -> bot 1500 | -11 | 42% |
| bot 1500 -> bot 1800 | +216 | 100% |
| bot 1800 -> bot 1950 | +9 | 58% |
| bot 1950 -> bot 2100 | +215 | 100% |
| bot 2100 -> bot 2200 | +16 | 66% |
| bot 2200 -> bot 2300 | +13 | 53% |
| bot 2300 -> bot 2400 | +130 | 100% |
| bot 2400 -> bot 2500 | +173 | 100% |
| bot 2500 -> bot 2600 | +97 | 98% |
| bot 2600 -> bot 2700 | +280 | 100% |
| bot 2700 -> bot 2800 | +15 | 61% |
| bot 2800 -> bot 2900 | +107 | 98% |

![Scores](score_matrix.png)

## Every pairing

| pairing | games | +/=/- (first player) | score | judged | avg. plies |
|---|---:|---:|---:|---:|---:|
| bot 500 vs Stockfish 1320 | 20 | 0/0/20 | 0% | 16 | 39 |
| bot 700 vs Stockfish 1320 | 20 | 5/0/15 | 25% | 15 | 54 |
| bot 900 vs Stockfish 1320 | 20 | 5/1/14 | 28% | 12 | 74 |
| bot 900 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 16 | 45 |
| bot 1200 vs Stockfish 1320 | 20 | 9/1/10 | 48% | 15 | 66 |
| bot 1200 vs Stockfish 1600 | 20 | 3/0/17 | 15% | 13 | 70 |
| bot 1500 vs Stockfish 1320 | 20 | 7/0/13 | 35% | 12 | 71 |
| bot 1500 vs Stockfish 1600 | 20 | 1/1/18 | 8% | 15 | 96 |
| bot 1800 vs Stockfish 1320 | 20 | 15/1/4 | 78% | 14 | 73 |
| bot 1800 vs Stockfish 1600 | 20 | 4/0/16 | 20% | 16 | 112 |
| bot 1800 vs Stockfish 1900 | 20 | 1/0/19 | 5% | 15 | 86 |
| bot 1950 vs Stockfish 1320 | 20 | 14/0/6 | 70% | 14 | 62 |
| bot 1950 vs Stockfish 1600 | 20 | 5/1/14 | 28% | 9 | 73 |
| bot 1950 vs Stockfish 1900 | 20 | 4/0/16 | 20% | 15 | 82 |
| bot 2100 vs Stockfish 1320 | 20 | 18/0/2 | 90% | 19 | 58 |
| bot 2100 vs Stockfish 1600 | 20 | 11/1/8 | 57% | 15 | 89 |
| bot 2100 vs Stockfish 1900 | 20 | 4/1/15 | 22% | 12 | 97 |
| bot 2200 vs Stockfish 1320 | 20 | 16/1/3 | 82% | 17 | 63 |
| bot 2200 vs Stockfish 1600 | 20 | 12/1/7 | 62% | 15 | 79 |
| bot 2200 vs Stockfish 1900 | 20 | 7/1/12 | 38% | 14 | 85 |
| bot 2300 vs Stockfish 1320 | 20 | 17/1/2 | 88% | 18 | 59 |
| bot 2300 vs Stockfish 1600 | 20 | 9/4/7 | 55% | 13 | 102 |
| bot 2300 vs Stockfish 1900 | 20 | 8/0/12 | 40% | 14 | 89 |
| bot 2400 vs Stockfish 1600 | 20 | 14/1/5 | 72% | 17 | 76 |
| bot 2400 vs Stockfish 1900 | 20 | 4/1/15 | 22% | 13 | 119 |
| bot 2400 vs Stockfish 2200 | 20 | 4/4/12 | 30% | 12 | 96 |
| bot 2500 vs Stockfish 1600 | 20 | 13/1/6 | 68% | 15 | 59 |
| bot 2500 vs Stockfish 1900 | 20 | 13/1/6 | 68% | 17 | 84 |
| bot 2500 vs Stockfish 2200 | 20 | 8/2/10 | 45% | 11 | 83 |
| bot 2600 vs Stockfish 1600 | 20 | 17/0/3 | 85% | 16 | 77 |
| bot 2600 vs Stockfish 1900 | 20 | 14/1/5 | 72% | 19 | 84 |
| bot 2600 vs Stockfish 2200 | 20 | 4/8/8 | 40% | 10 | 98 |
| bot 2700 vs Stockfish 1600 | 20 | 18/0/2 | 90% | 18 | 76 |
| bot 2700 vs Stockfish 1900 | 20 | 15/0/5 | 75% | 18 | 83 |
| bot 2700 vs Stockfish 2200 | 20 | 14/5/1 | 82% | 14 | 108 |
| bot 2700 vs Stockfish 2500 | 20 | 10/4/6 | 60% | 12 | 115 |
| bot 2800 vs Stockfish 1600 | 20 | 19/0/1 | 95% | 19 | 70 |
| bot 2800 vs Stockfish 1900 | 20 | 17/2/1 | 90% | 17 | 93 |
| bot 2800 vs Stockfish 2200 | 20 | 13/4/3 | 75% | 15 | 97 |
| bot 2800 vs Stockfish 2500 | 20 | 9/5/6 | 57% | 13 | 110 |
| bot 2900 vs Stockfish 1600 | 20 | 18/2/0 | 95% | 16 | 67 |
| bot 2900 vs Stockfish 1900 | 20 | 16/3/1 | 88% | 13 | 93 |
| bot 2900 vs Stockfish 2200 | 20 | 14/4/2 | 80% | 14 | 86 |
| bot 2900 vs Stockfish 2500 | 20 | 12/5/3 | 72% | 14 | 105 |
| bot 500 vs bot 700 | 20 | 2/0/18 | 10% | 19 | 50 |
| bot 700 vs bot 900 | 20 | 10/1/9 | 52% | 13 | 65 |
| bot 900 vs bot 1200 | 20 | 7/1/12 | 38% | 15 | 74 |
| bot 1200 vs bot 1500 | 20 | 9/0/11 | 45% | 16 | 72 |
| bot 1500 vs bot 1800 | 20 | 4/1/15 | 22% | 16 | 83 |
| bot 1800 vs bot 1950 | 20 | 9/3/8 | 52% | 13 | 90 |
| bot 1950 vs bot 2100 | 20 | 3/1/16 | 18% | 16 | 85 |
| bot 2100 vs bot 2200 | 20 | 7/4/9 | 45% | 13 | 94 |
| bot 2200 vs bot 2300 | 20 | 5/6/9 | 40% | 12 | 88 |
| bot 2300 vs bot 2400 | 20 | 3/3/14 | 22% | 12 | 86 |
| bot 2400 vs bot 2500 | 20 | 4/2/14 | 25% | 10 | 79 |
| bot 2500 vs bot 2600 | 20 | 5/5/10 | 38% | 10 | 102 |
| bot 2600 vs bot 2700 | 20 | 4/4/12 | 30% | 9 | 95 |
| bot 2700 vs bot 2800 | 20 | 9/5/6 | 57% | 8 | 97 |
| bot 2800 vs bot 2900 | 20 | 3/8/9 | 35% | 9 | 106 |

**How games ended:** adjudicated (decisive advantage) 838, checkmate 230, threefold repetition 82, insufficient material 20, stalemate 9, fifty-move rule 1

## Setup and caveats

- Model `checkpoints/colab_128x10_500k/best_model.pt`; each bot is one position on a strength path (its rating imitated, carefulness and blunder guard are in `calibration.md`), from loose sampling without the guard to the guard keeping no errors.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
