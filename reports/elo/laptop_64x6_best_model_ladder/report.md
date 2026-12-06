# Elo-dial validation: laptop_64x6_best_model

## Summary

- 460 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, and bot against bot (adjacent).
- Rank correlation between the dial and measured strength: **1.00** (1 = strength always rises with the dial). A linear fit gives **21 Elo of measured strength per 100 points on the dial**.
- From 800 to 2300 on the dial, measured strength goes from 791 to 1143 (+351 Elo for +1500 on the dial).
- 74% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 |
|---|---:|---:|---:|---:|---:|
| 800 | 791 | 604 to 926 | 0% | 0% | 0% |
| 1100 | 979 | 847 to 1083 | 15% | 0% | 0% |
| 1400 | 1009 | 884 to 1120 | 25% | 5% | 0% |
| 1700 | 1093 | 973 to 1185 | 20% | 5% | 0% |
| 2000 | 1117 | 1001 to 1204 | 30% | 5% | 5% |
| 2300 | 1143 | 1042 to 1229 | 12% | 0% | 5% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 800 -> bot 1100 | +187 | 100% |
| bot 1100 -> bot 1400 | +31 | 66% |
| bot 1400 -> bot 1700 | +83 | 90% |
| bot 1700 -> bot 2000 | +25 | 65% |
| bot 2000 -> bot 2300 | +25 | 69% |

![Scores](score_matrix.png)

## Every pairing

| pairing | games | +/=/- (first player) | score | judged | avg. plies |
|---|---:|---:|---:|---:|---:|
| bot 800 vs Stockfish 1320 | 20 | 0/0/20 | 0% | 14 | 58 |
| bot 800 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 14 | 48 |
| bot 800 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 19 | 45 |
| bot 1100 vs Stockfish 1320 | 20 | 3/0/17 | 15% | 14 | 64 |
| bot 1100 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 17 | 48 |
| bot 1100 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 16 | 60 |
| bot 1400 vs Stockfish 1320 | 20 | 5/0/15 | 25% | 12 | 56 |
| bot 1400 vs Stockfish 1600 | 20 | 1/0/19 | 5% | 16 | 63 |
| bot 1400 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 14 | 59 |
| bot 1700 vs Stockfish 1320 | 20 | 4/0/16 | 20% | 13 | 62 |
| bot 1700 vs Stockfish 1600 | 20 | 1/0/19 | 5% | 16 | 69 |
| bot 1700 vs Stockfish 1900 | 20 | 0/0/20 | 0% | 14 | 65 |
| bot 2000 vs Stockfish 1320 | 20 | 6/0/14 | 30% | 14 | 58 |
| bot 2000 vs Stockfish 1600 | 20 | 1/0/19 | 5% | 13 | 63 |
| bot 2000 vs Stockfish 1900 | 20 | 1/0/19 | 5% | 14 | 61 |
| bot 2300 vs Stockfish 1320 | 20 | 2/1/17 | 12% | 13 | 77 |
| bot 2300 vs Stockfish 1600 | 20 | 0/0/20 | 0% | 13 | 72 |
| bot 2300 vs Stockfish 1900 | 20 | 1/0/19 | 5% | 16 | 55 |
| bot 800 vs bot 1100 | 20 | 6/0/14 | 30% | 19 | 48 |
| bot 1100 vs bot 1400 | 20 | 9/2/9 | 50% | 15 | 59 |
| bot 1400 vs bot 1700 | 20 | 6/0/14 | 30% | 15 | 59 |
| bot 1700 vs bot 2000 | 20 | 7/2/11 | 40% | 14 | 60 |
| bot 2000 vs bot 2300 | 20 | 5/2/13 | 30% | 14 | 65 |

**How games ended:** adjudicated (decisive advantage) 339, checkmate 114, threefold repetition 5, insufficient material 1, stalemate 1

## Setup and caveats

- Model `checkpoints/laptop_64x6/best_model.pt`; bots sample with temperature 0.5.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
- Run time: 40 minutes.
