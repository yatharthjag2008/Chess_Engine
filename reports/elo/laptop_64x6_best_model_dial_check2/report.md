# Elo-dial validation: laptop_64x6_best_model

## Summary

- 460 games: every bot setting against Stockfish 1320, Stockfish 1600, Stockfish 1900, Stockfish 2200, Stockfish 2500, and bot against bot (adjacent).
- Rank correlation between the dial and measured strength: **1.00** (1 = strength always rises with the dial). A linear fit gives **98 Elo of measured strength per 100 points on the dial**.
- From 1500 to 2200 on the dial, measured strength goes from 1258 to 1965 (+707 Elo for +700 on the dial).
- 69% of games were decided by the judge (the bots never resign).

![Dial vs. measured strength](dial_vs_measured.png)

## Measured strength per setting

| dial | measured Elo | 95% interval | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 1900 | vs Stockfish 2200 | vs Stockfish 2500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1500 | 1258 | 1137 to 1362 | 30% | 15% | 5% | 0% | 2% |
| 1800 | 1535 | 1455 to 1619 | 80% | 20% | 5% | 2% | 5% |
| 2000 | 1678 | 1604 to 1753 | 100% | 52% | 20% | 20% | 10% |
| 2200 | 1965 | 1866 to 2056 | 85% | 85% | 45% | 28% | 25% |

**Each step up the dial**

| step | measured gap | chance the higher setting is stronger |
|---|---:|---:|
| bot 1500 -> bot 1800 | +277 | 100% |
| bot 1800 -> bot 2000 | +143 | 100% |
| bot 2000 -> bot 2200 | +287 | 100% |

![Scores](score_matrix.png)

## Every pairing

| pairing | games | +/=/- (first player) | score | judged | avg. plies |
|---|---:|---:|---:|---:|---:|
| bot 1500 vs Stockfish 1320 | 20 | 6/0/14 | 30% | 13 | 61 |
| bot 1500 vs Stockfish 1600 | 20 | 3/0/17 | 15% | 15 | 66 |
| bot 1500 vs Stockfish 1900 | 20 | 1/0/19 | 5% | 16 | 64 |
| bot 1500 vs Stockfish 2200 | 20 | 0/0/20 | 0% | 14 | 62 |
| bot 1500 vs Stockfish 2500 | 20 | 0/1/19 | 2% | 15 | 61 |
| bot 1800 vs Stockfish 1320 | 20 | 16/0/4 | 80% | 18 | 65 |
| bot 1800 vs Stockfish 1600 | 20 | 3/2/15 | 20% | 9 | 76 |
| bot 1800 vs Stockfish 1900 | 20 | 0/2/18 | 5% | 12 | 78 |
| bot 1800 vs Stockfish 2200 | 20 | 0/1/19 | 2% | 10 | 66 |
| bot 1800 vs Stockfish 2500 | 20 | 0/2/18 | 5% | 11 | 70 |
| bot 2000 vs Stockfish 1320 | 20 | 20/0/0 | 100% | 20 | 49 |
| bot 2000 vs Stockfish 1600 | 20 | 10/1/9 | 52% | 16 | 87 |
| bot 2000 vs Stockfish 1900 | 20 | 4/0/16 | 20% | 14 | 89 |
| bot 2000 vs Stockfish 2200 | 20 | 3/2/15 | 20% | 15 | 96 |
| bot 2000 vs Stockfish 2500 | 20 | 1/2/17 | 10% | 11 | 74 |
| bot 2200 vs Stockfish 1320 | 20 | 17/0/3 | 85% | 16 | 59 |
| bot 2200 vs Stockfish 1600 | 20 | 17/0/3 | 85% | 18 | 85 |
| bot 2200 vs Stockfish 1900 | 20 | 8/2/10 | 45% | 13 | 87 |
| bot 2200 vs Stockfish 2200 | 20 | 5/1/14 | 28% | 14 | 106 |
| bot 2200 vs Stockfish 2500 | 20 | 3/4/13 | 25% | 8 | 109 |
| bot 1500 vs bot 1800 | 20 | 4/0/16 | 20% | 16 | 62 |
| bot 1800 vs bot 2000 | 20 | 10/1/9 | 52% | 13 | 77 |
| bot 2000 vs bot 2200 | 20 | 1/3/16 | 12% | 12 | 70 |

**How games ended:** adjudicated (decisive advantage) 319, checkmate 117, threefold repetition 14, insufficient material 5, stalemate 4, fifty-move rule 1

## Setup and caveats

- Model `checkpoints/laptop_64x6/best_model.pt`; bots play as on the website: the fitted dial `site/data/dial.json` sets each rating's carefulness, and the blunder guard (Stockfish depth 10) judges the moves they might play, keeping only the fitted share of the chance of inaccuracies, mistakes and blunders.
- Stockfish 19 limited with `UCI_LimitStrength` / `UCI_Elo`, 50 ms per move. Its Elo scale was calibrated by the Stockfish team at longer time controls against engines; it is **not** the Lichess blitz scale the bot was trained on, so measured numbers are comparable with each other, not with Lichess ratings.
- A judge (full Stockfish, 20,000 nodes) ends a game when one side has been ahead by 800 centipawns for 8 plies in a row; after 300 plies its last evaluation decides.
- Intervals: 200 bootstrap resamples of the games within each pairing.
- Run time: 84 minutes.
