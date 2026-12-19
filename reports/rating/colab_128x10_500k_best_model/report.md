# Rating estimation: colab_128x10_500k_best_model

## Summary

- From **one game** (35 moves on average), the estimate is off by **205 Elo** on average (median 169, bias +10), over 4,888 held-out player-games.
- Baselines: guessing the opponent's rating is off by 61, guessing the average rating (1629) by 286. The estimate beats the average but **not** the opponent's rating: when the opponent's rating is known, it is the better single guess.
- The 80% ranges contain the true rating 80% of the time (average width 651 Elo), after tempering the evidence by 1.4 (fitted on val games).
- More moves help: after 5 moves the error is 254 and the range 849 wide; with every move of the game, 205 and 651.

![Estimated vs. true](estimated_vs_true.png)

## By true rating

| true rating | player-games | error | bias | in 80% range | range width | opponent's rating | average |
|---|---:|---:|---:|---:|---:|---:|---:|
| 800-999 | 199 | 380 | +379 | 45% | 666 | 86 | 710 |
| 1000-1199 | 440 | 306 | +295 | 68% | 692 | 54 | 522 |
| 1200-1399 | 638 | 229 | +186 | 80% | 678 | 56 | 323 |
| 1400-1599 | 910 | 165 | +64 | 89% | 655 | 52 | 126 |
| 1600-1799 | 1,065 | 138 | -26 | 92% | 644 | 57 | 76 |
| 1800-1999 | 923 | 166 | -119 | 87% | 638 | 62 | 266 |
| 2000-2199 | 492 | 233 | -226 | 72% | 624 | 72 | 454 |
| 2200+ | 221 | 373 | -373 | 38% | 617 | 84 | 705 |
| **all** | 4,888 | 205 | +10 | 80% | 651 | 61 | 286 |

Errors are mean absolute errors in Elo; bias is estimate minus truth (negative = estimates too low).

![Error by rating](error_by_rating.png)

## More moves, better estimates

| moves seen | error | in range | range width |
|---|---:|---:|---:|
| first 5 (avg. 5) | 254 | 82% | 849 |
| first 10 (avg. 10) | 235 | 82% | 773 |
| first 20 (avg. 19) | 216 | 81% | 698 |
| first 30 (avg. 27) | 210 | 81% | 669 |
| first 40 (avg. 31) | 207 | 80% | 658 |
| all (avg. 35) | 205 | 80% | 651 |

![Convergence](convergence.png)

## Setup

- Model `checkpoints/colab_128x10_500k/best_model.pt`, scored on the test split; each estimate uses one side of one game, with the opponent's real rating and both clocks given to the model.
- Prior: data; rating grid 600-2800; temper 1.41 (moves within a game are correlated evidence, so their summed log-likelihood is divided by it to keep the ranges honest).
