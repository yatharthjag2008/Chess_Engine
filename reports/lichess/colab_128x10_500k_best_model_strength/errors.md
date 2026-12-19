# How the bot played: colab_128x10_500k_best_model_strength

Every move of the strength games judged by Stockfish at depth 10, with the review's thresholds (losing 10 / 20 / 30 win-% points: inaccuracy / mistake / blunder). Accuracy is Lichess's per-game formula, averaged over games.

| dial label | side | games | moves | accuracy | avg. loss (cp) | inaccuracies / 100 | mistakes / 100 | blunders / 100 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1000 | bot | 14 | 453 | 73.4% | 85 | 5.3 | 2.4 | 2.6 |
| 1000 | opponents | 14 | 459 | 85.4% | 54 | 4.1 | 1.5 | 1.1 |
| 1500 | bot | 14 | 583 | 82.2% | 56 | 4.8 | 1.4 | 2.4 |
| 1500 | opponents | 14 | 590 | 90.3% | 38 | 3.9 | 1.9 | 0.5 |
| 2000 | bot | 13 | 415 | 86.6% | 47 | 5.8 | 1.7 | 0.5 |
| 2000 | opponents | 13 | 420 | 95.2% | 18 | 1.9 | 0.2 | 0.0 |
| 2400 | bot | 13 | 492 | 91.6% | 33 | 3.0 | 0.8 | 0.0 |
| 2400 | opponents | 13 | 497 | 97.1% | 11 | 0.8 | 0.2 | 0.0 |

Real players' rates on the same thresholds are in reports/accuracy/<model>/report.md. They are measured on positions from their own games, and errors in a game depend on the position (a lost position has few left to make), so compare them roughly.
