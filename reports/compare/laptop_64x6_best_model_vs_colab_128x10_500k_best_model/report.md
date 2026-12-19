# Model comparison: laptop_64x6_best_model vs colab_128x10_500k_best_model

**colab_128x10_500k_best_model is better than laptop_64x6_best_model**: it predicts the move players made 51.4% of the time against 41.7%, a difference of +9.7 pts (+9.5 to +10.0) (95% interval).

## Setup

- Positions: 172,086 from 2,444 games, the `test` split of `data/processed/datasets/lichess_2026-10_sample`; every model scored exactly these positions.
- Intervals: 95% from 1000 bootstrap samples of the per-position difference, resampling whole games.
- Fairness (a game's split follows from its id, so each model's own split settings say what it saw):
  - laptop_64x6_best_model: 0 of these games were in its training or validation games (split settings from checkpoints/laptop_64x6/config.yaml)
  - colab_128x10_500k_best_model: 0 of these games were in its training or validation games (split settings from checkpoints/colab_128x10_500k/config.yaml)

| model | parameters | training steps | validation loss |
|---|---:|---:|---:|
| laptop_64x6_best_model | 633,052 | 10,000 | 2.1282 |
| colab_128x10_500k_best_model | 3,578,012 | 61,638 | 1.6822 |

## Top-1 accuracy by the player's rating

| rating | positions | laptop_64x6_best_model | colab_128x10_500k_best_model | colab_128x10_500k_best_model - laptop_64x6_best_model |
|---|---:|---:|---:|---:|
| 800-999 | 6,366 | 41.2% | 48.4% | +7.2 pts (+5.9 to +8.5) |
| 1000-1199 | 14,750 | 41.9% | 49.8% | +7.9 pts (+7.1 to +8.6) |
| 1200-1399 | 21,817 | 41.9% | 50.7% | +8.8 pts (+8.2 to +9.4) |
| 1400-1599 | 31,273 | 41.6% | 50.6% | +9.0 pts (+8.5 to +9.5) |
| 1600-1799 | 36,848 | 42.2% | 52.1% | +9.9 pts (+9.4 to +10.4) |
| 1800-1999 | 33,309 | 41.9% | 52.3% | +10.5 pts (+9.9 to +11.0) |
| 2000-2199 | 19,083 | 40.9% | 52.4% | +11.5 pts (+10.8 to +12.4) |
| 2200+ | 8,640 | 40.2% | 52.4% | +12.2 pts (+11.1 to +13.3) |
| all | 172,086 | **41.7%** | **51.4%** | **+9.7 pts (+9.5 to +10.0)** |

## Other measures

| model | top-1 | top-3 | top-5 | log-likelihood per move | perplexity |
|---|---:|---:|---:|---:|---:|
| laptop_64x6_best_model | 41.7% | 68.6% | 79.6% | -1.9215 | 6.83 |
| colab_128x10_500k_best_model | 51.4% | 79.4% | 88.9% | -1.5035 | 4.50 |

Log-likelihood per move, colab_128x10_500k_best_model - laptop_64x6_best_model: +0.4181 (+0.4120 to +0.4240) (higher is better: the probability given to the move actually played).

## Rating sense

How much better each model predicts players when told their real rating than when told one fixed rating for everyone (the best single one). Bigger is better: this is what makes the strength dial and the rating estimate work.

| model | positions | top-1, real rating | top-1, one rating | gain | log-likelihood gain |
|---|---:|---:|---:|---:|---:|
| laptop_64x6_best_model | 20,000 | 42.2% | 42.2% (1600-1799) | +0.0 pts (-0.2 to +0.2) | +0.0043 (+0.0029 to +0.0058) |
| colab_128x10_500k_best_model | 20,000 | 51.7% | 51.3% (1600-1799) | +0.4 pts (+0.1 to +0.7) | +0.0175 (+0.0146 to +0.0205) |

## Next steps

colab_128x10_500k_best_model is the better predictor. To put it on the website (and the local app and the Lichess bot):

    python scripts/switch_model.py checkpoints/colab_128x10_500k/best_model.pt

It measures what the bot needs with this model (mistakes per move and the blunder guard, the rating estimate, the dial in games against Stockfish: most of a day on a laptop; stop it whenever and run the same command to carry on), then updates the site files and runs their tests. `--plan` lists the steps and which are done.
