# Bot move sampling: laptop_64x6

100,000 positions from the val games (never trained on), each at its mover's real rating. Per move the bot plays:

| setting | plays the human's move | picks under 5% | picks under 2% | not the favourite |
|---|---:|---:|---:|---:|
| temperature 1 (before) | 28.0% | 22.0% | 10.0% | 57.5% |
| temperature 1, min 5% | 33.2% | 0.0% | 0.0% | 46.9% |
| temperature 0.7 | 33.4% | 10.3% | 3.3% | 44.4% |
| temperature 0.7, min 5% | 35.6% | 0.0% | 0.0% | 39.1% |
| temperature 0.5 | 37.0% | 3.9% | 0.7% | 33.1% |
| temperature 0.5, min 5% | 37.7% | 0.0% | 0.0% | 31.0% |
| temperature 0.3, min 5% | 39.9% | 0.0% | 0.0% | 19.9% |
| always the favourite (temperature 0) | 41.5% | 0.0% | 0.0% | 0.0% |

Over a 40-move game, the expected number of picks under 5% is 40 times that share.
