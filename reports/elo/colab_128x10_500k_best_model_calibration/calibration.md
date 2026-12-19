# The dial calibrated to game strength

The bot along a strength path, measured in games on Stockfish's Elo scale (1180 games, all played for this calibration). The measurements are made non-decreasing, then put on Lichess's scale by 54 rated Lichess games (colab_128x10_500k_best_model_strength): label = 235 + 0.709 x smoothed strength, the weighted straight line through the tested labels' Lichess performances (below). See `report.md` for every pairing.

## The path

| position | imitates | temperature / min | keeps inaccuracy / mistake / blunder | measured (95%) | smoothed | label |
|---:|---:|---|---|---:|---:|---:|
| 500 | 900 | 1.5 / 0 | 1 / 1 / 1 | 725 (374 to 878) | 725 | 749 |
| 700 | 900 | 1 / 0.02 | 1 / 1 / 1 | 1138 (1026 to 1232) | 1135 | 1040 |
| 900 | 900 | 1 / 0.02 | 0.7 / 0.55 / 1 | 1131 (1016 to 1212) | 1135 | 1040 |
| 1200 | 1200 | 1 / 0.02 | 0.85 / 0.75 / 0.725 | 1253 (1137 to 1353) | 1247 | 1119 |
| 1500 | 1500 | 1 / 0.02 | 1 / 0.75 / 0.6 | 1242 (1144 to 1328) | 1247 | 1119 |
| 1800 | 1800 | 0.85 / 0.03 | 0.725 / 0.9 / 0.5 | 1458 (1372 to 1530) | 1458 | 1269 |
| 1950 | 1950 | 0.8875 / 0.0275 | 0.6625 / 0.85 / 0.2375 | 1467 (1389 to 1546) | 1467 | 1275 |
| 2100 | 2100 | 0.55 / 0.05 | 1 / 0.7 / 0.05 | 1682 (1611 to 1768) | 1682 | 1428 |
| 2200 | 2200 | 0.55 / 0.05 | 0.8 / 0.575 / 0.05 | 1698 (1624 to 1793) | 1698 | 1439 |
| 2300 | 2300 | 0.55 / 0.05 | 0.6 / 0.45 / 0.05 | 1711 (1634 to 1785) | 1711 | 1449 |
| 2400 | 2300 | 0.45 / 0.05 | 0.35 / 0.235 / 0.025 | 1841 (1774 to 1910) | 1841 | 1541 |
| 2500 | 2300 | 0.35 / 0.05 | 0.1 / 0.02 / 0 | 2014 (1940 to 2104) | 2014 | 1663 |
| 2600 | 2300 | 0.25 / 0.04 | 0.05 / 0.01 / 0 | 2111 (2031 to 2205) | 2111 | 1732 |
| 2700 | 2300 | 0.15 / 0.03 | 0 / 0 / 0 | 2391 (2312 to 2480) | 2391 | 1931 |
| 2800 | 2300 | 0.1 / 0.02 | 0 / 0 / 0 | 2406 (2329 to 2480) | 2406 | 1941 |
| 2900 | 2300 | 0.05 / 0.01 | 0 / 0 / 0 | 2513 (2439 to 2605) | 2513 | 2017 |

## On Lichess

Each tested label played at a path position (the dial of that run); its smoothed strength on Stockfish's scale against its Lichess performance:

| run | label then | path position | smoothed strength | games | score | Lichess performance (95%) | on the line |
|---|---:|---:|---:|---:|---:|---:|---:|
| colab_128x10_500k_best_model_strength | 1000 | 510 | 746 | 14 | 4% | 774 (631 to 909) | 764 |
| colab_128x10_500k_best_model_strength | 1500 | 1500 | 1247 | 14 | 7% | 1100 (860 to 1295) | 1119 |
| colab_128x10_500k_best_model_strength | 2000 | 2327 | 1746 | 13 | 4% | 1454 (1306 to 1600) | 1474 |
| colab_128x10_500k_best_model_strength | 2400 | 2613 | 2147 | 13 | 0% | 1776 (1648 to 1951) | 1758 |

## The dial: 800-2000

| label | path position | imitates | temperature / min | keeps inaccuracy / mistake / blunder |
|---:|---:|---:|---|---|
| 800 | 535 | 900 | 1.4125 / 0.0035 | 1 / 1 / 1 |
| 900 | 604 | 900 | 1.24 / 0.0104 | 1 / 1 / 1 |
| 1000 | 673 | 900 | 1.0675 / 0.0173 | 1 / 1 / 1 |
| 1100 | 1128 | 1128 | 1 / 0.02 | 0.886 / 0.75 / 0.671 |
| 1200 | 1662 | 1662 | 0.757 / 0.0362 | 0.919 / 0.8715 / 0.681 |
| 1300 | 1974 | 1974 | 0.8335 / 0.0311 | 0.7165 / 0.826 / 0.2075 |
| 1400 | 2073 | 2073 | 0.6108 / 0.046 | 0.9393 / 0.727 / 0.0837 |
| 1500 | 2356 | 2300 | 0.494 / 0.05 | 0.46 / 0.3296 / 0.036 |
| 1600 | 2448 | 2300 | 0.402 / 0.05 | 0.23 / 0.1318 / 0.013 |
| 1700 | 2553 | 2300 | 0.297 / 0.0447 | 0.0735 / 0.0147 / 0 |
| 1800 | 2634 | 2300 | 0.216 / 0.0366 | 0.033 / 0.0066 / 0 |
| 1900 | 2685 | 2300 | 0.165 / 0.0315 | 0.0075 / 0.0015 / 0 |
| 2000 | 2878 | 2300 | 0.061 / 0.0122 | 0 / 0 / 0 |

## Caveats

- The labels are Lichess ratings from games against Lichess **bots**, whose pool can drift from the human one; between and beyond the tested labels they rest on the games against Stockfish (at 50 ms a move) and the straight line. The tested performances are uncertain by 100-200 Elo each, so the line is too.
- Off the fitted settings (below 900 and above 2300 on the path) the bot no longer errs as often as real players of the rating it imitates: below, more often (loose sampling, no guard); above, less often (the guard keeps no errors). That is how it reaches strengths the imitation alone does not.
- Each measurement has an interval of roughly +-100 Elo (20 games a pairing), so neighbouring labels are not reliably different; the smoothing never lets a higher label play weaker.
