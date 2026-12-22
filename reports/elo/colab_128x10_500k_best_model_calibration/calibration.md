# The dial calibrated to game strength

The bot along a strength path, measured in games on Stockfish's Elo scale (1180 games, all played for this calibration). The measurements are made non-decreasing, then put on Lichess's scale by 94 rated Lichess games (colab_128x10_500k_best_model_strength, colab_128x10_500k_best_model_strength_2): label = 289 + 0.673 x smoothed strength, the weighted straight line through the tested labels' Lichess performances (below). See `report.md` for every pairing.

## The path

| position | imitates | temperature / min | keeps inaccuracy / mistake / blunder | measured (95%) | smoothed | label |
|---:|---:|---|---|---:|---:|---:|
| 500 | 900 | 1.5 / 0 | 1 / 1 / 1 | 725 (374 to 878) | 725 | 777 |
| 700 | 900 | 1 / 0.02 | 1 / 1 / 1 | 1138 (1026 to 1232) | 1135 | 1052 |
| 900 | 900 | 1 / 0.02 | 0.7 / 0.55 / 1 | 1131 (1016 to 1212) | 1135 | 1052 |
| 1200 | 1200 | 1 / 0.02 | 0.85 / 0.75 / 0.725 | 1253 (1137 to 1353) | 1247 | 1128 |
| 1500 | 1500 | 1 / 0.02 | 1 / 0.75 / 0.6 | 1242 (1144 to 1328) | 1247 | 1128 |
| 1800 | 1800 | 0.85 / 0.03 | 0.725 / 0.9 / 0.5 | 1458 (1372 to 1530) | 1458 | 1270 |
| 1950 | 1950 | 0.8875 / 0.0275 | 0.6625 / 0.85 / 0.2375 | 1467 (1389 to 1546) | 1467 | 1276 |
| 2100 | 2100 | 0.55 / 0.05 | 1 / 0.7 / 0.05 | 1682 (1611 to 1768) | 1682 | 1421 |
| 2200 | 2200 | 0.55 / 0.05 | 0.8 / 0.575 / 0.05 | 1698 (1624 to 1793) | 1698 | 1432 |
| 2300 | 2300 | 0.55 / 0.05 | 0.6 / 0.45 / 0.05 | 1711 (1634 to 1785) | 1711 | 1441 |
| 2400 | 2300 | 0.45 / 0.05 | 0.35 / 0.235 / 0.025 | 1841 (1774 to 1910) | 1841 | 1528 |
| 2500 | 2300 | 0.35 / 0.05 | 0.1 / 0.02 / 0 | 2014 (1940 to 2104) | 2014 | 1644 |
| 2600 | 2300 | 0.25 / 0.04 | 0.05 / 0.01 / 0 | 2111 (2031 to 2205) | 2111 | 1709 |
| 2700 | 2300 | 0.15 / 0.03 | 0 / 0 / 0 | 2391 (2312 to 2480) | 2391 | 1898 |
| 2800 | 2300 | 0.1 / 0.02 | 0 / 0 / 0 | 2406 (2329 to 2480) | 2406 | 1908 |
| 2900 | 2300 | 0.05 / 0.01 | 0 / 0 / 0 | 2513 (2439 to 2605) | 2513 | 1980 |

## On Lichess

Each tested label played at a path position (the dial of that run); its smoothed strength on Stockfish's scale against its Lichess performance:

| run | label then | path position | smoothed strength | games | score | Lichess performance (95%) | on the line |
|---|---:|---:|---:|---:|---:|---:|---:|
| colab_128x10_500k_best_model_strength | 1000 | 510 | 746 | 14 | 4% | 774 (631 to 909) | 791 |
| colab_128x10_500k_best_model_strength | 1500 | 1500 | 1247 | 14 | 7% | 1100 (860 to 1295) | 1128 |
| colab_128x10_500k_best_model_strength | 2000 | 2327 | 1746 | 13 | 4% | 1454 (1306 to 1600) | 1464 |
| colab_128x10_500k_best_model_strength | 2400 | 2613 | 2147 | 13 | 0% | 1776 (1648 to 1951) | 1734 |
| colab_128x10_500k_best_model_strength_2 | 900 | 604 | 938 | 10 | 45% | 907 (682 to 1110) | 920 |
| colab_128x10_500k_best_model_strength_2 | 1200 | 1662 | 1361 | 10 | 50% | 1250 (1069 to 1443) | 1205 |
| colab_128x10_500k_best_model_strength_2 | 1500 | 2356 | 1784 | 10 | 65% | 1612 (1423 to 1838) | 1489 |
| colab_128x10_500k_best_model_strength_2 | 1800 | 2634 | 2206 | 10 | 35% | 1663 (1473 to 1815) | 1773 |

## The dial: 800-1950

| label | path position | imitates | temperature / min | keeps inaccuracy / mistake / blunder |
|---:|---:|---:|---|---|
| 800 | 517 | 900 | 1.4575 / 0.0017 | 1 / 1 / 1 |
| 900 | 589 | 900 | 1.2775 / 0.0089 | 1 / 1 / 1 |
| 1000 | 662 | 900 | 1.095 / 0.0162 | 1 / 1 / 1 |
| 1100 | 1090 | 1090 | 1 / 0.02 | 0.89 / 0.74 / 0.6675 |
| 1200 | 1652 | 1652 | 0.772 / 0.0352 | 0.924 / 0.864 / 0.676 |
| 1300 | 1975 | 1975 | 0.8313 / 0.0312 | 0.7188 / 0.825 / 0.2062 |
| 1400 | 2079 | 2079 | 0.5973 / 0.0469 | 0.9527 / 0.721 / 0.0762 |
| 1500 | 2368 | 2300 | 0.482 / 0.05 | 0.43 / 0.3038 / 0.033 |
| 1600 | 2462 | 2300 | 0.388 / 0.05 | 0.195 / 0.1017 / 0.0095 |
| 1700 | 2586 | 2300 | 0.264 / 0.0414 | 0.057 / 0.0114 / 0 |
| 1800 | 2648 | 2300 | 0.202 / 0.0352 | 0.026 / 0.0052 / 0 |
| 1900 | 2722 | 2300 | 0.139 / 0.0278 | 0 / 0 / 0 |
| 1950 | 2859 | 2300 | 0.0705 / 0.0141 | 0 / 0 / 0 |

## Caveats

- The labels are Lichess ratings from games against Lichess **bots**, whose pool can drift from the human one; between and beyond the tested labels they rest on the games against Stockfish (at 50 ms a move) and the straight line. The tested performances are uncertain by 100-200 Elo each, so the line is too.
- Off the fitted settings (below 900 and above 2300 on the path) the bot no longer errs as often as real players of the rating it imitates: below, more often (loose sampling, no guard); above, less often (the guard keeps no errors). That is how it reaches strengths the imitation alone does not.
- Each measurement has an interval of roughly +-100 Elo (20 games a pairing), so neighbouring labels are not reliably different; the smoothing never lets a higher label play weaker.
