# The dial calibrated to game strength

The bot along a strength path, measured in games on Stockfish's Elo scale (1180 games, all played for this calibration). The fitted 1500 setting keeps the label 1500; every other label is 1500 plus the measured Elo difference, after making the measurements non-decreasing. See `report.md` for every pairing.

## The path

| position | imitates | temperature / min | keeps inaccuracy / mistake / blunder | measured (95%) | smoothed | label |
|---:|---:|---|---|---:|---:|---:|
| 500 | 900 | 1.5 / 0 | 1 / 1 / 1 | 725 (374 to 878) | 725 | 979 |
| 700 | 900 | 1 / 0.02 | 1 / 1 / 1 | 1138 (1026 to 1232) | 1135 | 1388 |
| 900 | 900 | 1 / 0.02 | 0.7 / 0.55 / 1 | 1131 (1016 to 1212) | 1135 | 1388 |
| 1200 | 1200 | 1 / 0.02 | 0.85 / 0.75 / 0.725 | 1253 (1137 to 1353) | 1247 | 1500 |
| 1500 | 1500 | 1 / 0.02 | 1 / 0.75 / 0.6 | 1242 (1144 to 1328) | 1247 | 1500 |
| 1800 | 1800 | 0.85 / 0.03 | 0.725 / 0.9 / 0.5 | 1458 (1372 to 1530) | 1458 | 1711 |
| 1950 | 1950 | 0.8875 / 0.0275 | 0.6625 / 0.85 / 0.2375 | 1467 (1389 to 1546) | 1467 | 1720 |
| 2100 | 2100 | 0.55 / 0.05 | 1 / 0.7 / 0.05 | 1682 (1611 to 1768) | 1682 | 1935 |
| 2200 | 2200 | 0.55 / 0.05 | 0.8 / 0.575 / 0.05 | 1698 (1624 to 1793) | 1698 | 1952 |
| 2300 | 2300 | 0.55 / 0.05 | 0.6 / 0.45 / 0.05 | 1711 (1634 to 1785) | 1711 | 1965 |
| 2400 | 2300 | 0.45 / 0.05 | 0.35 / 0.235 / 0.025 | 1841 (1774 to 1910) | 1841 | 2094 |
| 2500 | 2300 | 0.35 / 0.05 | 0.1 / 0.02 / 0 | 2014 (1940 to 2104) | 2014 | 2268 |
| 2600 | 2300 | 0.25 / 0.04 | 0.05 / 0.01 / 0 | 2111 (2031 to 2205) | 2111 | 2364 |
| 2700 | 2300 | 0.15 / 0.03 | 0 / 0 / 0 | 2391 (2312 to 2480) | 2391 | 2644 |
| 2800 | 2300 | 0.1 / 0.02 | 0 / 0 / 0 | 2406 (2329 to 2480) | 2406 | 2659 |
| 2900 | 2300 | 0.05 / 0.01 | 0 / 0 / 0 | 2513 (2439 to 2605) | 2513 | 2766 |

## The dial: 1000-2400

| label | path position | imitates | temperature / min | keeps inaccuracy / mistake / blunder |
|---:|---:|---:|---|---|
| 1000 | 510 | 900 | 1.475 / 0.001 | 1 / 1 / 1 |
| 1100 | 559 | 900 | 1.3525 / 0.0059 | 1 / 1 / 1 |
| 1200 | 608 | 900 | 1.23 / 0.0108 | 1 / 1 / 1 |
| 1300 | 657 | 900 | 1.1075 / 0.0157 | 1 / 1 / 1 |
| 1400 | 932 | 932 | 1 / 0.02 | 0.732 / 0.582 / 0.944 |
| 1500 | 1500 | 1500 | 1 / 0.02 | 1 / 0.75 / 0.6 |
| 1600 | 1642 | 1642 | 0.787 / 0.0342 | 0.929 / 0.8565 / 0.671 |
| 1700 | 1784 | 1784 | 0.826 / 0.0316 | 0.753 / 0.9 / 0.532 |
| 1800 | 2006 | 2006 | 0.7615 / 0.0359 | 0.7885 / 0.794 / 0.1675 |
| 1900 | 2075 | 2075 | 0.6063 / 0.0462 | 0.9437 / 0.725 / 0.0812 |
| 2000 | 2327 | 2300 | 0.523 / 0.05 | 0.5325 / 0.392 / 0.0433 |
| 2100 | 2403 | 2300 | 0.447 / 0.05 | 0.3425 / 0.2286 / 0.0243 |
| 2200 | 2461 | 2300 | 0.389 / 0.05 | 0.1975 / 0.1038 / 0.0097 |
| 2300 | 2534 | 2300 | 0.316 / 0.0466 | 0.083 / 0.0166 / 0 |
| 2400 | 2613 | 2300 | 0.237 / 0.0387 | 0.0435 / 0.0087 / 0 |

## Caveats

- The labels are Elo differences from the anchor (1500), measured against Stockfish at 50 ms a move with its UCI_Elo levels taken at face value; the anchor itself is an assumption, not a Lichess measurement.
- Off the fitted settings (below 900 and above 2300 on the path) the bot no longer errs as often as real players of the rating it imitates: below, more often (loose sampling, no guard); above, less often (the guard keeps no errors). That is how it reaches strengths the imitation alone does not.
- Each measurement has an interval of roughly +-100 Elo (20 games a pairing), so neighbouring labels are not reliably different; the smoothing never lets a higher label play weaker.
