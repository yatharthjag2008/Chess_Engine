# The dial calibrated to game strength

The bot along a strength path, measured in games on Stockfish's Elo scale (1840 games: 920 new, the rest from `reports/elo/laptop_64x6_best_model_guarded and reports/elo/laptop_64x6_best_model_dial_check`). The fitted 1500 setting keeps the label 1500; every other label is 1500 plus the measured Elo difference, after making the measurements non-decreasing. See `report.md` for every pairing.

## The path

| position | imitates | temperature / min | keeps inaccuracy / mistake / blunder | measured (95%) | smoothed | label |
|---:|---:|---|---|---:|---:|---:|
| 500 | 900 | 1.5 / 0 | 1 / 1 / 1 | 432 (139 to 633) | 432 | 671 |
| 635 | 900 | 1.1625 / 0.0135 | 1 / 1 / 1 | 687 (453 to 880) | 687 | 926 |
| 700 | 900 | 1 / 0.02 | 1 / 1 / 1 | 896 (742 to 1046) | 896 | 1135 |
| 900 | 900 | 0.55 / 0.05 | 1 / 0.25 / 0.4 | 1111 (980 to 1198) | 1111 | 1350 |
| 1200 | 1200 | 0.775 / 0.035 | 0.65 / 0.325 / 0.15 | 1249 (1156 to 1315) | 1249 | 1488 |
| 1500 | 1500 | 0.7 / 0.04 | 0.65 / 0.45 / 0.15 | 1261 (1186 to 1331) | 1261 | 1500 |
| 1800 | 1800 | 0.625 / 0.045 | 0.425 / 0.225 / 0.05 | 1284 (1214 to 1351) | 1284 | 1523 |
| 1950 | 1950 | 0.6625 / 0.0425 | 0.2625 / 0.2 / 0.0375 | 1366 (1242 to 1449) | 1366 | 1605 |
| 2100 | 2100 | 0.55 / 0.05 | 0.15 / 0.05 / 0 | 1554 (1496 to 1633) | 1515 | 1754 |
| 2200 | 2200 | 0.55 / 0.05 | 0.175 / 0.05 / 0 | 1453 (1355 to 1528) | 1515 | 1754 |
| 2300 | 2300 | 0.55 / 0.05 | 0.2 / 0.05 / 0 | 1525 (1464 to 1599) | 1525 | 1764 |
| 2400 | 2300 | 0.45 / 0.05 | 0.15 / 0.035 / 0 | 1538 (1465 to 1620) | 1538 | 1777 |
| 2500 | 2300 | 0.35 / 0.05 | 0.1 / 0.02 / 0 | 1634 (1562 to 1715) | 1603 | 1842 |
| 2569 | 2300 | 0.281 / 0.0431 | 0.0655 / 0.0131 / 0 | 1561 (1485 to 1674) | 1603 | 1842 |
| 2600 | 2300 | 0.25 / 0.04 | 0.05 / 0.01 / 0 | 1598 (1509 to 1673) | 1603 | 1842 |
| 2700 | 2300 | 0.15 / 0.03 | 0 / 0 / 0 | 1806 (1727 to 1899) | 1806 | 2045 |
| 2800 | 2300 | 0.1 / 0.02 | 0 / 0 / 0 | 1975 (1875 to 2061) | 1975 | 2214 |
| 2893 | 2300 | 0.0535 / 0.0107 | 0 / 0 / 0 | 2150 (2036 to 2265) | 2141 | 2380 |
| 2900 | 2300 | 0.05 / 0.01 | 0 / 0 / 0 | 2134 (2026 to 2236) | 2141 | 2380 |

## The dial: 800-2350

| label | path position | imitates | temperature / min | keeps inaccuracy / mistake / blunder |
|---:|---:|---:|---|---|
| 800 | 568 | 900 | 1.33 / 0.0068 | 1 / 1 / 1 |
| 900 | 621 | 900 | 1.1975 / 0.0121 | 1 / 1 / 1 |
| 1000 | 658 | 900 | 1.105 / 0.0158 | 1 / 1 / 1 |
| 1100 | 689 | 900 | 1.0275 / 0.0189 | 1 / 1 / 1 |
| 1200 | 761 | 900 | 0.8628 / 0.0292 | 1 / 0.7712 / 0.817 |
| 1300 | 853 | 900 | 0.6558 / 0.043 | 1 / 0.4263 / 0.541 |
| 1400 | 1008 | 1008 | 0.793 / 0.0338 | 0.865 / 0.25 / 0.265 |
| 1500 | 1500 | 1500 | 0.7 / 0.04 | 0.65 / 0.45 / 0.15 |
| 1600 | 1941 | 1941 | 0.6693 / 0.0421 | 0.2692 / 0.209 / 0.0398 |
| 1700 | 2046 | 2046 | 0.5905 / 0.0473 | 0.1905 / 0.104 / 0.0135 |
| 1800 | 2435 | 2300 | 0.415 / 0.05 | 0.1325 / 0.0297 / 0 |
| 1900 | 2629 | 2300 | 0.221 / 0.0371 | 0.0355 / 0.0071 / 0 |
| 2000 | 2678 | 2300 | 0.172 / 0.0322 | 0.011 / 0.0022 / 0 |
| 2100 | 2732 | 2300 | 0.134 / 0.0268 | 0 / 0 / 0 |
| 2200 | 2792 | 2300 | 0.104 / 0.0208 | 0 / 0 / 0 |
| 2300 | 2848 | 2300 | 0.076 / 0.0152 | 0 / 0 / 0 |
| 2350 | 2876 | 2300 | 0.062 / 0.0124 | 0 / 0 / 0 |

## Caveats

- The labels are Elo differences from the anchor (1500), measured against Stockfish at 50 ms a move with its UCI_Elo levels taken at face value; the anchor itself is an assumption, not a Lichess measurement.
- Off the fitted settings (below 900 and above 2300 on the path) the bot no longer errs as often as real players of the rating it imitates: below, more often (loose sampling, no guard); above, less often (the guard keeps no errors). That is how it reaches strengths the imitation alone does not.
- Each measurement has an interval of roughly +-100 Elo (20 games a pairing), so neighbouring labels are not reliably different; the smoothing never lets a higher label play weaker.
