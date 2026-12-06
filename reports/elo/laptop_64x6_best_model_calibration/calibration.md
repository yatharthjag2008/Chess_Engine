# The dial calibrated to game strength

The bot along a strength path, measured in games on Stockfish's Elo scale (840 games: 380 new, the rest from `reports/elo/laptop_64x6_best_model_guarded`). The fitted 1500 setting keeps the label 1500; every other label is 1500 plus the measured Elo difference, after making the measurements non-decreasing. See `report.md` for every pairing.

## The path

| position | imitates | temperature / min | keeps inaccuracy / mistake / blunder | measured (95%) | smoothed | label |
|---:|---:|---|---|---:|---:|---:|
| 500 | 900 | 1.5 / 0 | 1 / 1 / 1 | 416 (78 to 594) | 416 | 683 |
| 700 | 900 | 1 / 0.02 | 1 / 1 / 1 | 887 (702 to 1008) | 887 | 1153 |
| 900 | 900 | 0.55 / 0.05 | 1 / 0.25 / 0.4 | 1104 (1004 to 1183) | 1104 | 1370 |
| 1200 | 1200 | 0.775 / 0.035 | 0.65 / 0.325 / 0.15 | 1237 (1156 to 1329) | 1234 | 1500 |
| 1500 | 1500 | 0.7 / 0.04 | 0.65 / 0.45 / 0.15 | 1230 (1138 to 1316) | 1234 | 1500 |
| 1800 | 1800 | 0.625 / 0.045 | 0.425 / 0.225 / 0.05 | 1271 (1197 to 1364) | 1271 | 1537 |
| 2100 | 2100 | 0.55 / 0.05 | 0.15 / 0.05 / 0 | 1558 (1478 to 1653) | 1556 | 1823 |
| 2300 | 2300 | 0.55 / 0.05 | 0.2 / 0.05 / 0 | 1555 (1461 to 1631) | 1556 | 1823 |
| 2500 | 2300 | 0.35 / 0.05 | 0.1 / 0.02 / 0 | 1676 (1592 to 1759) | 1676 | 1943 |
| 2700 | 2300 | 0.15 / 0.03 | 0 / 0 / 0 | 1842 (1754 to 1946) | 1842 | 2108 |
| 2900 | 2300 | 0.05 / 0.01 | 0 / 0 / 0 | 2144 (2028 to 2285) | 2144 | 2410 |

## The dial: 800-2400

| label | path position | imitates | temperature / min | keeps inaccuracy / mistake / blunder |
|---:|---:|---:|---|---|
| 800 | 550 | 900 | 1.375 / 0.005 | 1 / 1 / 1 |
| 900 | 592 | 900 | 1.27 / 0.0092 | 1 / 1 / 1 |
| 1000 | 635 | 900 | 1.1625 / 0.0135 | 1 / 1 / 1 |
| 1100 | 677 | 900 | 1.0575 / 0.0177 | 1 / 1 / 1 |
| 1200 | 743 | 900 | 0.9032 / 0.0265 | 1 / 0.8387 / 0.871 |
| 1300 | 835 | 900 | 0.6963 / 0.0403 | 1 / 0.4937 / 0.595 |
| 1400 | 968 | 968 | 0.703 / 0.0398 | 0.915 / 0.25 / 0.315 |
| 1500 | 1500 | 1500 | 0.7 / 0.04 | 0.65 / 0.45 / 0.15 |
| 1600 | 1866 | 1866 | 0.6745 / 0.0417 | 0.3425 / 0.2415 / 0.05 |
| 1700 | 1971 | 1971 | 0.6467 / 0.0435 | 0.2467 / 0.179 / 0.0323 |
| 1800 | 2076 | 2076 | 0.568 / 0.0488 | 0.168 / 0.074 / 0.006 |
| 1900 | 2429 | 2300 | 0.421 / 0.05 | 0.1355 / 0.0307 / 0 |
| 2000 | 2569 | 2300 | 0.281 / 0.0431 | 0.0655 / 0.0131 / 0 |
| 2100 | 2690 | 2300 | 0.16 / 0.031 | 0.005 / 0.001 / 0 |
| 2200 | 2761 | 2300 | 0.1195 / 0.0239 | 0 / 0 / 0 |
| 2300 | 2827 | 2300 | 0.0865 / 0.0173 | 0 / 0 / 0 |
| 2400 | 2893 | 2300 | 0.0535 / 0.0107 | 0 / 0 / 0 |

## Caveats

- The labels are Elo differences from the anchor (1500), measured against Stockfish at 50 ms a move with its UCI_Elo levels taken at face value; the anchor itself is an assumption, not a Lichess measurement.
- Off the fitted settings (below 900 and above 2300 on the path) the bot no longer errs as often as real players of the rating it imitates: below, more often (loose sampling, no guard); above, less often (the guard keeps no errors). That is how it reaches strengths the imitation alone does not.
- Each measurement has an interval of roughly +-100 Elo (20 games a pairing), so neighbouring labels are not reliably different; the smoothing never lets a higher label play weaker.
