# The dial on Lichess: checkpoints/colab_128x10_500k/best_model.pt

Rated 3+2 games by the BOT account against established Lichess bots rated near each dial label. A label's **performance** is the rating at which its results against the opponents' Lichess ratings are what Elo expects; if the dial is right, it is about the label.

| dial | games | +/=/- | score | avg. opponent | opponents | performance | 95% interval | off by |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 14 | 0/1/13 | 4% | 1238 | 4 | 774 | 631 to 909 | -226 |
| 1500 | 14 | 1/0/13 | 7% | 1493 | 10 | 1100 | 860 to 1295 | -400 |
| 2000 | 13 | 0/1/12 | 4% | 1914 | 6 | 1454 | 1306 to 1600 | -546 |
| 2400 | 13 | 0/0/13 | 0% | 2527 | 8 | 1776 | 1648 to 1951 | -624 |

- Performance rises **71 Elo per 100 dial points**, and sits on average **-449** from the labels.

- 54 counted games; endings: mate 52, stalemate 1, draw 1.

## Caveats

- The opponents are bots. Lichess rates bots in the same system as people, but bots mostly play each other, so their pool can drift from the human one (the Maia bots, trained to imitate human players of 1100, 1500 and 1900, were rated about 1390, 1470 and 1680 in blitz on 2026-12-06). These numbers are Lichess bot ratings, the closest available scale to Lichess players.
- A performance from 20 games is uncertain by roughly 100-150 Elo; the intervals say how much.
- One virtual draw against the average opponent is added to each label, which pulls a perfect or zero score to a finite number.

## Setup

- Model `checkpoints/colab_128x10_500k/best_model.pt`; clock 3+2, rated True, labels [1000, 1500, 2000, 2400], games per label 20, opponents within 150, dial site/data/dial.json.
