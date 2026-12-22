# The dial on Lichess: checkpoints/colab_128x10_500k/best_model.pt

Rated 3+2 games by the BOT account against established Lichess bots rated near each dial label. A label's **performance** is the rating at which its results against the opponents' Lichess ratings are what Elo expects; if the dial is right, it is about the label.

| dial | games | +/=/- | score | avg. opponent | opponents | performance | 95% interval | off by |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 900 | 10 | 4/1/5 | 45% | 939 | 2 | 907 | 682 to 1110 | +7 |
| 1200 | 10 | 4/2/4 | 50% | 1250 | 6 | 1250 | 1069 to 1443 | +50 |
| 1500 | 10 | 6/1/3 | 65% | 1511 | 8 | 1612 | 1423 to 1838 | +112 |
| 1800 | 10 | 3/1/6 | 35% | 1766 | 7 | 1663 | 1473 to 1815 | -137 |

- Performance rises **88 Elo per 100 dial points**, and sits on average **+8** from the labels.

- 40 counted games; endings: mate 34, draw 4, resign 1, stalemate 1.

## Caveats

- The opponents are bots. Lichess rates bots in the same system as people, but bots mostly play each other, so their pool can drift from the human one (the Maia bots, trained to imitate human players of 1100, 1500 and 1900, were rated about 1390, 1470 and 1680 in blitz on 2026-12-06). These numbers are Lichess bot ratings, the closest available scale to Lichess players.
- A performance from 20 games is uncertain by roughly 100-150 Elo; the intervals say how much.
- One virtual draw against the average opponent is added to each label, which pulls a perfect or zero score to a finite number.

## Setup

- Model `checkpoints/colab_128x10_500k/best_model.pt`; clock 3+2, rated True, labels [900, 1200, 1500, 1800], games per label 10, opponents within 150, dial site/data/dial.json.
