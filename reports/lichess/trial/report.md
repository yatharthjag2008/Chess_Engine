# The dial on Lichess: checkpoints/laptop_64x6/best_model.pt

Rated 3+2 games by the BOT account against established Lichess bots rated near each dial label. A label's **performance** is the rating at which its results against the opponents' Lichess ratings are what Elo expects; if the dial is right, it is about the label.

| dial | games | +/=/- | score | avg. opponent | opponents | performance | 95% interval | off by |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1500 | 1 | 0/0/1 | 0% | 1483 | 1 | 1292 | 1292 to 1292 | -208 |

- 1 counted games; endings: mate 1.

## Caveats

- The opponents are bots. Lichess rates bots in the same system as people, but bots mostly play each other, so their pool can drift from the human one (the Maia bots, trained to imitate human players of 1100, 1500 and 1900, were rated about 1390, 1470 and 1680 in blitz on 2026-12-06). These numbers are Lichess bot ratings, the closest available scale to Lichess players.
- A performance from 20 games is uncertain by roughly 100-150 Elo; the intervals say how much.
- One virtual draw against the average opponent is added to each label, which pulls a perfect or zero score to a finite number.

## Setup

- Model `checkpoints/laptop_64x6/best_model.pt`; clock 3+2, rated True, labels [1500], games per label 1, opponents within 150, dial site/data/dial.json.
