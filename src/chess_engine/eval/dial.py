"""An honest rating dial: what each setting really plays like, from the Elo-dial validation (step 11).

The model is told a rating (its *input*: "play like Lichess players rated 1400"), but it changes its play less than
the rating says: in the validation games the settings 800 to 2300 measured only about 670 Elo apart, 800 and 1100
played alike, and 2000 measured no stronger than 1700. The dial's *labels* should mean strength, so:

1. the measured strengths are made non-decreasing (weighted isotonic regression: a setting is never shown as
   weaker than a lower one, which the measurement cannot tell apart within its noise anyway);
2. a label differs from another by exactly the measured Elo difference of their inputs, with one **anchor**: the
   input 1500 (the middle of the training data) keeps the label 1500. The measurements are on Stockfish's Elo
   scale, not Lichess's, so differences are meaningful and the anchor is an assumption, not a measurement;
3. a label is turned back into the input that plays at that strength (the lowest one, where several play alike,
   except that the anchor always plays at its own input).

So the dial only offers the strengths the bot can actually play, and steps on it are real Elo steps.

**A strength ladder.** Careful sampling (a low temperature and a minimum probability) stops the bot's blunders but
makes every rating play alike, so the dial also sets carefulness: each measured step of a ladder run
(``elo_validation.py --ladder``) has its own temperature and minimum probability, and a chosen strength gets the
input, temperature and minimum interpolated between the steps around it (:meth:`DialCalibration.settings_for`).
The labels keep the scale of the plain dial: ``anchor_strength`` is what the input 1500 measured with temperature 1
(the plain dial's anchor), taken from that run.

**On Lichess's scale.** The anchor is an assumption; games on Lichess measure it. Rated games at a few labels
(``chess_engine.eval.lichess_strength``) give each a Lichess performance, and a weighted straight line from the
measured (Stockfish) strength to that performance (:func:`fit_line`) puts every setting on Lichess's scale
(:meth:`DialCalibration.rescaled`): a label is then the Lichess rating the setting plays at, not 1500 plus a
difference. A straight line keeps the order of the settings, and it needs only two numbers from a few noisy
performances.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def isotonic(values: Sequence[float], weights: Sequence[float]) -> list[float]:
    """The non-decreasing sequence closest to ``values`` in weighted least squares (pool adjacent violators)."""
    if len(values) != len(weights) or not len(values):
        raise ValueError("values and weights must be non-empty and of the same length")
    blocks: list[list[float]] = []            # [weighted mean, total weight, count]
    for v, w in zip(values, weights):
        if w <= 0:
            raise ValueError("weights must be positive")
        blocks.append([float(v), float(w), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    out: list[float] = []
    for mean, _, count in blocks:
        out.extend([mean] * count)
    return out


@dataclass(frozen=True)
class DialPoint:
    input: int            # the rating the model is told
    measured: float       # its measured strength (Stockfish's Elo scale)
    low: float            # 95% interval of the measurement
    high: float
    fitted: float         # after isotonic regression
    label: float          # what the dial shows for it
    temperature: float | None = None    # a ladder step's own sampling (None: the plain dial's)
    min_prob: float | None = None


@dataclass(frozen=True)
class DialCalibration:
    points: list[DialPoint]               # by input
    anchor: int = 1500                    # this input keeps this label
    anchor_strength: float | None = None  # a ladder: the measured strength that gets the label `anchor`

    @property
    def inputs(self) -> np.ndarray:
        return np.array([p.input for p in self.points], dtype=np.float64)

    @property
    def labels(self) -> np.ndarray:
        return np.array([p.label for p in self.points], dtype=np.float64)

    def label_for(self, rating_input: float) -> float:
        """The honest label of an input (flat beyond the measured settings)."""
        return float(np.interp(rating_input, self.inputs, self.labels))

    def input_for(self, label: float) -> int:
        """The lowest input that plays at ``label``, the anchor at its own label (labels outside the range give the
        end settings)."""
        inputs, labels = self.inputs, self.labels
        if label <= labels[0]:
            return int(inputs[0])
        if label >= labels[-1]:
            return int(inputs[-1])
        # On a label (a plateau where several inputs measured alike, up to rounding): its lowest input, unless the
        # anchor is on it, which keeps its own label by definition (a newly trained model measured 1200 and 1500 alike).
        on = inputs[np.isclose(labels, label, rtol=0, atol=1e-6)]
        if len(on):
            return self.anchor if self.anchor in on else int(on[0])
        i = int(np.searchsorted(labels, label, side="left"))   # first point with label > target
        t = (label - labels[i - 1]) / (labels[i] - labels[i - 1])
        return int(round(inputs[i - 1] + t * (inputs[i] - inputs[i - 1])))

    def settings_for(self, label: float) -> dict:
        """A ladder's settings for strength ``label``: the input, temperature and minimum probability, each
        interpolated between the two steps around it (the ends beyond the range; the lower step on a plateau)."""
        labels = self.labels
        points = self.points
        if label <= labels[0] or len(points) == 1:
            i, t = 0, 0.0
        elif label >= labels[-1]:
            i, t = len(points) - 2, 1.0
        else:
            j = int(np.searchsorted(labels, label, side="left"))
            if labels[j] == label:
                i, t = (j - 1, 1.0) if j > 0 else (0, 0.0)
            else:
                i, t = j - 1, (label - labels[j - 1]) / (labels[j] - labels[j - 1])
        a, b = points[i], points[min(i + 1, len(points) - 1)]
        mix = lambda x, y: x + t * (y - x)   # noqa: E731
        temperature = mix(a.temperature, b.temperature) if a.temperature is not None else None
        min_prob = mix(a.min_prob, b.min_prob) if a.min_prob is not None else None
        return {"input": int(round(mix(a.input, b.input))), "temperature": temperature, "min_prob": min_prob}

    def rescaled(self, intercept: float, slope: float) -> DialCalibration:
        """The same settings with labels on another scale: ``intercept + slope * strength`` (strength after the
        smoothing), such as a fit to Lichess performances (:func:`fit_line`). The slope must be positive, so the order
        is kept."""
        if not slope > 0:
            raise ValueError(f"a rescaled dial needs a positive slope (got {slope})")
        points = [DialPoint(p.input, p.measured, p.low, p.high, p.fitted, intercept + slope * p.fitted,
                            p.temperature, p.min_prob) for p in self.points]
        return DialCalibration(points, self.anchor, self.anchor_strength)

    def strength_at(self, rating_input: float) -> float:
        """The smoothed measured strength of an input (interpolated between the measured ones, flat beyond)."""
        return float(np.interp(rating_input, self.inputs, [p.fitted for p in self.points]))

    def range(self, step: int = 50) -> tuple[int, int]:
        """The labels the dial offers: the measured range, rounded inwards to ``step``."""
        low = int(np.ceil(self.labels[0] / step) * step)
        high = int(np.floor(self.labels[-1] / step) * step)
        return low, high

    def to_dict(self, step: int = 50) -> dict:
        low, high = self.range(step)
        out = {"anchor": self.anchor, "step": step, "min": low, "max": high,
               "points": [asdict(p) for p in self.points]}
        if self.anchor_strength is not None:
            out["anchor_strength"] = self.anchor_strength
        return out


def fit_line(x: Sequence[float], y: Sequence[float], sd: Sequence[float]) -> tuple[float, float]:
    """The weighted least-squares line ``y = intercept + slope * x`` (each point weighs ``1 / sd**2``); returns
    ``(intercept, slope)``."""
    if not len(x) == len(y) == len(sd) or len(x) < 2:
        raise ValueError("need at least two points, each with x, y and sd")
    if len(set(float(v) for v in x)) < 2:
        raise ValueError("the points need at least two different x")
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = 1.0 / np.maximum(np.asarray(sd, dtype=float), 1.0) ** 2
    mx, my = np.average(xs, weights=w), np.average(ys, weights=w)
    slope = float(np.sum(w * (xs - mx) * (ys - my)) / np.sum(w * (xs - mx) ** 2))
    return float(my - slope * mx), slope


def calibrate(bots: Sequence[dict], anchor: int = 1500, ladder: Sequence[dict] | None = None,
              anchor_strength: float | None = None) -> DialCalibration:
    """The calibration from the validation's per-setting results (``results.json``'s ``bots``: dial, measured,
    interval); each measurement weighs by its precision (from its 95% interval). For a ladder run, ``ladder``
    (``results.json``'s ``setup.ladder``) gives each step's sampling and ``anchor_strength`` the label scale."""
    rows = sorted(bots, key=lambda b: b["dial"])
    if len(rows) < 2:
        raise ValueError("need at least two measured settings")
    measured = [float(b["measured"]) for b in rows]
    sds = [max((b["interval"][1] - b["interval"][0]) / 3.92, 1.0) for b in rows]
    fitted = isotonic(measured, [1 / sd**2 for sd in sds])
    inputs = np.array([b["dial"] for b in rows], dtype=np.float64)
    steps = {int(s["rating"]): s for s in (ladder or [])}
    if ladder is not None:
        if anchor_strength is None:
            raise ValueError("a ladder needs anchor_strength (the plain dial's measured strength at the anchor)")
        if set(steps) != {int(b["dial"]) for b in rows}:
            raise ValueError("the ladder's steps do not match the measured settings")
        at_anchor = float(anchor_strength)
    else:
        if not inputs[0] <= anchor <= inputs[-1]:
            raise ValueError(f"the anchor {anchor} is outside the measured settings")
        at_anchor = float(np.interp(anchor, inputs, fitted))
    points = []
    for b, m, f in zip(rows, measured, fitted):
        step = steps.get(int(b["dial"]))
        points.append(DialPoint(int(b["dial"]), m, float(b["interval"][0]), float(b["interval"][1]), f,
                                anchor + f - at_anchor,
                                float(step["temperature"]) if step else None, float(step["min_prob"]) if step else None))
    return DialCalibration(points, anchor, float(anchor_strength) if ladder is not None else None)


def anchor_strength_of(results_path: str | Path, anchor: int = 1500) -> float:
    """What the input ``anchor`` measured in a plain (temperature 1) run: the strength that keeps its label."""
    return float(np.interp(anchor, load_calibration(results_path, anchor).inputs,
                           [p.fitted for p in load_calibration(results_path, anchor).points]))


def load_calibration(results_path: str | Path, anchor: int = 1500,
                     anchor_strength: float | None = None) -> DialCalibration:
    """The calibration from an Elo-dial validation's ``results.json`` (a ladder run needs ``anchor_strength``)."""
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    ladder = data.get("setup", {}).get("ladder")
    return calibrate(data["bots"], anchor, ladder, anchor_strength if ladder else None)
