// The honest rating dial (data/dial.json, from scripts/calibrate_dial.py and chess_engine/eval/dial.py): a label is the
// bot's measured strength, and the bot plays at the model input that has that strength. A dial with a `scale` (kind
// "lichess") has labels on Lichess's scale, from rated games on Lichess; one without is anchored at 1500.
//
//   const dial = makeDial(await loadDial("data/"));
//   dial.min, dial.max                  // the strengths the bot can actually play (e.g. 1100-1750)
//   dial.inputFor(1600)                 // the rating the model is told to imitate for that strength
//   dial.labelFor(1400)                 // what a model input really plays like
//   dial.settingsFor(1600)              // a ladder's settings: { input, temperature, minProb } for that strength
//
// A ladder dial (points with their own temperature and minimum probability) also sets how careful the bot is:
// loose for weak strengths, careful for strong ones, interpolated between the measured steps.

/** numpy.interp on increasing xs, flat beyond the ends. */
function interp(x, xs, ys) {
  if (x <= xs[0]) return ys[0];
  const last = xs.length - 1;
  if (x >= xs[last]) return ys[last];
  let i = 1;
  while (xs[i] < x) i++;
  return ys[i - 1] + ((x - xs[i - 1]) / (xs[i] - xs[i - 1])) * (ys[i] - ys[i - 1]);
}

/** The dial from dial.json's contents; null gives the plain dial (800-2400, a label is the model's input). */
export function makeDial(data) {
  if (!data || !Array.isArray(data.points) || data.points.length < 2) {
    return { calibrated: false, ladder: false, min: 800, max: 2400, step: 50, anchor: 1500, points: [],
             inputFor: (label) => Math.round(label), labelFor: (input) => input, settingsFor: () => null };
  }
  const inputs = data.points.map((p) => p.input);
  const labels = data.points.map((p) => p.label);
  const ladder = data.points.every((p) => typeof p.temperature === "number" && typeof p.min_prob === "number");
  /** Where `label` falls: the step below it and how far towards the next (as DialCalibration.settings_for). */
  const position = (label) => {
    if (label <= labels[0]) return [0, 0];
    if (label >= labels[labels.length - 1]) return [labels.length - 2, 1];
    let j = 0;
    while (labels[j] < label) j++;
    if (labels[j] === label) return j > 0 ? [j - 1, 1] : [0, 0];
    return [j - 1, (label - labels[j - 1]) / (labels[j] - labels[j - 1])];
  };
  return {
    calibrated: true, ladder, guarded: data.kind === "guarded", min: data.min, max: data.max, step: data.step || 50,
    strength: data.kind === "guarded" && data.points.every((p) => typeof p.path === "number"),
    anchor: data.anchor ?? 1500,
    scale: data.scale ?? null,   // { kind: "lichess", intercept, slope, games, runs } or null (anchored at 1500)
    points: data.points,
    /** A ladder's settings for strength `label`: { input, temperature, minProb } (null for a plain dial). */
    settingsFor(label) {
      if (!ladder) return null;
      const [i, t] = position(label);
      const a = data.points[i];
      const b = data.points[Math.min(i + 1, data.points.length - 1)];
      const mix = (x, y) => (t >= 1 ? y : t <= 0 ? x : x + t * (y - x));
      const out = { input: Math.round(mix(a.input, b.input)), temperature: mix(a.temperature, b.temperature),
                    minProb: mix(a.min_prob, b.min_prob) };
      if (typeof a.keep_blunder === "number" && typeof b.keep_blunder === "number") {   // a guarded dial
        out.keepMistake = mix(a.keep_mistake, b.keep_mistake);
        out.keepBlunder = mix(a.keep_blunder, b.keep_blunder);
        out.keepInaccuracy = mix(a.keep_inaccuracy ?? 1, b.keep_inaccuracy ?? 1);
      }
      // a dial calibrated to game strength (scripts/calibrate_dial.py): where on its strength path the label plays
      if (typeof a.path === "number" && typeof b.path === "number") out.path = Math.round(mix(a.path, b.path));
      return out;
    },
    labelFor: (input) => interp(input, inputs, labels),
    /** The lowest input that plays at `label` (as DialCalibration.input_for; a ladder's interpolated input). */
    inputFor(label) {
      if (ladder) return this.settingsFor(label).input;
      if (label <= labels[0]) return inputs[0];
      if (label >= labels[labels.length - 1]) return inputs[inputs.length - 1];
      let i = 0;
      while (labels[i] < label) i++;
      if (labels[i] === label) return inputs[i];
      const t = (label - labels[i - 1]) / (labels[i] - labels[i - 1]);
      return Math.round(inputs[i - 1] + t * (inputs[i] - inputs[i - 1]));
    },
  };
}

/** data/dial.json, or null if the site has none. */
export async function loadDial(base = "data/") {
  try {
    const response = await fetch(base + "dial.json");
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}
