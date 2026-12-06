// The blunder guard in the browser (src/chess_engine/bot/guard.py): before the bot plays, Stockfish judges each move
// it might play, and by the review's classes (losing 20 win-% points is a mistake, 30 a blunder) a mistake keeps
// `keepMistake` of its chance and a blunder `keepBlunder`; the rest keep all of theirs. The keep values come from the
// dial (scripts/fit_guard.py fits them per rating so the bot errs as often as real players of that rating). When the
// guard would leave nothing (every move a blunder, a lost position), the chances stay as they were.

import { classify, winPercent } from "./review.js";

/** "best", "good", "inaccuracy", "mistake" or "blunder" for a move worth `cp` where the best is worth `bestCp`. */
export function moveClass(bestCp, cp) {
  const lost = winPercent(bestCp) - winPercent(Math.min(cp, bestCp));
  return classify(lost, cp >= bestCp);
}

/** Each judged move's weight: keepBlunder / keepMistake / keepInaccuracy by its class, otherwise 1. */
export function guardWeights(bestCp, values, { keepMistake = 1, keepBlunder = 1, keepInaccuracy = 1 } = {}) {
  const out = {};
  for (const [uci, cp] of Object.entries(values)) {
    const cls = moveClass(bestCp, cp);
    out[uci] = cls === "blunder" ? keepBlunder : cls === "mistake" ? keepMistake : cls === "inaccuracy" ? keepInaccuracy : 1;
  }
  return out;
}

/** The chances after the guard, in the order of `ucis` (unjudged moves keep theirs). */
export function guardedChances(ucis, chances, bestCp, values, keep) {
  const weights = guardWeights(bestCp, values, keep);
  const guarded = chances.map((c, i) => c * (weights[ucis[i]] ?? 1));
  const total = guarded.reduce((a, b) => a + b, 0);
  const plain = chances.reduce((a, b) => a + b, 0);
  return total > 0 ? guarded.map((c) => c / total) : chances.map((c) => c / plain);
}

/** Whether a guard does anything (both keeps 1: no). */
export const guardIsOn = (keep) => Boolean(keep)
  && (keep.keepMistake < 1 || keep.keepBlunder < 1 || (keep.keepInaccuracy ?? 1) < 1);
