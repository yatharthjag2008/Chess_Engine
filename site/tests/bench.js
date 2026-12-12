// Timing of the in-browser network: one pass, and one side of a real game's rating estimate.

import { Chess } from "../vendor/chess.js";
import { Model, encode, contextFeatures, loadModel } from "../js/engine.js";
import { playerGames } from "../js/games.js";
import { loadRatingData } from "../js/rating.js";
import { sideLikelihoods } from "../js/analyse.js";
import { ScoringPool, workerCount } from "../js/pool.js";

const out = [];
const model = await loadModel("../model/");
await loadRatingData("../data/");
const chess = new Chess("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4");
const planes = encode(chess);
const context = contextFeatures(180, 180, 180, 0, model.meta.log_clock_scale);
function msPerPass(m, passes) {
  for (let i = 0; i < 5; i++) m.forward(planes, 3, 3, context);     // warm up
  const start = performance.now();
  for (let i = 0; i < passes; i++) m.forward(planes, i % 8, 3, context);
  return ((performance.now() - start) / passes).toFixed(2);
}
out.push(`ms_per_pass=${msPerPass(model, 200)} (${model.backend})`);
out.push(`ms_per_pass_plain_js=${msPerPass(new Model(model.meta, model.data.buffer, { simd: false }), 40)}`);
let t;

const pgn = await (await fetch("bench_game.pgn")).text();
const side = playerGames(pgn).games[0];
t = performance.now();
await sideLikelihoods(model, side);
out.push(`side_moves=${side.moves.length} side_seconds=${((performance.now() - t) / 1000).toFixed(2)}`);
const pool = new ScoringPool({ modelBase: "../model/" });
t = performance.now();
await pool.start();
out.push(`workers=${pool.size} start_seconds=${((performance.now() - t) / 1000).toFixed(2)}`);
t = performance.now();
await pool.score(side);
out.push(`pool_side_seconds=${((performance.now() - t) / 1000).toFixed(2)}`);
pool.terminate();
out.push(`cores=${navigator.hardwareConcurrency} (workerCount ${workerCount()})`);
document.getElementById("results").textContent = out.join("\n") + "\nRESULT passed=1 failed=0";
fetch("/__results", { method: "POST", body: document.getElementById("results").textContent });
