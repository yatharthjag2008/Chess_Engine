// The human-like move model, running in the browser (no server).
//
// The network was trained in PyTorch; scripts/build_site.py exports its weights (model.bin) and everything else it
// needs (model.json). This file encodes a position exactly like src/chess_engine/encoding/board.py, recomputes the
// network (convolutions with batch norm folded in, FiLM conditioning on the ratings and clocks, the policy and
// win/draw/loss heads) and turns the move scores into probabilities over the legal moves. The 3 x 3 convolutions,
// nearly all the work, run in WebAssembly SIMD (simd.js) where the browser has it, about 8x faster than the plain
// JavaScript ones kept below for older browsers.
//
//   const model = await loadModel("model/");
//   const { moves, wdl } = model.predict(chess, 1400);     // chess: a chess.js game; moves: likeliest first
//   const move = sampleMove(moves);                         // as often as players of that rating play it

import { simdKernel } from "./simd.js";

const PIECES = ["p", "n", "b", "r", "q", "k"];
const NUM_PLANES = 20;

// --------------------------------------------------------------------------- encoding

/** "e2" -> 12 (rank * 8 + file), seen from White. */
export function squareIndex(name) {
  return (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);
}

/** A square name mirrored top to bottom (Black's view): "e7" -> "e2". */
export function mirror(name) {
  return name[0] + String(9 - Number(name[1]));
}

/** The 20 input planes of the position in ``chess`` (a chess.js game), from the side to move's view. */
export function encode(chess) {
  const planes = new Float32Array(NUM_PLANES * 64);
  const us = chess.turn();
  const flip = us === "b";
  const rows = chess.board();                       // rows[0] is rank 8
  for (let i = 0; i < 8; i++) {
    for (let file = 0; file < 8; file++) {
      const piece = rows[i][file];
      if (!piece) continue;
      const rank = 7 - i;
      const row = flip ? 7 - rank : rank;
      const plane = PIECES.indexOf(piece.type) + (piece.color === us ? 0 : 6);
      planes[plane * 64 + row * 8 + file] = 1;
    }
  }
  const fill = (plane, value) => planes.fill(value, plane * 64, plane * 64 + 64);
  if (us === "w") fill(12, 1);
  const them = us === "w" ? "b" : "w";
  const mine = chess.getCastlingRights(us);
  const theirs = chess.getCastlingRights(them);
  if (mine.k) fill(13, 1);
  if (mine.q) fill(14, 1);
  if (theirs.k) fill(15, 1);
  if (theirs.q) fill(16, 1);
  // The en passant square only counts when the capture is actually legal (as in the training data).
  const ep = chess.moves({ verbose: true }).find((m) => m.isEnPassant());
  if (ep) {
    const target = squareIndex(flip ? mirror(ep.to) : ep.to);
    planes[17 * 64 + target] = 1;
  }
  const halfmove = Number(chess.fen().split(" ")[4]) || 0;
  fill(18, Math.min(halfmove, 100) / 100);
  fill(19, 1);
  return planes;
}

/** The rating bucket of ``rating`` (ratings below the first edge use bucket 0). */
export function bucketOf(rating, edges) {
  let bucket = 0;
  edges.forEach((edge, i) => { if (rating >= edge) bucket = i; });
  return bucket;
}

/** The clock features (seconds left for the mover and the opponent, the time control). */
export function contextFeatures(clock, oppClock, base, increment, logScale) {
  const b = Math.max(base, 1);
  return Float32Array.from([
    Math.min(Math.max(clock, 0) / b, 2),
    Math.min(Math.max(oppClock, 0) / b, 2),
    Math.log1p(Math.max(clock, 0)) / logScale,
    Math.log1p(Math.max(oppClock, 0)) / logScale,
    Math.min(Math.max(increment / 10, 0), 3),
  ]);
}

// --------------------------------------------------------------------------- network pieces

function linear(x, w, b, outDim) {
  const inDim = x.length;
  const y = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let sum = b ? b[o] : 0;
    const row = o * inDim;
    for (let i = 0; i < inDim; i++) sum += w[row + i] * x[i];
    y[o] = sum;
  }
  return y;
}

/** A k x k convolution with zero padding on an 8x8 board: x is (cin, 8, 8), the result (cout, 8, 8).
 *  The 3 x 3 case (nearly all the work) pads each input channel to 10 x 10 once and unrolls the nine weights, so the
 *  inner loop has no bounds checks; 1 x 1 is a plain per-square matrix product. */
function conv(x, cin, w, b, cout, k) {
  if (k === 3) return conv3(x, cin, w, b, cout);
  if (k === 1) return conv1(x, cin, w, b, cout);
  throw new Error(`no ${k} x ${k} convolution`);
}

const padded = new Map();          // cin -> a reusable (cin, 10, 10) buffer, borders always zero

function pad(x, cin) {
  let xp = padded.get(cin);
  if (!xp) {
    xp = new Float32Array(cin * 100);
    padded.set(cin, xp);
  }
  for (let c = 0; c < cin; c++) {
    const src = c * 64;
    const dst = c * 100 + 11;                     // row 1, column 1
    for (let r = 0; r < 8; r++) xp.set(x.subarray(src + r * 8, src + r * 8 + 8), dst + r * 10);
  }
  return xp;
}

function conv3(x, cin, w, b, cout) {
  const xp = pad(x, cin);
  const y = new Float32Array(cout * 64);
  const acc = new Float32Array(64);
  for (let o = 0; o < cout; o++) {
    acc.fill(b[o]);
    for (let c = 0; c < cin; c++) {
      const wo = (o * cin + c) * 9;
      const w0 = w[wo], w1 = w[wo + 1], w2 = w[wo + 2], w3 = w[wo + 3], w4 = w[wo + 4];
      const w5 = w[wo + 5], w6 = w[wo + 6], w7 = w[wo + 7], w8 = w[wo + 8];
      const base = c * 100;
      for (let r = 0; r < 8; r++) {
        const top = base + r * 10;                // the padded row above output row r
        const mid = top + 10;
        const bot = top + 20;
        const out = r * 8;
        for (let col = 0; col < 8; col++) {
          acc[out + col] += w0 * xp[top + col] + w1 * xp[top + col + 1] + w2 * xp[top + col + 2]
            + w3 * xp[mid + col] + w4 * xp[mid + col + 1] + w5 * xp[mid + col + 2]
            + w6 * xp[bot + col] + w7 * xp[bot + col + 1] + w8 * xp[bot + col + 2];
        }
      }
    }
    y.set(acc, o * 64);
  }
  return y;
}

function conv1(x, cin, w, b, cout) {
  const y = new Float32Array(cout * 64);
  for (let o = 0; o < cout; o++) {
    const out = o * 64;
    y.fill(b[o], out, out + 64);
    for (let c = 0; c < cin; c++) {
      const weight = w[o * cin + c];
      const inp = c * 64;
      for (let s = 0; s < 64; s++) y[out + s] += weight * x[inp + s];
    }
  }
  return y;
}

const relu = (x) => { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; };
const silu = (x) => { for (let i = 0; i < x.length; i++) x[i] = x[i] / (1 + Math.exp(-x[i])); return x; };

function softmax(values) {
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

// --------------------------------------------------------------------------- the model

let halfTable = null;     // every float16 bit pattern -> its value (exact in float32)

/** Little-endian float16 numbers (an ArrayBuffer) as a Float32Array. */
export function fromHalves(buffer) {
  if (!halfTable) {
    halfTable = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 0x1f, mantissa = h & 0x3ff;
      halfTable[h] = exponent === 0 ? sign * mantissa * 2 ** -24                              // subnormal or zero
        : exponent === 31 ? (mantissa ? NaN : sign * Infinity)
          : sign * (1 + mantissa / 1024) * 2 ** (exponent - 15);
    }
  }
  const halves = new Uint16Array(buffer);
  const out = new Float32Array(halves.length);
  for (let i = 0; i < halves.length; i++) out[i] = halfTable[halves[i]];
  return out;
}

/** The 3 x 3 convolutions (nearly all the work): run by simd.js where the browser has WebAssembly SIMD. */
function conv3Names(blocks) {
  const names = ["stem"];
  for (let i = 0; i < blocks; i++) names.push(`block${i}.conv1`, `block${i}.conv2`);
  return [...names, "policy.conv"];
}

export class Model {
  /** `simd: false` keeps every convolution in plain JavaScript (the tests compare the two). */
  constructor(manifest, buffer, { simd = true } = {}) {
    this.meta = manifest;
    // model.bin holds float32 or float16 numbers (half the download); its size says which.
    if (buffer.byteLength === manifest.floats * 4) this.data = new Float32Array(buffer);
    else if (buffer.byteLength === manifest.floats * 2) this.data = fromHalves(buffer);
    else throw new Error("model.bin does not match model.json");
    this.channels = manifest.channels;
    this.vocab = new Map(manifest.vocabulary.map((uci, i) => [uci, i]));
    this.simd = simd ? this._startSimd() : null;
    this.backend = this.simd ? "simd" : "js";
  }

  /** Copy the 3 x 3 convolutions' weights into WebAssembly memory, with room for one convolution's work. */
  _startSimd() {
    if (this.channels % 2) return null;             // the kernel makes output channels in pairs
    const names = conv3Names(this.meta.blocks);
    const widest = Math.max(this.channels, NUM_PLANES);
    let floats = 0;
    const layout = new Map();
    for (const name of names) {
      const w = this.t(`${name}.w`), b = this.t(`${name}.b`);
      layout.set(name, { w: floats, b: floats + w.length });
      floats += w.length + b.length;
    }
    const xp = floats, col = xp + widest * 100, y = col + widest * 9 * 64, end = y + this.channels * 64;
    const memory = new WebAssembly.Memory({ initial: Math.ceil((end * 4) / 65536) });
    const kernel = simdKernel(memory);
    if (!kernel) return null;
    const heap = new Float32Array(memory.buffer);
    for (const name of names) {
      const at = layout.get(name);
      heap.set(this.t(`${name}.w`), at.w);
      heap.set(this.t(`${name}.b`), at.b);
    }
    return { kernel, heap, layout, xp, col, y };
  }

  /** The 3 x 3 convolution `name` of x (cin, 8, 8) into cout channels (a new array). */
  conv3(name, x, cin, cout) {
    if (!this.simd) return conv(x, cin, this.t(`${name}.w`), this.t(`${name}.b`), cout, 3);
    const { kernel, heap, layout, xp, col, y } = this.simd;
    for (let c = 0; c < cin; c++) {                 // into the padded input; its zero border is never written
      for (let r = 0; r < 8; r++) {
        const src = c * 64 + r * 8, dst = xp + c * 100 + 11 + r * 10;
        for (let f = 0; f < 8; f++) heap[dst + f] = x[src + f];
      }
    }
    const at = layout.get(name);
    kernel.im2col(xp * 4, cin, col * 4);
    kernel.gemm(col * 4, cin * 9, at.w * 4, at.b * 4, cout, y * 4);
    return heap.slice(y, y + cout * 64);
  }

  t(name) {
    const entry = this.meta.tensors[name];
    if (!entry) throw new Error(`missing tensor ${name}`);
    const size = entry.shape.reduce((a, b) => a * b, 1);
    return this.data.subarray(entry.offset, entry.offset + size);
  }

  /** Move scores (1858) and win/draw/loss for encoded ``planes`` and the conditioning inputs; ``style`` (see
   *  loadStyle) adds a trained player's adapter: an offset to the conditioning, a shift to each block's modulation
   *  and a bias per move. */
  forward(planes, bucket, oppBucket, context, style = null) {
    const C = this.channels;
    const t = (n) => this.t(n);
    const emb = this.meta.tensors["cond.rating"].shape[1];
    const parts = new Float32Array(emb * 3);
    parts.set(t("cond.rating").subarray(bucket * emb, bucket * emb + emb), 0);
    parts.set(t("cond.opponent").subarray(oppBucket * emb, oppBucket * emb + emb), emb);
    parts.set(linear(context, t("cond.clock.w"), t("cond.clock.b"), emb), 2 * emb);
    const cond = linear(silu(linear(parts, t("cond.fc1.w"), t("cond.fc1.b"), C)), t("cond.fc2.w"), t("cond.fc2.b"), C);
    if (style) for (let c = 0; c < C; c++) cond[c] += style.offset[c];

    let x = relu(this.conv3("stem", planes, NUM_PLANES, C));
    for (let i = 0; i < this.meta.blocks; i++) {
      const h = relu(this.conv3(`block${i}.conv1`, x, C, C));
      const mod = linear(cond, t(`block${i}.mod.w`), t(`block${i}.mod.b`), 2 * C);
      if (style) for (let j = 0; j < 2 * C; j++) mod[j] += style.blockShift[i * 2 * C + j];
      for (let c = 0; c < C; c++) {
        const gamma = 1 + mod[c], beta = mod[C + c];
        for (let s = 0; s < 64; s++) h[c * 64 + s] = h[c * 64 + s] * gamma + beta;
      }
      const h2 = this.conv3(`block${i}.conv2`, h, C, C);
      for (let j = 0; j < h2.length; j++) h2[j] += x[j];
      x = relu(h2);
    }

    const p = relu(this.conv3("policy.conv", x, C, C));
    const types = conv(p, C, t("policy.moves.w"), t("policy.moves.b"), 73, 1);
    const logits = new Float32Array(this.meta.gather.length);
    this.meta.gather.forEach((g, i) => { logits[i] = types[g]; });
    if (style) for (let i = 0; i < logits.length; i++) logits[i] += style.policyBias[i];

    const v = relu(conv(x, C, t("value.conv.w"), t("value.conv.b"), 8, 1));
    const joined = new Float32Array(v.length + C);
    joined.set(v, 0);
    joined.set(cond, v.length);
    const hidden = relu(linear(joined, t("value.fc1.w"), t("value.fc1.b"), 128));
    const [loss, draw, win] = softmax(Array.from(linear(hidden, t("value.fc2.w"), t("value.fc2.b"), 3)));
    return { logits, wdl: [win, draw, loss] };
  }

  /** The policy index of a chess.js move, seen from the side to move. */
  indexOf(move, turn) {
    const from = turn === "b" ? mirror(move.from) : move.from;
    const to = turn === "b" ? mirror(move.to) : move.to;
    const under = move.promotion && move.promotion !== "q" ? move.promotion : "";
    return this.vocab.get(from + to + under);
  }

  /** Every legal move with the probability that players rated ``rating`` play it (likeliest first). */
  predict(chess, rating, { oppRating = rating, clock = 180, oppClock = 180, base = 180, increment = 0, style = null } = {}) {
    const legal = chess.moves({ verbose: true });
    if (!legal.length) return { moves: [], wdl: null };
    const edges = this.meta.bucket_edges;
    const context = contextFeatures(clock, oppClock, base, increment, this.meta.log_clock_scale);
    const planes = encode(chess);
    const turn = chess.turn();
    const indices = legal.map((m) => this.indexOf(m, turn));
    const run = (s) => {
      const out = this.forward(planes, bucketOf(rating, edges), bucketOf(oppRating, edges), context, s);
      return { probs: softmax(indices.map((i) => out.logits[i])), wdl: out.wdl };
    };
    let { probs, wdl } = run(null);
    if (style) {                         // the style blended with the base model (StylePredictor in Python)
      const w = style.weight;
      const styled = run(style);
      probs = probs.map((p, i) => w * styled.probs[i] + (1 - w) * p);
      wdl = wdl.map((v, i) => w * styled.wdl[i] + (1 - w) * v);
    }
    const moves = legal.map((m, i) => ({ uci: m.lan, san: m.san, from: m.from, to: m.to,
                                         promotion: m.promotion || null, prob: probs[i] }));
    moves.sort((a, b) => b.prob - a.prob);
    return { moves, wdl };
  }

  /** Compare with the PyTorch numbers stored at export (the model's, or a style's): the largest difference. */
  selfTest(Chess, style = null) {
    let worst = 0;
    for (const test of (style ? style.tests : this.meta.tests)) {
      const { moves, wdl } = this.predict(new Chess(test.fen), test.rating, { oppRating: test.opp_rating, style });
      if (moves.length !== Object.keys(test.probs).length) return { ok: false, worst: Infinity, fen: test.fen };
      for (const m of moves) worst = Math.max(worst, Math.abs(m.prob - test.probs[m.uci]));
      wdl.forEach((v, i) => { worst = Math.max(worst, Math.abs(v - test.wdl[i])); });
    }
    return { ok: worst < 1e-3, worst };
  }
}

export async function loadModel(base = "model/") {
  const [manifest, buffer] = await Promise.all([
    fetch(base + "model.json").then((r) => { if (!r.ok) throw new Error("model.json not found"); return r.json(); }),
    fetch(base + "model.bin").then((r) => { if (!r.ok) throw new Error("model.bin not found"); return r.arrayBuffer(); }),
  ]);
  return new Model(manifest, buffer);
}

/** The styles the site offers (styles/index.json): [{ name, kind, player, games, rating, until }]; none if absent. */
export async function loadStyles(base = "styles/") {
  try {
    const response = await fetch(base + "index.json");
    if (!response.ok) return [];
    const index = await response.json();
    return Array.isArray(index) ? index : [];
  } catch {
    return [];
  }
}

/** One style's adapter (styles/<name>.json), ready for Model.predict's `style` option. */
export async function loadStyle(name, base = "styles/") {
  const response = await fetch(`${base}${encodeURIComponent(name)}.json`);
  if (!response.ok) throw new Error(`style ${name} not found`);
  const data = await response.json();
  return { ...data, offset: Float32Array.from(data.offset), blockShift: Float32Array.from(data.block_shift.flat()),
           policyBias: Float32Array.from(data.policy_bias) };
}

/** The bot's chance of playing each move (as chess_engine.bot.sampling): moves under `minProb` are dropped (the
 *  likeliest always stays), then temperature; they add up to 1. */
export function samplingChances(moves, temperature = 1, minProb = 0) {
  if (!moves.length) return [];
  const best = moves.reduce((a, m) => (m.prob > a.prob ? m : a), moves[0]);
  const weights = moves.map((m) => (m === best || m.prob >= minProb ? Math.pow(m.prob, 1 / Math.max(temperature, 1e-3)) : 0));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

/** Pick one of `moves` with the given chances. */
export function pickByChances(moves, chances, random = Math.random) {
  let r = random() * chances.reduce((a, b) => a + b, 0);
  for (let i = 0; i < moves.length; i++) {
    r -= chances[i];
    if (r <= 0 && chances[i] > 0) return moves[i];
  }
  for (let i = moves.length - 1; i >= 0; i--) if (chances[i] > 0) return moves[i];
  return moves[moves.length - 1];
}

/** Pick a move: ``temperature`` 1 plays each move as often as the players do; lower favours the likeliest. */
export function sampleMove(moves, temperature = 1, random = Math.random, { minProb = 0 } = {}) {
  if (!moves.length) return null;
  return pickByChances(moves, samplingChances(moves, temperature, minProb), random);
}
