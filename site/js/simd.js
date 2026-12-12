// A 3 x 3 convolution on 8 x 8 boards in WebAssembly SIMD (four numbers per instruction), for engine.js.
//
// The module is a few hundred bytes, written out below instruction by instruction (no compiler or build step), and
// is compiled when the model loads. Browsers without WebAssembly SIMD (before Safari 16.4, Chrome 91, Firefox 89)
// get null from simdKernel() and engine.js keeps its plain JavaScript convolution.
//
// The convolution runs as im2col + a matrix product. im2col copies the padded input (cin, 10, 10) into col
// (cin * 9, 64): row c * 9 + dy * 3 + dx holds input channel c shifted by (dy, dx), so each output square's
// 3 x 3 neighbourhood lines up in one column. gemm then computes y (cout, 64) = w (cout, cin * 9) x col + bias,
// two output channels and 16 squares (4 vectors) at a time, the 8 sums kept in registers over all of cin * 9.
// The sums are float32, so results differ from the JavaScript path (which adds in float64) by about 1e-6.

// --------------------------------------------------------------------------- a tiny WebAssembly encoder

const I32 = 0x7f, V128 = 0x7b;

function uleb(n) {
  const out = [];
  do {
    let byte = n & 0x7f;
    n >>>= 7;
    if (n) byte |= 0x80;
    out.push(byte);
  } while (n);
  return out;
}

function sleb(n) {
  const out = [];
  for (;;) {
    const byte = n & 0x7f;
    n >>= 7;
    if ((n === 0 && !(byte & 0x40)) || (n === -1 && (byte & 0x40))) { out.push(byte); return out; }
    out.push(byte | 0x80);
  }
}

const str = (s) => [...uleb(s.length), ...[...s].map((ch) => ch.charCodeAt(0))];
const vec = (items) => [...uleb(items.length), ...items.flat()];
const section = (id, bytes) => [id, ...uleb(bytes.length), ...bytes];

// Instructions (locals are numbered: parameters first, then the declared locals).
const get = (i) => [0x20, ...uleb(i)];
const set = (i) => [0x21, ...uleb(i)];
const i32 = (n) => [0x41, ...sleb(n)];
const add = [0x6a], sub = [0x6b], mul = [0x6c], ltU = [0x49];
const loop = (body) => [0x03, 0x40, ...body.flat(), 0x0b];
const brIf = (depth) => [0x0d, ...uleb(depth)];
const f32Load = (offset = 0) => [0x2a, 2, ...uleb(offset)];
const simd = (op, ...rest) => [0xfd, ...uleb(op), ...rest];
const vLoad = (offset = 0) => simd(0x00, 0, ...uleb(offset));       // align 2^0: rows are not 16-byte aligned
const vStore = (offset = 0) => simd(0x0b, 0, ...uleb(offset));
const vLoadSplat = (offset = 0) => simd(0x09, 2, ...uleb(offset));  // one float32, copied to all four lanes
const f32x4Splat = simd(0x13), f32x4Add = simd(0xe4), f32x4Mul = simd(0xe6);
const inc = (local, by) => [...get(local), ...i32(by), ...add, ...set(local)];

// im2col(xp, cin, col): xp (cin, 10, 10) padded input, col (cin * 9, 64), byte addresses.
const XP = 0, CIN = 1, COL = 2, C = 3, SRC = 4, DY = 5, DX = 6, S = 7, R = 8;
const im2col = {
  params: [I32, I32, I32],
  locals: [[6, I32]],
  body: [
    ...i32(0), ...set(C),
    ...loop([                                       // each input channel
      ...get(XP), ...get(C), ...i32(400), ...mul, ...add, ...set(SRC),
      ...i32(0), ...set(DY),
      ...loop([                                     // each row shift
        ...i32(0), ...set(DX),
        ...loop([                                   // each column shift: one row of col
          ...get(SRC), ...get(DY), ...i32(40), ...mul, ...add, ...get(DX), ...i32(4), ...mul, ...add, ...set(S),
          ...i32(8), ...set(R),
          ...loop([                                 // 8 board rows of 8 squares, two vectors each
            ...get(COL), ...get(S), ...vLoad(0), ...vStore(0),
            ...get(COL), ...get(S), ...vLoad(16), ...vStore(16),
            ...inc(S, 40), ...inc(COL, 32),
            ...get(R), ...i32(1), ...sub, ...set(R), ...get(R), ...brIf(0),
          ]),
          ...inc(DX, 1), ...get(DX), ...i32(3), ...ltU, ...brIf(0),
        ]),
        ...inc(DY, 1), ...get(DY), ...i32(3), ...ltU, ...brIf(0),
      ]),
      ...inc(C, 1), ...get(C), ...get(CIN), ...ltU, ...brIf(0),
    ]),
  ],
};

// gemm(col, K, w, b, cout, y): y (cout, 64) = w (cout, K) x col (K, 64) + b; cout even.
const G = { col: 0, K: 1, w: 2, b: 3, cout: 4, y: 5, o: 6, sg: 7, k: 8, pa: 9, pb: 10, cp: 11, out: 12,
            a: [13, 14, 15, 16], e: [17, 18, 19, 20], wa: 21, wb: 22, v: 23 };
const madd = (acc, weight) => [...get(acc), ...get(weight), ...get(G.v), ...f32x4Mul, ...f32x4Add, ...set(acc)];
const gemm = {
  params: [I32, I32, I32, I32, I32, I32],
  locals: [[7, I32], [11, V128]],
  body: [
    ...i32(0), ...set(G.o),
    ...loop([                                       // output channels o and o + 1
      ...get(G.w), ...get(G.o), ...get(G.K), ...mul, ...i32(4), ...mul, ...add, ...set(G.pa),
      ...i32(0), ...set(G.sg),
      ...loop([                                     // squares sg .. sg + 15
        ...G.a.flatMap((a) => [...get(G.b), ...get(G.o), ...i32(4), ...mul, ...add, ...f32Load(0), ...f32x4Splat, ...set(a)]),
        ...G.e.flatMap((e) => [...get(G.b), ...get(G.o), ...i32(4), ...mul, ...add, ...f32Load(4), ...f32x4Splat, ...set(e)]),
        ...get(G.col), ...get(G.sg), ...i32(4), ...mul, ...add, ...set(G.cp),
        ...get(G.pa), ...set(G.pb),                 // pb walks row o; row o + 1 is K * 4 bytes further
        ...get(G.K), ...i32(4), ...mul, ...set(G.out),   // (out holds K * 4 while k runs)
        ...get(G.K), ...set(G.k),
        ...loop([
          ...get(G.pb), ...vLoadSplat(0), ...set(G.wa),
          ...get(G.pb), ...get(G.out), ...add, ...vLoadSplat(0), ...set(G.wb),
          ...[0, 1, 2, 3].flatMap((j) => [
            ...get(G.cp), ...vLoad(16 * j), ...set(G.v),
            ...madd(G.a[j], G.wa), ...madd(G.e[j], G.wb),
          ]),
          ...inc(G.cp, 256), ...inc(G.pb, 4),
          ...get(G.k), ...i32(1), ...sub, ...set(G.k), ...get(G.k), ...brIf(0),
        ]),
        ...get(G.y), ...get(G.o), ...i32(64), ...mul, ...get(G.sg), ...add, ...i32(4), ...mul, ...add, ...set(G.out),
        ...[0, 1, 2, 3].flatMap((j) => [...get(G.out), ...get(G.a[j]), ...vStore(16 * j)]),
        ...[0, 1, 2, 3].flatMap((j) => [...get(G.out), ...get(G.e[j]), ...vStore(256 + 16 * j)]),
        ...inc(G.sg, 16), ...get(G.sg), ...i32(64), ...ltU, ...brIf(0),
      ]),
      ...inc(G.o, 2), ...get(G.o), ...get(G.cout), ...ltU, ...brIf(0),
    ]),
  ],
};

function moduleBytes() {
  const funcs = [im2col, gemm];
  const types = funcs.map((f) => [0x60, ...vec(f.params.map((p) => [p])), 0x00]);
  const bodies = funcs.map((f) => {
    const body = [...vec(f.locals.map(([n, t]) => [...uleb(n), t])), ...f.body, 0x0b];
    return [...uleb(body.length), ...body];
  });
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, vec(types)),
    ...section(2, vec([[...str("env"), ...str("mem"), 0x02, 0x00, 0x01]])),   // memory imported, at least 1 page
    ...section(3, vec(funcs.map((_, i) => uleb(i)))),
    ...section(7, vec([[...str("im2col"), 0x00, 0x00], [...str("gemm"), 0x00, 0x01]])),
    ...section(10, vec(bodies)),
  ]);
}

// --------------------------------------------------------------------------- the kernel

/** The convolution kernel on `memory` (a WebAssembly.Memory), or null where WebAssembly SIMD is missing. */
export function simdKernel(memory) {
  try {
    const bytes = moduleBytes();
    if (typeof WebAssembly === "undefined" || !WebAssembly.validate(bytes)) return null;
    const { exports } = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { mem: memory } });
    return exports;
  } catch {
    return null;
  }
}

export const _moduleBytes = moduleBytes;    // for tests
