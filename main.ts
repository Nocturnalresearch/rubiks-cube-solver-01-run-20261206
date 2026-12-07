// main.ts — Rubik's Cube 3x3 solver, written from scratch in this session.
//
// Method: Herbert Kociemba's two-phase algorithm, implemented from first
// principles on a cubie model (corner permutation + orientation, edge
// permutation + orientation).
//   Phase 1 searches for a sequence that takes the cube into the subgroup G1
//   (every piece oriented, and the four middle-slice edges inside the middle
//   slice). Phase 2 solves within G1 using only moves that preserve it
//   (quarter turns of U/D, half turns of every face).
// Both phases are iterative-deepening depth-first search with pruning tables
// generated deterministically at run time. The solver enumerates many
// phase-1 solutions and solves each in phase 2, keeping the shortest total
// found inside a fixed per-cube node budget. The output is therefore a pure
// function of the input: no clock, no randomness, no environment reads as a
// source of variation, so two runs write byte-identical answers.
//
// Input : $MAKEFUN_INPUT_DIR/<id>/cube.txt (default /input), one 54-letter
//         facelet string per cube, Kociemba order, faces U R F D L B.
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output), moves
//         separated by whitespace, half-turn metric.
//
// Node 22 (types stripped natively): erasable TypeScript only, no deps.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Tunables (fixed work budgets — determinism comes from these, never the clock)
// ---------------------------------------------------------------------------
const PER_CUBE_NODES = 25000000; // total search nodes allowed per cube
const PER_P1_LEVEL_NODES = 15000000; // nodes allowed per phase-1 depth level
const PER_P2_CALL_NODES = 500000; // nodes allowed per single phase-2 search
const MAX_P1_PER_LEVEL = 8000; // phase-1 solutions tried per depth level
const EMERGENCY_NODES = 50000000; // fallback search when no solution yet

// ---------------------------------------------------------------------------
// Cube model
// ---------------------------------------------------------------------------
// Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB (0..7).
// Edges   UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR (0..11).
// A cube is { cp, co, ep, eo }: cp[i] is the cubie at corner position i,
// co[i] its twist (0..2); ep[i] the cubie at edge position i, eo[i] its
// flip (0..1). The solved cube has cp[i] = i, co[i] = 0, ep[i] = i,
// eo[i] = 0.
const FACES = 'URFDLB';
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of each face
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3991680, 479001600];
// Binomial coefficients C[n][k] for n <= 12.
const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array(13).fill(0));
  for (let k = 0; k <= 12; k++) {
    CNK[n][k] = k === 0 || k === n ? 1 : k > n ? 0 : CNK[n - 1][k - 1] + CNK[n - 1][k];
  }
}
const C = (n, k) => (k < 0 || k > n || n < 0 ? 0 : CNK[n][k]);

// The six quarter turns, as cubie permutations and orientation deltas.
// Applying a move M to a cube X gives Y with
//   Y.cp[to] = X.cp[M.cp[to]],  Y.co[to] = (X.co[M.cp[to]] + M.co[to]) % 3
//   Y.ep[to] = X.ep[M.ep[to]],  Y.eo[to] = (X.eo[M.ep[to]] + M.eo[to]) % 2
// (a clockwise quarter turn of the named face, seen looking at that face).
// These six definitions are the move semantics of the competition's cube.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

/** Compose two moves: the result of applying A, then B. */
function composeMove(A, B) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    cp[to] = A.cp[B.cp[to]];
    co[to] = (A.co[B.cp[to]] + B.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    ep[to] = A.ep[B.ep[to]];
    eo[to] = (A.eo[B.ep[to]] + B.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

/** The 18 moves: move m = face*3 + power, power 0 quarter, 1 half, 2 counter. */
const MOVES = [];
const MOVE_NAMES = [];
for (let f = 0; f < 6; f++) {
  let m = BASIC[f];
  for (let p = 0; p < 3; p++) {
    MOVES.push(m);
    MOVE_NAMES.push(FACES[f] + ['', '2', "'"][p]);
    m = composeMove(m, BASIC[f]);
  }
}

/** Position permutation of a move: POS[q] is the new position of the cubie at q. */
function invPerm(p) {
  const inv = new Array(p.length);
  for (let to = 0; to < p.length; to++) inv[p[to]] = to;
  return inv;
}
const CORNER_POS = MOVES.map((m) => invPerm(m.cp));
const EDGE_POS = MOVES.map((m) => invPerm(m.ep));

// Phase 2 moves: quarter turns of U/D and half turns of every face.
const G1 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// ---------------------------------------------------------------------------
// Facelets
// ---------------------------------------------------------------------------
// Facelet indices (0-based) of each corner and edge, in Kociemba order.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** A 54-letter facelet string as a cube, or null when it names no cube. */
export function parseFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  const seenC = new Set();
  const seenE = new Set();
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    let ori = 0;
    while (ori < 3 && s[fl[ori]] !== 'U' && s[fl[ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c0 = s[fl[ori]];
    const c1 = s[fl[(ori + 1) % 3]];
    const c2 = s[fl[(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === c0 && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j;
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const a = s[fl[0]];
    const b = s[fl[1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

/** The facelet string of a cube. */
export function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) {
      out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
    }
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) {
      out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
    }
  }
  return out.join('');
}

export function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

/** Apply move m to cube c, in place. */
export function applyMove(c, m) {
  const M = MOVES[m];
  const ncp = new Array(8);
  const nco = new Array(8);
  const nep = new Array(12);
  const neo = new Array(12);
  for (let to = 0; to < 8; to++) {
    ncp[to] = c.cp[M.cp[to]];
    nco[to] = (c.co[M.cp[to]] + M.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    nep[to] = c.ep[M.ep[to]];
    neo[to] = (c.eo[M.ep[to]] + M.eo[to]) % 2;
  }
  c.cp = ncp;
  c.co = nco;
  c.ep = nep;
  c.eo = neo;
  return c;
}

export function applyMoves(c, moves) {
  for (const m of moves) applyMove(c, m);
  return c;
}

export function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
// twist: corner orientation, sum co[i]*3^i for i = 0..6 (0..2186).
// flip:  edge orientation, sum eo[i]*2^i for i = 0..10 (0..2047).
// slice: the four middle-slice edges (cubies 8..11): the combination index
//        of their four positions (0..494) times 24 plus the Lehmer rank of
//        their order (0..23), giving 0..11879.
// cpRank: Lehmer rank of the corner permutation (0..40319).
// epRank: Lehmer rank of the eight U/D-edge cubies over the U/D positions
//         (0..40319); in G1 the U/D edges never leave those positions.
// spRank: Lehmer rank of the four slice-edge cubies over the slice positions
//         (0..23); in G1 the slice edges never leave those positions.

export function twistCoord(co) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
export function twistDecode(t, co) {
  let s = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    s += co[i];
    t = (t / 3) | 0;
  }
  co[7] = (3 - (s % 3)) % 3;
}

export function flipCoord(eo) {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
export function flipDecode(f, eo) {
  let s = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = f & 1;
    s += eo[i];
    f >>= 1;
  }
  eo[11] = s % 2;
}

/** Combination index of four sorted positions (0..494). */
function combIndex(pos) {
  return C(pos[0], 1) + C(pos[1], 2) + C(pos[2], 3) + C(pos[3], 4);
}
/** Decode a combination index into four sorted positions. */
function combDecode(comb, pos) {
  for (let k = 3; k >= 0; k--) {
    let n = k;
    while (C(n + 1, k + 1) <= comb) n++;
    pos[k] = n;
    comb -= C(n, k + 1);
  }
}
/** Lehmer rank of a permutation of 0..n-1. */
function permRank(a) {
  let r = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}
/** Decode a Lehmer rank into a permutation of 0..n-1. */
function permUnrank(r, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (r / f) | 0;
    r %= f;
    out[i] = avail[idx];
    avail.splice(idx, 1);
  }
}

export function sliceCoord(ep) {
  const pos = [];
  const cub = [];
  for (let p = 0; p < 12; p++) {
    if (ep[p] >= 8) {
      pos.push(p);
      cub.push(ep[p] - 8);
    }
  }
  return combIndex(pos) * 24 + permRank(cub);
}
export function sliceDecode(s, pos, cub) {
  combDecode((s / 24) | 0, pos);
  permUnrank(s % 24, 4, cub);
}

export function cpRank(cp) {
  return permRank(cp);
}
export function cpUnrank(r, out) {
  permUnrank(r, 8, out);
}
export function epRank(ep) {
  // Lehmer rank of the eight U/D-edge cubies over positions 0..7.
  let r = 0;
  for (let i = 0; i < 8; i++) {
    let c = 0;
    for (let j = i + 1; j < 8; j++) if (ep[j] < ep[i]) c++;
    r += c * FACT[7 - i];
  }
  return r;
}
export function epUnrank(r, out) {
  permUnrank(r, 8, out);
}
export function spRank(ep) {
  // Lehmer rank of the four slice-edge cubies over positions 8..11.
  const a = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  return permRank(a);
}
export function spUnrank(r, out) {
  permUnrank(r, 4, out);
  for (let i = 0; i < 4; i++) out[i] += 8;
}

// ---------------------------------------------------------------------------
// Coordinate move tables and pruning tables (generated at run time)
// ---------------------------------------------------------------------------
// Move tables say how each coordinate changes under each move; pruning
// tables say, for a pair of coordinates, the exact distance to solved in
// that projected space (a lower bound on the true distance). Both are built
// once, deterministically, by direct construction and breadth-first search.

let TWIST_MOVE; // [2187][18]
let FLIP_MOVE; // [2048][18]
let SLICE_MOVE; // [11880][18]
let SLICE_TO_495; // [11880] -> combination index 0..494
let S495_MOVE; // [495][18]
let CP_MOVE; // [40320][10] over the G1 moves
let EP_MOVE; // [40320][10] over the G1 moves
let SP_MOVE; // [24][10] over the G1 moves
let PRUN_SF; // [2048*495] slice+flip phase-1 pruning
let PRUN_ST; // [2187*495] slice+twist phase-1 pruning
let PRUN_C; // [24*40320] slice+corner phase-2 pruning
let PRUN_E; // [24*40320] slice+edge phase-2 pruning

function sort4Pairs(pos, cub) {
  // Insertion sort of four (position, cubie) pairs by position.
  for (let i = 1; i < 4; i++) {
    const p = pos[i];
    const c = cub[i];
    let j = i - 1;
    while (j >= 0 && pos[j] > p) {
      pos[j + 1] = pos[j];
      cub[j + 1] = cub[j];
      j--;
    }
    pos[j + 1] = p;
    cub[j + 1] = c;
  }
}

function buildMoveTables() {
  // twist / flip move tables.
  TWIST_MOVE = new Uint16Array(2187 * 18);
  FLIP_MOVE = new Uint16Array(2048 * 18);
  const co = new Array(8);
  const nco = new Array(8);
  const eo = new Array(12);
  const neo = new Array(12);
  for (let t = 0; t < 2187; t++) {
    twistDecode(t, co);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let to = 0; to < 8; to++) nco[to] = (co[M.cp[to]] + M.co[to]) % 3;
      TWIST_MOVE[t * 18 + m] = twistCoord(nco);
    }
  }
  for (let f = 0; f < 2048; f++) {
    flipDecode(f, eo);
    for (let m = 0; m < 18; m++) {
      const M = MOVES[m];
      for (let to = 0; to < 12; to++) neo[to] = (eo[M.ep[to]] + M.eo[to]) % 2;
      FLIP_MOVE[f * 18 + m] = flipCoord(neo);
    }
  }
  // slice move table (11880) and its 495-combination reduction.
  SLICE_MOVE = new Uint16Array(11880 * 18);
  SLICE_TO_495 = new Uint16Array(11880);
  S495_MOVE = new Uint16Array(495 * 18);
  const pos = new Array(4);
  const cub = new Array(4);
  const npos = new Array(4);
  const ncub = new Array(4);
  for (let s = 0; s < 11880; s++) {
    sliceDecode(s, pos, cub);
    SLICE_TO_495[s] = (s / 24) | 0;
    for (let m = 0; m < 18; m++) {
      const P = EDGE_POS[m];
      for (let k = 0; k < 4; k++) {
        npos[k] = P[pos[k]];
        ncub[k] = cub[k];
      }
      sort4Pairs(npos, ncub);
      SLICE_MOVE[s * 18 + m] = combIndex(npos) * 24 + permRank(ncub);
    }
  }
  for (let c = 0; c < 495; c++) {
    combDecode(c, pos);
    for (let m = 0; m < 18; m++) {
      const P = EDGE_POS[m];
      for (let k = 0; k < 4; k++) npos[k] = P[pos[k]];
      // sort the four positions
      for (let i = 1; i < 4; i++) {
        const p = npos[i];
        let j = i - 1;
        while (j >= 0 && npos[j] > p) {
          npos[j + 1] = npos[j];
          j--;
        }
        npos[j + 1] = p;
      }
      S495_MOVE[c * 18 + m] = combIndex(npos);
    }
  }
  // phase-2 permutation move tables over the ten G1 moves.
  CP_MOVE = new Uint16Array(40320 * 10);
  EP_MOVE = new Uint16Array(40320 * 10);
  SP_MOVE = new Uint16Array(24 * 10);
  const cp = new Array(8);
  const ncp = new Array(8);
  const ep = new Array(8);
  const nep = new Array(8);
  for (let r = 0; r < 40320; r++) {
    cpUnrank(r, cp);
    epUnrank(r, ep);
    for (let g = 0; g < 10; g++) {
      const M = MOVES[G1[g]];
      for (let to = 0; to < 8; to++) {
        ncp[to] = cp[M.cp[to]];
        nep[to] = ep[M.ep[to]];
      }
      CP_MOVE[r * 10 + g] = cpRank(ncp);
      EP_MOVE[r * 10 + g] = epRank(nep);
    }
  }
  const sp = new Array(4);
  const nsp = new Array(4);
  for (let r = 0; r < 24; r++) {
    permUnrank(r, 4, sp);
    for (let g = 0; g < 10; g++) {
      const M = MOVES[G1[g]];
      for (let k = 0; k < 4; k++) nsp[k] = sp[M.ep[8 + k] - 8];
      SP_MOVE[r * 10 + g] = permRank(nsp);
    }
  }
}

/**
 * Breadth-first distances from `start` in a projected space.
 * state = coordA * nB + coordB; coordMoveA is [nA][nMoves], coordMoveB is
 * [nB][nMoves]. The move set is symmetric (every move's inverse is a move),
 * so the distance from the solved state is the distance to it, which is
 * what the search prunes with. States never reached stay 255 and are reset
 * to 0 afterwards (0 is always a safe lower bound; unreachable states never
 * occur in a real search, since every search state comes from a real cube).
 */
function bfsPrun(nA, nB, moveA, moveB, nMoves, start) {
  const size = nA * nB;
  const t = new Uint8Array(size);
  t.fill(255);
  t[start] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = start;
  while (head < tail) {
    const s = queue[head++];
    const d = t[s] + 1;
    const a = (s / nB) | 0;
    const b = s % nB;
    const baseA = a * nMoves;
    const baseB = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const ns = moveA[baseA + m] * nB + moveB[baseB + m];
      if (t[ns] === 255) {
        t[ns] = d;
        queue[tail++] = ns;
      }
    }
  }
  for (let i = 0; i < size; i++) if (t[i] === 255) t[i] = 0;
  return t;
}

function buildPrunTables() {
  // Phase 1: the solved state has flip/twist 0 and slice495 494 (the four
  // slice edges sit at positions 8..11), so the BFS starts at index 494.
  PRUN_SF = bfsPrun(2048, 495, FLIP_MOVE, S495_MOVE, 18, 494);
  PRUN_ST = bfsPrun(2187, 495, TWIST_MOVE, S495_MOVE, 18, 494);
  // Phase 2: the solved state is sp 0, corner/edge rank 0, so index 0.
  PRUN_C = bfsPrun(24, 40320, SP_MOVE, CP_MOVE, 10, 0);
  PRUN_E = bfsPrun(24, 40320, SP_MOVE, EP_MOVE, 10, 0);
}

let TABLES_READY = false;
function ensureTables() {
  if (TABLES_READY) return;
  buildMoveTables();
  buildPrunTables();
  TABLES_READY = true;
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
// Two sentinel values: BUDGET_OUT ends the whole cube (hard node budget),
// P2_CAP_OUT only abandons one phase-2 attempt (soft per-call cap).
const BUDGET_OUT = { kind: 'budget' };

class Solver {
  constructor() {
    ensureTables();
    this.p1Path = new Array(13).fill(0);
    this.p2Path = new Array(19).fill(0);
    this.nodesUsed = 0;
    this.hardLimit = PER_CUBE_NODES;
    this.softLimit = PER_CUBE_NODES;
    this.p1Aborted = false;
    this.p2Aborted = false;
    this.p2FoundDepth = -1;
    this.best = null;
    this.bestLen = 99;
  }

  // -- phase 1 -------------------------------------------------------------
  // Depth-first search for phase-1 solutions of length <= limit. Calls
  // onSol(moves, depth) for each solution found (a path that reaches G1:
  // twist 0, flip 0, all four slice edges in the middle slice). Stops after
  // maxSol solutions, when onSol returns true, or when the soft node cap is
  // hit (sets p1Aborted). The hard node budget throws BUDGET_OUT.
  enumP1(twist, flip, slice, limit, maxSol, onSol) {
    this.p1Found = 0;
    this.p1Stop = false;
    this.p1Aborted = false;
    this.p1Rec(twist, flip, slice, 0, limit, -1, maxSol, onSol);
  }

  p1Rec(twist, flip, slice, depth, limit, prevFace, maxSol, onSol) {
    if (++this.nodesUsed > this.hardLimit) throw BUDGET_OUT;
    if (this.nodesUsed > this.softLimit) {
      this.p1Aborted = true;
      return;
    }
    if (twist === 0 && flip === 0 && SLICE_TO_495[slice] === 494) {
      this.p1Found++;
      if (onSol(this.p1Path.slice(0, depth), depth)) this.p1Stop = true;
      return;
    }
    if (depth === limit || this.p1Stop || this.p1Found >= maxSol) return;
    const s495 = SLICE_TO_495[slice];
    const a = PRUN_SF[flip * 495 + s495];
    const b = PRUN_ST[twist * 495 + s495];
    if (depth + (a > b ? a : b) > limit) return;
    for (let m = 0; m < 18; m++) {
      if (this.p1Stop || this.p1Aborted || this.p1Found >= maxSol) return;
      const f = (m / 3) | 0;
      if (f === prevFace) continue;
      if (prevFace >= 0 && OPP[f] === prevFace && f < prevFace) continue;
      this.p1Path[depth] = m;
      this.p1Rec(
        TWIST_MOVE[twist * 18 + m],
        FLIP_MOVE[flip * 18 + m],
        SLICE_MOVE[slice * 18 + m],
        depth + 1,
        limit,
        f,
        maxSol,
        onSol,
      );
    }
  }

  // -- phase 2 -------------------------------------------------------------
  // A single depth-limited search inside G1. Returns the first move list
  // found within `limit` (not necessarily the shortest one — the caller only
  // needs a total under its current best), or null when there is none
  // within the limit or the per-call node cap is hit. The hard node budget
  // throws BUDGET_OUT.
  searchP2Direct(cp, ep, sp, limit, cap) {
    const savedSoft = this.softLimit;
    this.softLimit = Math.min(this.hardLimit, this.nodesUsed + cap);
    this.p2Aborted = false;
    this.p2FoundDepth = -1;
    let result = null;
    try {
      if (this.p2Rec(cp, ep, sp, 0, limit, -1)) {
        result = this.p2Path.slice(0, this.p2FoundDepth);
      }
    } finally {
      this.softLimit = savedSoft;
    }
    return result;
  }

  // Iterative-deepening phase-2 search. Returns the shortest move list up
  // to hi, or null. Kept for the emergency fallback, where the shortest
  // available solution is worth the extra work.
  searchP2(cp, ep, sp, lo, hi, cap) {
    const savedSoft = this.softLimit;
    this.softLimit = Math.min(this.hardLimit, this.nodesUsed + cap);
    this.p2Aborted = false;
    let result = null;
    try {
      for (let lim = lo; lim <= hi; lim++) {
        this.p2FoundDepth = -1;
        if (this.p2Rec(cp, ep, sp, 0, lim, -1)) {
          result = this.p2Path.slice(0, this.p2FoundDepth);
          break;
        }
        if (this.p2Aborted) break;
      }
    } finally {
      this.softLimit = savedSoft;
    }
    return result;
  }

  p2Rec(cp, ep, sp, depth, limit, prevFace) {
    if (++this.nodesUsed > this.hardLimit) throw BUDGET_OUT;
    if (this.nodesUsed > this.softLimit) {
      this.p2Aborted = true;
      return false;
    }
    if (cp === 0 && ep === 0 && sp === 0) {
      this.p2FoundDepth = depth;
      return true;
    }
    if (depth === limit) return false;
    const a = PRUN_C[sp * 40320 + cp];
    const b = PRUN_E[sp * 40320 + ep];
    if (depth + (a > b ? a : b) > limit) return false;
    for (let g = 0; g < 10; g++) {
      if (this.p2Aborted) return false;
      const m = G1[g];
      const f = (m / 3) | 0;
      if (f === prevFace) continue;
      if (prevFace >= 0 && OPP[f] === prevFace && f < prevFace) continue;
      this.p2Path[depth] = m;
      if (
        this.p2Rec(
          CP_MOVE[cp * 10 + g],
          EP_MOVE[ep * 10 + g],
          SP_MOVE[sp * 10 + g],
          depth + 1,
          limit,
          f,
        )
      ) {
        return true;
      }
    }
    return false;
  }

  // -- whole cube ----------------------------------------------------------
  // Solve one cube. Returns a move list, or null when nothing was found.
  // The search runs in increasing phase-1 depth; for every phase-1 solution
  // it tries phase 2 with the tightest limit that could still improve the
  // best total so far (22 before any solution exists). Everything is
  // bounded by the fixed per-cube node budget, so the result is a pure
  // function of the input cube.
  solve(facelets) {
    const cube = parseFacelets(facelets);
    if (cube === null) return null;
    if (isSolved(cube)) return [];
    const twist = twistCoord(cube.co);
    const flip = flipCoord(cube.eo);
    const slice = sliceCoord(cube.ep);
    this.nodesUsed = 0;
    this.hardLimit = PER_CUBE_NODES;
    this.softLimit = PER_CUBE_NODES;
    this.best = null;
    this.bestLen = 99;

    const tryP1 = (p1, d) => {
      const g1 = applyMoves(cloneCube(cube), p1);
      const cp = cpRank(g1.cp);
      const ep = epRank(g1.ep);
      const sp = spRank(g1.ep);
      const h2 = Math.max(PRUN_C[sp * 40320 + cp], PRUN_E[sp * 40320 + ep]);
      const lim = this.best === null ? 22 - d : this.bestLen - 1 - d;
      if (h2 > lim) return false;
      const p2 = this.searchP2Direct(cp, ep, sp, lim, PER_P2_CALL_NODES);
      if (p2 !== null) {
        this.best = p1.concat(p2);
        this.bestLen = this.best.length;
      }
      return false;
    };

    try {
      for (let d1 = 0; d1 <= 12 && this.bestLen > 15; d1++) {
        const savedSoft = this.softLimit;
        this.softLimit = Math.min(this.hardLimit, this.nodesUsed + PER_P1_LEVEL_NODES);
        try {
          this.enumP1(twist, flip, slice, d1, MAX_P1_PER_LEVEL, tryP1);
        } finally {
          this.softLimit = savedSoft;
        }
        if (this.p1Aborted && this.best === null) {
          // No solution yet and the level cap was hit: keep going to deeper
          // levels rather than stopping.
        }
      }
    } catch (e) {
      if (e !== BUDGET_OUT) throw e;
    }

    // Emergency fallback: no solution at all yet. Search again with a much
    // larger budget and the proven-maximum depths (phase 1 <= 12, phase 2
    // <= 18), first solution found. This exists only so that a cube is
    // never left unanswered.
    if (this.best === null) {
      this.hardLimit = this.nodesUsed + EMERGENCY_NODES;
      this.softLimit = this.hardLimit;
      try {
        for (let d1 = 0; d1 <= 12 && this.best === null; d1++) {
          this.enumP1(twist, flip, slice, d1, 1000000, (p1, d) => {
            const g1 = applyMoves(cloneCube(cube), p1);
            const cp = cpRank(g1.cp);
            const ep = epRank(g1.ep);
            const sp = spRank(g1.ep);
            const h2 = Math.max(PRUN_C[sp * 40320 + cp], PRUN_E[sp * 40320 + ep]);
            const lim2 = Math.min(18, 30 - d);
            if (h2 > lim2) return false;
            const p2 = this.searchP2(cp, ep, sp, h2, lim2, EMERGENCY_NODES);
            if (p2 !== null) {
              this.best = p1.concat(p2);
              this.bestLen = this.best.length;
              return true;
            }
            return false;
          });
        }
      } catch (e) {
        if (e !== BUDGET_OUT) throw e;
      }
    }

    if (this.best !== null) {
      // Validate before returning: replay the solution on the cube.
      const check = applyMoves(cloneCube(cube), this.best);
      if (!isSolved(check)) return null;
    }
    return this.best;
  }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const solver = new Solver();
  for (let k = 1; k <= 10; k++) {
    const id = 'i' + String(k).padStart(3, '0');
    let text = '';
    try {
      text = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
    } catch {
      text = '';
    }
    let moves = null;
    if (text !== '') {
      try {
        moves = solver.solve(text);
      } catch {
        moves = null;
      }
    }
    // Last resort: write an (empty) answer file so the instance is answered
    // in the stated format even if solving failed outright.
    if (moves === null) moves = [];
    const out = moves.map((m) => MOVE_NAMES[m]).join(' ');
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), out === '' ? '' : out + '\n', 'utf8');
  }
}

// Run main() only when this file is the program being executed, not when it
// is imported (for example by a test harness).
if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) {
  main();
}

export { Solver, MOVE_NAMES, MOVES, BASIC };
export function getTables() {
  ensureTables();
  return {
    TWIST_MOVE, FLIP_MOVE, SLICE_MOVE, SLICE_TO_495, S495_MOVE,
    CP_MOVE, EP_MOVE, SP_MOVE, PRUN_SF, PRUN_ST, PRUN_C, PRUN_E,
  };
}
