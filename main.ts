// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
// Plain JavaScript in a .ts file (Node 22 type-stripping runs it as-is). Node built-ins only.
// Deterministic: no clock, no randomness, fixed iteration orders, budgets counted in work (line solves).
// Method: exact DP line solving to a fixed point, full cell probing at the root, then
// depth-first search that branches on the placements of the most constrained undecided
// line (fewest placements, capped, with single-cell fallback). Every instance always
// gets a well-formed solution.txt written.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle I/O

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

function countKnown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Reusable scratch workspace for the DP line routines (allocated once per puzzle,
// sized for its longest line and longest clue). Reuse avoids GC churn in the
// hot loops (probing trials and DFS nodes call the line routines millions of times).

function makeWorkspace(maxL, maxK) {
  return {
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    cnt: new Float64Array((maxK + 1) * (maxL + 1)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
  };
}

function prefixSums(ws, line, L) {
  for (let i = 0; i < L; i++) {
    ws.emptyBefore[i + 1] = ws.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    ws.filledBefore[i + 1] = ws.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
}

// Forward DP table in ws.fwd: fwd[j * W1 + i] = blocks 0..j-1 fit in [0, i).
// The region is zeroed first: the workspace is reused across calls, and entries
// the loops do not write (fwd[j][0] for j >= 1) must read 0, not a stale value.
function forwardDP(ws, line, clue, L, k) {
  const W1 = L + 1;
  const { emptyBefore, filledBefore, fwd } = ws;
  fwd.fill(0, 0, (k + 1) * W1);
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  return fwd[k * W1 + L] === 1;
}

// Backward DP table in ws.bwd: bwd[j * W2 + i] = blocks j..k-1 fit in [i, L).
// Zeroed first for the same reason as forwardDP (bwd[j][L] for j < k is read
// but never written by the loops below).
function backwardDP(ws, line, clue, L, k) {
  const W2 = L + 2;
  const { filledBefore, bwd } = ws;
  bwd.fill(0, 0, (k + 1) * W2);
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && ws.emptyBefore[e] - ws.emptyBefore[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
}

// Exact line solver: writes the cells every consistent placement agrees on into
// out; returns false when no placement fits the line's known cells.
function solveLine(ws, line, clue, out) {
  const L = line.length;
  const k = clue.length;
  prefixSums(ws, line, L);
  if (!forwardDP(ws, line, clue, L, k)) return false;
  backwardDP(ws, line, clue, L, k);
  const W1 = L + 1;
  const W2 = L + 2;
  const { fwd, bwd, canEmpty, fillMark, emptyBefore } = ws;
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the consistent placements of a line (capped at CAP).
function countPlacements(ws, line, clue, CAP) {
  const L = line.length;
  const k = clue.length;
  prefixSums(ws, line, L);
  const W1 = L + 1;
  const { emptyBefore, filledBefore, cnt } = ws;
  cnt.fill(0, 0, (k + 1) * W1);
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n += cnt[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[(j - 1) * W1 + s - 1];
      }
      cnt[j * W1 + i] = n > CAP ? CAP + 1 : n;
    }
  }
  const total = cnt[k * W1 + L];
  return total > CAP ? CAP + 1 : total;
}

// Enumerate the consistent placements of a line (each: block start positions).
// Returns null when more than CAP placements exist.
function enumPlacements(ws, line, clue, CAP) {
  const L = line.length;
  const k = clue.length;
  prefixSums(ws, line, L);
  if (!forwardDP(ws, line, clue, L, k)) return [];
  backwardDP(ws, line, clue, L, k);
  const W1 = L + 1;
  const W2 = L + 2;
  const { fwd, bwd, emptyBefore } = ws;
  const out = [];
  const starts = new Int32Array(k);
  const walk = (j, pos) => {
    if (out.length > CAP) return;
    if (j === k) { out.push(Array.from(starts)); return; }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      starts[j] = s;
      walk(j + 1, e + 1);
      if (out.length > CAP) return;
    }
  };
  walk(0, 0);
  return out.length > CAP ? null : out;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, with dirty-line tracking.
// ctx: {puzzle, ws, work, budget}. Returns 'solved' | 'stuck' | 'contradiction' | 'out'.

function lineSolve(ctx, grid, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = ctx.puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return 'out';
      if (!solveLine(ctx.ws, rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return 'out';
      if (!solveLine(ctx.ws, colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(ctx.puzzle, grid) ? 'solved' : 'contradiction';
}

// Line solving with one cell set, on a copy, with dirty lines seeded from the cell.
function trialSolve(ctx, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = ctx.puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  return { grid: g, status: lineSolve(ctx, g, dr, dc) };
}

// ---------------------------------------------------------------------------
// Probing: every unknown cell tried both ways; a value that contradicts is ruled
// out, cells both trials agree on are set. Repeats until a full pass moves
// nothing. Bounded by probeBudget work units (separate from the puzzle budget).

function probe(ctx, grid, probeBudget) {
  const startWork = ctx.work;
  let status = lineSolve(ctx, grid, null, null);
  if (status !== 'stuck') return status;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.work - startWork > probeBudget) return 'out';
      const a = trialSolve(ctx, grid, cell, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trialSolve(ctx, grid, cell, EMPTY);
      if (ctx.work - startWork > probeBudget) return 'out';
      if (a.status === 'solved' && b.status === 'contradiction') { grid.set(a.grid); return 'solved'; }
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const r = lineSolve(ctx, grid, null, null);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Search: propagate, then branch on the placements of the most constrained
// undecided line (fewest placements, capped); a line with too many placements
// falls back to branching on one of its cells. No probing inside the search:
// probing runs once at the root (see solvePuzzle); re-probing at every node
// is what blew the budget on large puzzles.

const PLACEMENT_CAP = 64;

// The line to branch on: the undecided line with the fewest unknown cells
// (cheap to find), with its placement count attached (counted for that line
// only). A line with 2..PLACEMENT_CAP placements branches on placements;
// any other count means "too many" and the caller falls back to one cell.
function bestBranchLine(ctx, grid) {
  const { width: W, height: H, rows, cols } = ctx.puzzle;
  let best = null;
  let bestUnknown = Infinity;
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown > 0 && unknown < bestUnknown) {
      bestUnknown = unknown;
      best = { isRow: true, index: y };
    }
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
    if (unknown > 0 && unknown < bestUnknown) {
      bestUnknown = unknown;
      best = { isRow: false, index: x };
    }
  }
  if (!best) return null;
  const clue = best.isRow ? rows[best.index] : cols[best.index];
  const L = best.isRow ? W : H;
  const line = new Int8Array(L);
  if (best.isRow) for (let x = 0; x < W; x++) line[x] = grid[best.index * W + x];
  else for (let y = 0; y < H; y++) line[y] = grid[y * W + best.index];
  best.count = countPlacements(ctx.ws, line, clue, PLACEMENT_CAP);
  best.line = line;
  return best;
}

function applyPlacement(grid, W, H, isRow, index, clue, starts) {
  if (isRow) {
    for (let x = 0; x < W; x++) grid[index * W + x] = EMPTY;
    for (let j = 0; j < clue.length; j++) {
      for (let t = 0; t < clue[j]; t++) grid[index * W + starts[j] + t] = FILLED;
    }
  } else {
    for (let y = 0; y < H; y++) grid[y * W + index] = EMPTY;
    for (let j = 0; j < clue.length; j++) {
      for (let t = 0; t < clue[j]; t++) grid[(starts[j] + t) * W + index] = FILLED;
    }
  }
}

function search(ctx, grid, dirtyRows, dirtyCols) {
  if (ctx.work > ctx.budget) return 'out';
  const status = lineSolve(ctx, grid, dirtyRows, dirtyCols);
  if (status === 'solved') return 'solved';
  if (status !== 'stuck') return status;
  const branch = bestBranchLine(ctx, grid);
  if (branch && branch.count > 1 && branch.count <= PLACEMENT_CAP) {
    const { width: W, height: H, rows, cols } = ctx.puzzle;
    const clue = branch.isRow ? rows[branch.index] : cols[branch.index];
    const placements = enumPlacements(ctx.ws, branch.line, clue, PLACEMENT_CAP);
    if (placements !== null && placements.length > 1) {
      for (const starts of placements) {
        const g = grid.slice();
        applyPlacement(g, W, H, branch.isRow, branch.index, clue, starts);
        // Seed the dirty lines from the placed line only: the placed line is fully
        // set, so only the crossing lines need re-solving.
        const dr = branch.isRow ? new Uint8Array(H) : new Uint8Array(H).fill(1);
        const dc = branch.isRow ? new Uint8Array(W).fill(1) : new Uint8Array(W);
        const r = search(ctx, g, dr, dc);
        if (r === 'solved') { grid.set(g); return 'solved'; }
        if (r === 'out') return 'out';
        if (ctx.work > ctx.budget) return 'out';
      }
      return 'contradiction';
    }
  }
  // Fallback (also used when every undecided line has too many placements):
  // branch on the first unknown cell of the line with the fewest unknown cells.
  const cell = branchCell(ctx, grid);
  if (cell < 0) return 'stuck';
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const r = search(ctx, g, null, null);
    if (r === 'solved') { grid.set(g); return 'solved'; }
    if (r === 'out') return 'out';
    if (ctx.work > ctx.budget) return 'out';
  }
  return 'contradiction';
}

// The unknown cell to branch on: the first unknown cell of the line (row or
// column) with the fewest unknown cells.
function branchCell(ctx, grid) {
  const { width: W, height: H } = ctx.puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * W + x;
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * W + x;
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver.

function solvePuzzle(puzzle, budget, probeBudget) {
  const maxL = Math.max(puzzle.width, puzzle.height);
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
  const ctx = { puzzle, ws: makeWorkspace(maxL, maxK), work: 0, budget };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const dbg = process.env.NG_DEBUG ? (stage, status) => console.error(JSON.stringify({ stage, status, work: ctx.work, known: countKnown(grid) })) : null;
  let status = lineSolve(ctx, grid, null, null);
  if (dbg) dbg('line', status);
  let best = grid.slice();
  let bestKnown = countKnown(grid);
  if (status === 'solved') return { grid, solved: true, work: ctx.work };
  if (status === 'stuck') {
    status = probe(ctx, grid, probeBudget);
    if (dbg) dbg('probe', status);
    if (countKnown(grid) > bestKnown) { best = grid.slice(); bestKnown = countKnown(grid); }
    if (status === 'solved') return { grid, solved: true, work: ctx.work };
  }
  if (status === 'stuck' || status === 'out') {
    const g = grid.slice();
    const r = search(ctx, g, null, null);
    if (dbg) dbg('search', r);
    if (r === 'solved') return { grid: g, solved: true, work: ctx.work };
    if (countKnown(g) > bestKnown) { best = g.slice(); bestKnown = countKnown(g); }
  }
  return { grid: best, solved: false, work: ctx.work };
}

// Work budgets (line solves), counted, never the clock. Probe gets its own
// sub-budget per puzzle; the search shares the puzzle budget. Calibrated from
// measured throughput (~45k line solves/sec here): the whole 10-puzzle set
// must stay well inside the 60 s wall, so the four large puzzles get a small
// budget each — they do not solve by brute force at any budget we can afford
// (see NOTES.md), and a runaway puzzle must never starve the rest of the set.
function puzzleBudget(puzzle) {
  const n = puzzle.width * puzzle.height;
  if (n <= 900) return { budget: 400000, probe: 100000 };
  if (n <= 2500) return { budget: 1500000, probe: 400000 };
  return { budget: 200000, probe: 100000 };
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Belief-propagation solver for large puzzles (cells > 2500).
// Line solving + DFS cannot crack the 60-70 puzzles: a single cell assignment
// propagates ~1 cell and the most constrained line has 75k-735k placements.
// Iterated loopy BP (row/column factor messages, weighted placement-counting
// DP in log space) gives sharp per-cell beliefs; greedy decimation (fix the
// 3 most confident cells, re-propagate, re-run BP a few sweeps) solves 3 of
// the 4 large practice puzzles. Chronological backtracking was tried and
// thrashes (errors are detected ~500 decisions late), so this is greedy:
// on contradiction it returns the most-known grid seen (well-formed, 0 pts).
// All budgets are counted work (steps/sweeps); no clock is read.

const NEG_INF = -Infinity;
function logaddexp(a, b) {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  if (a - b > 30) return a;
  if (b - a > 30) return b;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// One line factor: given incoming P(filled) per cell (from the perpendicular
// factor), return the factor->cell message P(filled) per cell (own incoming
// weight divided out). Log-space forward/backward counting DP; marginals
// accumulated in linear space via a difference array (1 exp per placement).
function weightedLineOut(line, clue, wIn, out, scr) {
  const L = line.length, k = clue.length;
  const { elw0, elw1, pe0, pe1, ne0, ne1, lF, lB, diff } = scr;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i < L; i++) {
    const w = Math.min(0.999999, Math.max(0.000001, wIn[i]));
    elw0[i] = line[i] === FILLED ? NEG_INF : Math.log(1 - w);
    elw1[i] = line[i] === EMPTY ? NEG_INF : Math.log(w);
  }
  pe0[0] = 0; pe1[0] = 0; ne0[0] = 0; ne1[0] = 0;
  for (let i = 0; i < L; i++) {
    pe0[i + 1] = pe0[i] + (elw0[i] === NEG_INF ? 0 : elw0[i]);
    pe1[i + 1] = pe1[i] + (elw1[i] === NEG_INF ? 0 : elw1[i]);
    ne0[i + 1] = ne0[i] + (elw0[i] === NEG_INF ? 1 : 0);
    ne1[i + 1] = ne1[i] + (elw1[i] === NEG_INF ? 1 : 0);
  }
  const span0 = (a, b) => (ne0[b] - ne0[a] > 0 ? NEG_INF : pe0[b] - pe0[a]);
  const span1 = (a, b) => (ne1[b] - ne1[a] > 0 ? NEG_INF : pe1[b] - pe1[a]);
  for (let i = 0; i <= L; i++) lF[i] = span0(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W1, prev = (j - 1) * W1;
    lF[row] = NEG_INF;
    for (let i = 1; i <= L; i++) {
      let v = lF[row + i - 1] + elw0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bw = span1(s, i);
        if (bw !== NEG_INF) {
          if (j === 1) v = logaddexp(v, lF[s] + bw);
          else if (s >= 1) v = logaddexp(v, lF[prev + s - 1] + elw0[s - 1] + bw);
        }
      }
      lF[row + i] = v;
    }
  }
  for (let i = 0; i <= L; i++) lB[k * W2 + i] = span0(i, L);
  // Boundary: blocks j..k-1 in the empty suffix [L,L) is impossible for j<k.
  for (let j = 0; j < k; j++) lB[j * W2 + L] = NEG_INF;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = lB[j * W2 + i + 1] + elw0[i];
      const e = i + len;
      if (e <= L) {
        const bw = span1(i, e);
        if (bw !== NEG_INF) {
          if (j === k - 1) v = logaddexp(v, lB[k * W2 + e] + bw);
          else if (e < L) v = logaddexp(v, lB[(j + 1) * W2 + e + 1] + elw0[e] + bw);
        }
      }
      lB[j * W2 + i] = v;
    }
  }
  const logTotal = lF[k * W1 + L];
  for (let c = 0; c < L; c++) out[c] = line[c] === FILLED ? 1 : line[c] === EMPTY ? 0 : 0;
  for (let c = 0; c <= L; c++) diff[c] = 0;
  if (logTotal !== NEG_INF) {
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        const bw = span1(s, e);
        if (bw === NEG_INF) continue;
        const before = j === 0 ? lF[s] : (s >= 1 ? lF[j * W1 + s - 1] + elw0[s - 1] : NEG_INF);
        if (before === NEG_INF) continue;
        const after = j === k - 1 ? lB[k * W2 + e] : (e < L ? lB[(j + 1) * W2 + e + 1] + elw0[e] : NEG_INF);
        if (after === NEG_INF) continue;
        const t = before + bw + after - logTotal;
        if (t < -40) continue;
        const w = Math.exp(t);
        diff[s] += w;
        diff[e] -= w;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      if (line[c] !== UNKNOWN) continue;
      const p1 = run;
      if (p1 <= 0) { out[c] = 0; continue; }
      if (p1 >= 1) { out[c] = 1; continue; }
      const w = Math.min(0.999999, Math.max(0.000001, wIn[c]));
      const l1 = Math.log(p1) - Math.log(w);
      const l0 = Math.log(1 - p1) - Math.log(1 - w);
      out[c] = 1 / (1 + Math.exp(l0 - l1));
    }
  }
  return out;
}

function makeBPScratch(maxL, maxK) {
  return {
    elw0: new Float64Array(maxL), elw1: new Float64Array(maxL),
    pe0: new Float64Array(maxL + 1), pe1: new Float64Array(maxL + 1),
    ne0: new Int32Array(maxL + 1), ne1: new Int32Array(maxL + 1),
    lF: new Float64Array((maxK + 1) * (maxL + 1)),
    lB: new Float64Array((maxK + 1) * (maxL + 2)),
    diff: new Float64Array(maxL + 1),
  };
}

// Run `sweeps` BP sweeps (rows then columns, damped). Messages are kept in
// rowMsg/colMsg (Float64Array(W*H) indexed by cell) and warm-started.
function bpSweeps(puzzle, grid, rowMsg, colMsg, scr, sweeps, damp) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W), colBuf = new Int8Array(H);
  const wIn = new Float64Array(Math.max(W, H));
  const out = new Float64Array(Math.max(W, H));
  for (let sw = 0; sw < sweeps; sw++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; wIn[x] = colMsg[y * W + x]; }
      weightedLineOut(rowBuf, rows[y], wIn, out, scr);
      for (let x = 0; x < W; x++) rowMsg[y * W + x] += damp * (out[x] - rowMsg[y * W + x]);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; wIn[y] = rowMsg[y * W + x]; }
      weightedLineOut(colBuf, cols[x], wIn, out, scr);
      for (let y = 0; y < H; y++) colMsg[y * W + x] += damp * (out[y] - colMsg[y * W + x]);
    }
  }
}

// Greedy BP decimation for one large puzzle, parameterised by cfg
// {sweeps0, sweepsStep, batch, damp}. The base cfg {25, 2, 3, 0.5} reproduces
// the shipped v2 behaviour exactly (verified byte-identical on all test sets).
function solveLargeCfg(puzzle, cfg) {
  const { width: W, height: H } = puzzle;
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
  const ws = makeWorkspace(Math.max(W, H), maxK);
  const ctx = { puzzle, ws, work: 0, budget: 1e12 };
  const scr = makeBPScratch(Math.max(W, H), maxK);
  const grid = new Int8Array(W * H);
  let status = lineSolve(ctx, grid, null, null);
  if (status === 'solved') return { grid, solved: true, steps: 0, sweeps: 0 };
  if (status !== 'stuck') return { grid, solved: false, steps: 0, sweeps: 0 };
  const rowMsg = new Float64Array(W * H).fill(0.5);
  const colMsg = new Float64Array(W * H).fill(0.5);
  let sweeps = 0;
  bpSweeps(puzzle, grid, rowMsg, colMsg, scr, cfg.sweeps0, cfg.damp);
  sweeps += cfg.sweeps0;
  let best = grid.slice(), bestKnown = countKnown(grid);
  const STEP_BUDGET = 400;
  for (let step = 0; step < STEP_BUDGET; step++) {
    if (status === 'solved') return { grid, solved: true, steps: step, sweeps };
    if (status !== 'stuck') return { grid: best, solved: false, steps: step, sweeps };
    // Top-`batch` most confident unknown cells, single pass (no full sort).
    // Insertion uses strict >, so ties keep scan order (v2 top-3 semantics).
    const tops = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (grid[idx] !== UNKNOWN) continue;
      const r = Math.min(0.999999, Math.max(0.000001, rowMsg[idx]));
      const cc = Math.min(0.999999, Math.max(0.000001, colMsg[idx]));
      const p = (r * cc) / (r * cc + (1 - r) * (1 - cc));
      const conf = Math.abs(p - 0.5);
      let pos = tops.length;
      for (let i = 0; i < tops.length; i++) if (conf > tops[i].conf) { pos = i; break; }
      if (pos < cfg.batch) {
        tops.splice(pos, 0, { idx, p, conf });
        if (tops.length > cfg.batch) tops.length = cfg.batch;
      }
    }
    if (tops.length === 0) return { grid: best, solved: false, steps: step, sweeps };
    const dr = new Uint8Array(H), dc = new Uint8Array(W);
    for (const cd of tops) {
      grid[cd.idx] = cd.p >= 0.5 ? FILLED : EMPTY;
      dr[(cd.idx / W) | 0] = 1;
      dc[cd.idx % W] = 1;
    }
    status = lineSolve(ctx, grid, dr, dc);
    if (countKnown(grid) > bestKnown) { best = grid.slice(); bestKnown = countKnown(grid); }
    bpSweeps(puzzle, grid, rowMsg, colMsg, scr, cfg.sweepsStep, cfg.damp);
    sweeps += cfg.sweepsStep;
  }
  return { grid: best, solved: false, steps: STEP_BUDGET, sweeps };
}

// ---------------------------------------------------------------------------
// Endgame exact repair (v3): given a COMPLETE grid (no UNKNOWNs) that breaks
// only a few lines, freeze every cell outside the broken rows/columns and run
// the exact placement-branching search over the freed subgrid. Measured on
// the failing larges: solves need <= ~150 line solves, refutations <= ~3k,
// so the counted cap of 30k is generous and bounds the worst case to ~1 s.
// Returns {grid, solved, work}; on failure the seed grid is returned as-is.

function brokenLines(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const br = [], bc = [];
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) br.push(y);
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) bc.push(x);
  }
  return { br, bc, total: br.length + bc.length };
}

function completedGrid(grid) {
  const g = grid.slice();
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) g[i] = EMPTY;
  return g;
}

const REPAIR_MAX_BROKEN = 6;
const REPAIR_WORK_CAP = 30000;

function repairGrid(puzzle, seedComplete) {
  const { width: W, height: H } = puzzle;
  const { br, bc, total } = brokenLines(puzzle, seedComplete);
  if (total === 0) return { grid: seedComplete, solved: true, work: 0 };
  if (total > REPAIR_MAX_BROKEN) return { grid: seedComplete, solved: false, work: 0 };
  const grid = seedComplete.slice();
  const inR = new Uint8Array(H), inC = new Uint8Array(W);
  for (const y of br) inR[y] = 1;
  for (const x of bc) inC[x] = 1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (inR[y] || inC[x]) grid[y * W + x] = UNKNOWN;
  }
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
  const ctx = { puzzle, ws: makeWorkspace(Math.max(W, H), maxK), work: 0, budget: REPAIR_WORK_CAP };
  const r = search(ctx, grid, null, null);
  if (r === 'solved') return { grid, solved: true, work: ctx.work };
  return { grid: seedComplete, solved: false, work: ctx.work };
}

// ---------------------------------------------------------------------------
// Main: solve every instance under /input/<id>/, write /output/<id>/solution.txt.
// Driver: small (<=900 cells) -> DFS; mid (<=2500) -> BP, then bounded DFS
// fallback (BP and DFS are complementary on mids: practice i005 needs DFS,
// fresh-draw-D i005/i006 need BP); large -> BP only (DFS cannot help there).
// A global counted-work guard (estimated ms from sweeps + DFS work, no clock)
// skips the mid DFS fallback once the estimate passes the cap, so the whole
// 10-puzzle run stays well inside the 60 s wall even in the worst case.

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let estMs = 0;
const SWEEP_MS = 4, WORK_MS = 0.022, EST_CAP = 16000;
// v3 stages, all charged to the same counted-work guard (never the clock):
// a repair attempt reserves 700 est-ms (~32k line solves at WORK_MS; measured
// repairs conclude in <= ~3k), an extra BP config reserves 3,300 (~825 sweeps;
// the most any single BP run has used). A stage runs only if its reserve
// still fits under EST_CAP; actual work is charged after it runs.
const REPAIR_RESERVE = 700, CFG_RESERVE = 3300;
const CFG_BASE = { sweeps0: 25, sweepsStep: 2, batch: 3, damp: 0.5 };
const CFG_B = { sweeps0: 25, sweepsStep: 2, batch: 3, damp: 0.35 };
const DBG = process.env.NG_DEBUG ? (o) => console.error(JSON.stringify(o)) : null;

// Try repair on a failed BP/DFS result's completed grid. Returns the repaired
// grid or null. Charges the guard for the work actually used.
function tryRepair(puzzle, partialGrid) {
  if (estMs + REPAIR_RESERVE > EST_CAP) return null;
  const seed = completedGrid(partialGrid);
  if (brokenLines(puzzle, seed).total > REPAIR_MAX_BROKEN) return null;
  const r = repairGrid(puzzle, seed);
  estMs += r.work * WORK_MS;
  return r.solved ? r.grid : null;
}

// The failed-attempt grid to emit: the completed grid with the fewest broken
// lines (ties keep the earlier attempt, so v2's choice wins when tied).
function betterEmit(puzzle, cur, candPartial) {
  const cand = completedGrid(candPartial);
  if (cur === null) return cand;
  return brokenLines(puzzle, cand).total < brokenLines(puzzle, cur).total ? cand : cur;
}

for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const n = puzzle.width * puzzle.height;
  let grid;
  if (n <= 900) {
    const r = solvePuzzle(puzzle, 100000, 25000);
    grid = r.grid;
    estMs += r.work * WORK_MS;
    if (DBG) DBG({ id, method: 'dfs', solved: r.solved, work: r.work });
  } else if (n <= 2500) {
    const b = solveLargeCfg(puzzle, CFG_BASE);
    estMs += b.sweeps * SWEEP_MS;
    if (b.solved) {
      grid = b.grid;
      if (DBG) DBG({ id, method: 'bp', solved: true, steps: b.steps, sweeps: b.sweeps });
    } else {
      const rep = tryRepair(puzzle, b.grid);
      if (rep) {
        grid = rep;
        if (DBG) DBG({ id, method: 'bp+repair', solved: true });
      } else if (estMs + 400000 * WORK_MS <= EST_CAP) {
        const r = solvePuzzle(puzzle, 400000, 100000);
        estMs += r.work * WORK_MS;
        if (r.solved) {
          grid = r.grid;
        } else {
          const rep2 = tryRepair(puzzle, r.grid);
          grid = rep2 ?? betterEmit(puzzle, completedGrid(b.grid), r.grid);
        }
        if (DBG) DBG({ id, method: 'bp+dfs', bpSolved: false, dfsSolved: r.solved, dfsWork: r.work });
      } else {
        grid = b.grid;
        if (DBG) DBG({ id, method: 'bp', bpSolved: false, fallbackSkipped: true });
      }
    }
  } else {
    // Large: base config, then (guard permitting) repair, alternate config
    // B as an extra decimation trajectory, followed by repair. (A third
    // config C was measured and dropped: it never solved or won the emit
    // choice, and cost ~6 s per failing large — draw D hit 46 s with it.)
    let emit = null;
    let solvedGrid = null;
    const attempts = [CFG_BASE, CFG_B];
    for (let ai = 0; ai < attempts.length && !solvedGrid; ai++) {
      if (ai > 0 && estMs + CFG_RESERVE > EST_CAP) break;
      const b = solveLargeCfg(puzzle, attempts[ai]);
      estMs += b.sweeps * SWEEP_MS;
      if (DBG) DBG({ id, method: 'bp', cfg: ai, solved: b.solved, steps: b.steps, sweeps: b.sweeps });
      if (b.solved) { solvedGrid = b.grid; break; }
      emit = betterEmit(puzzle, emit, b.grid);
      const rep = tryRepair(puzzle, b.grid);
      if (rep) { solvedGrid = rep; if (DBG) DBG({ id, method: 'repair', cfg: ai, solved: true }); }
    }
    grid = solvedGrid ?? emit;
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
