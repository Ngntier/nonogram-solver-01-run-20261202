// Exact nonogram solver — own design.
// Strategy: exact line solving (forward/backward placement DP) iterated to a
// fixpoint, then probing (every unknown cell tried both ways; a value that
// contradicts is ruled out, cells both trials agree on are set), then
// deterministic depth-first search with propagation. At a stuck node we
// branch on the placements of the line with the fewest consistent placements:
// all of them when that count is small, otherwise a deterministic sample of
// them drawn with a fixed-seed generator. Work is budgeted in deterministic
// line-solve counts, never by the wall clock, so two runs on the same set
// agree byte for byte.
//
// Input:  /input/<id>/puzzle.txt — "<width> <height>", then one clue line per
//         row (top to bottom) and per column (left to right); an empty clue
//         is "0", lengths separated by single spaces.
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

// Scratch space shared by the line routines. The routines run one at a time
// (never re-entrant), so one workspace is enough and no per-call allocation
// happens on the hot path. Sized for lines far longer than any instance's.
const MAXL = 256;
const MAXK = 128;
const ws = {
  filledBefore: new Int32Array(MAXL + 1),
  emptyBefore: new Int32Array(MAXL + 1),
  fwd: new Uint8Array((MAXK + 1) * (MAXL + 1)),
  bwd: new Uint8Array((MAXK + 1) * (MAXL + 2)),
  cnt: new Float64Array((MAXK + 1) * (MAXL + 1)),
  cntBwd: new Float64Array((MAXK + 1) * (MAXL + 2)),
  canEmpty: new Uint8Array(MAXL),
  fillMark: new Int32Array(MAXL + 1),
  rowBuf: new Int8Array(MAXL),
  colBuf: new Int8Array(MAXL),
  rowOut: new Int8Array(MAXL),
  colOut: new Int8Array(MAXL),
  lineBuf: new Int8Array(MAXL),
  childBuf: new Int8Array(MAXL),
};

function prefixCounts(line: Int8Array): void {
  const L = line.length;
  for (let i = 0; i < L; i++) {
    ws.filledBefore[i + 1] =
      ws.filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    ws.emptyBefore[i + 1] =
      ws.emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
  }
}

/**
 * Exact line solve: given one line's known cells and its clue, fill `out` with
 * every cell all consistent placements agree on. Returns false when no
 * placement fits the known cells (contradiction).
 *
 * Method: two dynamic programs over the blocks. fwd[j][i] says blocks 0..j-1
 * fit inside the first i cells; bwd[j][i] says blocks j..k-1 fit inside cells
 * i..L-1. A cell can be empty when some split (j blocks before it, the rest
 * after) fits; it can be filled when some block placement covers it with a
 * fitting left and right side. A cell forced one way in every placement is
 * written to `out`; a cell free both ways stays UNKNOWN.
 */
function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  prefixCounts(line);
  const filledBefore = ws.filledBefore;
  const emptyBefore = ws.emptyBefore;
  const noFilled = (a: number, b: number): boolean =>
    filledBefore[b]! - filledBefore[a]! === 0;
  const noEmpty = (a: number, b: number): boolean =>
    emptyBefore[b]! - emptyBefore[a]! === 0;

  const W1 = L + 1;
  const fwd = ws.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Shared buffer: fwd[j][0] for j >= 1 is never written by the loop below
  // (no blocks fit in an empty prefix), so clear it — a stale value would
  // invent placements.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = line[i - 1] !== FILLED && fwd[j * W1 + i - 1] === 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else
          ok =
            s >= 1 &&
            line[s - 1] !== FILLED &&
            fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = ws.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // The workspace buffer is shared: bwd[j][L] for j < k is never written by
  // the loop below (no blocks fit in an empty suffix), so clear it here —
  // a stale nonzero value would pretend placements exist past the line end.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else
          ok =
            e < L &&
            line[e] !== FILLED &&
            bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  // Cells that can be empty: a split of the blocks around the cell fits.
  const canEmpty = ws.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Cells that can be filled: some block placement covering the cell fits.
  const fillMark = ws.fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 &&
            line[s - 1] !== FILLED &&
            fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L &&
            line[e] !== FILLED &&
            bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type LineStatus = 'solved' | 'stuck' | 'contradiction';

interface SolveResult {
  status: LineStatus;
  work: number;
}

/**
 * Line solving to a fixpoint on `grid` (changed in place). Only lines flagged
 * dirty are re-solved; a line that gains a cell marks the crossing lines
 * dirty. `budget` caps the number of line solves; hitting it stops with
 * 'stuck'. A grid with no unknown cell left is 'solved' only if every clue
 * still holds (checked by re-solving each full line once).
 */
function lineSolve(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number,
  dirtyRows?: Uint8Array,
  dirtyCols?: Uint8Array,
): SolveResult {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = ws.rowBuf;
  const rowOut = ws.rowOut;
  const colBuf = ws.colBuf;
  const colOut = ws.colOut;
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf.subarray(0, W), rows[y]!, rowOut))
        return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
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
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf.subarray(0, H), cols[x]!, colOut))
        return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++)
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verifyGrid(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/** Whether a fully known grid satisfies every row and column clue. */
function verifyGrid(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: Clue): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const clue: number[] = [];
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        clue.push(run);
        run = 0;
      }
    }
    if (run > 0) clue.push(run);
    if (!same(clue, rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const clue: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        clue.push(run);
        run = 0;
      }
    }
    if (run > 0) clue.push(run);
    if (!same(clue, cols[x]!)) return false;
  }
  return true;
}

/**
 * How many placements of `clue` fit `line`'s known cells. Same recurrence as
 * the forward DP, but counting instead of testing; a float, so huge counts
 * stay finite (relative order is all the search needs).
 */
function countPlacements(line: Int8Array, clue: Clue): number {
  const L = line.length;
  const k = clue.length;
  prefixCounts(line);
  const filledBefore = ws.filledBefore;
  const emptyBefore = ws.emptyBefore;
  const noFilled = (a: number, b: number): boolean =>
    filledBefore[b]! - filledBefore[a]! === 0;
  const noEmpty = (a: number, b: number): boolean =>
    emptyBefore[b]! - emptyBefore[a]! === 0;
  const W1 = L + 1;
  const cnt = ws.cnt;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  // Shared buffer: cnt[j][0] for j >= 1 is never written by the loop below
  // (no blocks fit in an empty prefix), so clear it — a stale value would
  // invent placements.
  for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n += cnt[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += cnt[s]!;
        else if (
          s >= 1 &&
          line[s - 1] !== FILLED &&
          cnt[(j - 1) * W1 + s - 1]! > 0
        )
          n += cnt[(j - 1) * W1 + s - 1]!;
      }
      cnt[j * W1 + i] = n;
    }
  }
  return cnt[k * W1 + L]!;
}

/** Deterministic generator (mulberry32); the seed comes from the puzzle. */
function makeRand(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A small hash of the puzzle's clues, used only to seed the generator. */
function puzzleSeed(puzzle: Puzzle): number {
  let h = 2166136261;
  const mix = (v: number): void => {
    h ^= v & 0xff;
    h = Math.imul(h, 16777619);
  };
  mix(puzzle.width);
  mix(puzzle.height);
  for (const clue of [...puzzle.rows, ...puzzle.cols])
    for (const v of clue) mix(v + 1);
  return h >>> 0;
}

/**
 * One placement of `clue` fitting `line`'s known cells, drawn uniformly at
 * random (by the counting DP run backwards). The caller drives `rand`, so
 * the draw sequence is deterministic for a fixed seed.
 */
function samplePlacement(
  line: Int8Array,
  clue: Clue,
  rand: () => number,
): number[] {
  const L = line.length;
  const k = clue.length;
  prefixCounts(line);
  const filledBefore = ws.filledBefore;
  const emptyBefore = ws.emptyBefore;
  const noFilled = (a: number, b: number): boolean =>
    filledBefore[b]! - filledBefore[a]! === 0;
  const noEmpty = (a: number, b: number): boolean =>
    emptyBefore[b]! - emptyBefore[a]! === 0;
  const W2 = L + 2;
  const bwd = ws.cntBwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Shared buffer: bwd[j][L] for j < k is never written by the loop below,
  // so clear it — a stale nonzero value would invent placements.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let n = 0;
      if (line[i] !== FILLED) n += bwd[j * W2 + i + 1]!;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) n += bwd[k * W2 + e]!;
        else if (e < L && line[e] !== FILLED)
          n += bwd[(j + 1) * W2 + e + 1]!;
      }
      bwd[j * W2 + i] = n;
    }
  }
  const starts: number[] = [];
  let i = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (;;) {
      const skipW = line[i] !== FILLED ? bwd[j * W2 + i + 1]! : 0;
      let placeW = 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) placeW = bwd[k * W2 + e]!;
        else if (e < L && line[e] !== FILLED)
          placeW = bwd[(j + 1) * W2 + e + 1]!;
      }
      const tot = skipW + placeW;
      if (rand() * tot < placeW) {
        starts.push(i);
        i = e + 1;
        break;
      }
      i++;
    }
  }
  return starts;
}

/**
 * Every placement of `clue` fitting `line`'s known cells, as block start
 * positions, up to `limit` placements. Enumerated in increasing start order,
 * so the order is deterministic.
 */
function enumeratePlacements(
  line: Int8Array,
  clue: Clue,
  limit: number,
): number[][] {
  const L = line.length;
  const k = clue.length;
  const out: number[][] = [];
  const starts = new Int32Array(k);
  const place = (j: number, minPos: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = minPos; i < L; i++) if (line[i] === FILLED) return;
      out.push(Array.from(starts));
      return;
    }
    const len = clue[j]!;
    // The blocks after this one need their lengths plus one separator each.
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
    for (let s = minPos; s + len + rest <= L; s++) {
      // Cells between the previous block and this one must not be filled.
      let bad = false;
      for (let i = minPos; i < s; i++) if (line[i] === FILLED) bad = true;
      if (bad) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) bad = true;
      if (bad) continue;
      if (s + len < L && line[s + len] === FILLED) continue;
      starts[j] = s;
      place(j + 1, s + len + 1);
      if (out.length >= limit) return;
    }
  };
  place(0, 0);
  return out;
}

/** Write one placement (block starts) into a line buffer. */
function applyPlacement(
  line: Int8Array,
  clue: Clue,
  starts: number[],
): void {
  line.fill(EMPTY);
  for (let j = 0; j < clue.length; j++) {
    const s = starts[j]!;
    for (let i = 0; i < clue[j]!; i++) line[s + i] = FILLED;
  }
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: number,
): { grid: Int8Array; status: LineStatus; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried filled and empty; a value that contradicts is ruled out (the other
 * set, adopting the whole surviving trial grid), the cells both trials agree
 * on are set, and it goes on until a full pass moves nothing. `budget` caps
 * the line solves spent; `maxTrials` caps the cell trials, so a huge grid
 * cannot eat the whole wall on probing alone.
 */
function probe(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number,
  maxTrials: number,
): SolveResult {
  let work = 0;
  let trials = 0;
  let r = lineSolve(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work >= budget) return { status: r.status, work };
  for (let moved = true; moved && work < budget && trials < maxTrials; ) {
    moved = false;
    for (
      let cell = 0;
      cell < grid.length && work < budget && trials < maxTrials;
      cell++
    ) {
      if (grid[cell] !== UNKNOWN) continue;
      trials++;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction')
        return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (
            grid[i] === UNKNOWN &&
            a.grid[i] !== UNKNOWN &&
            a.grid[i] === b.grid[i]
          ) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

interface SearchState {
  work: number;
  budget: number;
  exhausted: boolean;
  rand: () => number;
}

/**
 * Depth-first search with propagation. At each node the grid is line-solved
 * to a fixpoint; when stuck, the line (row or column) with the fewest
 * consistent placements is branched on — every placement in turn when that
 * count is small, otherwise a deterministic sample of placements. `budget`
 * caps line solves deterministically; hitting it unwinds with `exhausted`
 * set so the caller falls back to the partial grid.
 */
function search(puzzle: Puzzle, grid: Int8Array, state: SearchState): boolean {
  if (state.work >= state.budget) {
    state.exhausted = true;
    return false;
  }
  const r = lineSolve(puzzle, grid, state.budget - state.work);
  state.work += r.work;
  if (r.status === 'solved') return true;
  if (r.status === 'contradiction' || state.work >= state.budget) {
    if (state.work >= state.budget) state.exhausted = true;
    return false;
  }

  const { width: W, height: H } = puzzle;
  // Branch line: among the lines with the fewest unknown cells (at most
  // three of them — counting placements for every line at every node costs
  // more than the branching it saves), take the one with the fewest
  // consistent placements. Fewest unknowns is a cheap proxy for most
  // constrained, and the placement count decides among the candidates.
  const line = ws.lineBuf;
  const cand: { isRow: boolean; index: number; unknown: number }[] = [];
  const consider = (isRow: boolean, index: number, unknown: number): void => {
    if (unknown === 0) return;
    cand.push({ isRow, index, unknown });
    cand.sort((a, b) => a.unknown - b.unknown);
    if (cand.length > 3) cand.length = 3;
  };
  for (let y = 0; y < H; y++) {
    let unknown = 0;
    for (let x = 0; x < W; x++) {
      line[x] = grid[y * W + x]!;
      if (line[x] === UNKNOWN) unknown++;
    }
    consider(true, y, unknown);
  }
  for (let x = 0; x < W; x++) {
    let unknown = 0;
    for (let y = 0; y < H; y++) {
      line[y] = grid[y * W + x]!;
      if (line[y] === UNKNOWN) unknown++;
    }
    consider(false, x, unknown);
  }
  let bestIsRow = true;
  let bestIndex = -1;
  let bestCount = Infinity;
  for (const c of cand) {
    const len = c.isRow ? W : H;
    const buf = new Int8Array(len);
    if (c.isRow)
      for (let x = 0; x < W; x++) buf[x] = grid[c.index * W + x]!;
    else
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + c.index]!;
    const n = countPlacements(
      buf,
      c.isRow ? puzzle.rows[c.index]! : puzzle.cols[c.index]!,
    );
    if (n < bestCount) {
      bestIsRow = c.isRow;
      bestIndex = c.index;
      bestCount = n;
    }
  }
  if (bestIndex < 0) return false;

  const clue = bestIsRow
    ? puzzle.rows[bestIndex]!
    : puzzle.cols[bestIndex]!;
  const lineLen = bestIsRow ? W : H;
  // Fresh copy of the chosen line: the workspace buffer is shared, and the
  // recursive calls below reuse it.
  const lineCopy = new Int8Array(lineLen);
  if (bestIsRow)
    for (let x = 0; x < W; x++) lineCopy[x] = grid[bestIndex * W + x]!;
  else
    for (let y = 0; y < H; y++) lineCopy[y] = grid[y * W + bestIndex]!;

  // The placements to try, in order: every one when few, else a sample.
  let placements: number[][];
  if (bestCount <= 256) {
    placements = enumeratePlacements(lineCopy, clue, 256);
  } else {
    const wanted = 16;
    const seen = new Set<string>();
    placements = [];
    for (let attempt = 0; attempt < wanted * 4 && placements.length < wanted; attempt++) {
      const starts = samplePlacement(lineCopy, clue, state.rand);
      const key = starts.join(',');
      if (seen.has(key)) continue;
      seen.add(key);
      placements.push(starts);
    }
    if (placements.length === 0) return false;
  }

  const child = ws.childBuf;
  for (const starts of placements) {
    if (state.exhausted || state.work >= state.budget) {
      state.exhausted = true;
      return false;
    }
    const g = grid.slice();
    if (bestIsRow) {
      for (let x = 0; x < W; x++) child[x] = g[bestIndex * W + x]!;
      applyPlacement(child.subarray(0, W), clue, starts);
      for (let x = 0; x < W; x++) g[bestIndex * W + x] = child[x]!;
    } else {
      for (let y = 0; y < H; y++) child[y] = g[y * W + bestIndex]!;
      applyPlacement(child.subarray(0, H), clue, starts);
      for (let y = 0; y < H; y++) g[y * W + bestIndex] = child[y]!;
    }
    if (search(puzzle, g, state)) {
      grid.set(g);
      return true;
    }
    if (state.exhausted) return false;
  }
  return false;
}

/**
 * Solve one puzzle: line solving, then probing, then search. The work budget
 * scales with the puzzle's size; `globalLeft` caps the whole set's work.
 * Returns whether a full solution was found.
 */
function solvePuzzle(
  puzzle: Puzzle,
  workBudget: number,
  globalLeft: () => number,
): { grid: Int8Array; solved: boolean; work: number } {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const budget = Math.min(workBudget, globalLeft());
  const first = lineSolve(puzzle, grid, budget);
  if (first.status === 'solved')
    return { grid, solved: true, work: first.work };
  if (first.status === 'contradiction')
    return { grid, solved: false, work: first.work };
  let work = first.work;
  // Probing cracks the puzzles line solving alone leaves stuck but close to
  // determined; cap its trials so a huge grid cannot eat the wall on it.
  const cells = puzzle.width * puzzle.height;
  const probeBudget = Math.min(budget - work, cells <= 2500 ? 200000 : 30000);
  const maxTrials = cells <= 2500 ? 100000 : 1500;
  const pr = probe(puzzle, grid, probeBudget, maxTrials);
  work += pr.work;
  if (pr.status === 'solved') return { grid, solved: true, work };
  if (pr.status === 'contradiction') return { grid, solved: false, work };
  const state: SearchState = {
    work,
    budget: Math.min(budget, globalLeft()),
    exhausted: false,
    rand: makeRand(puzzleSeed(puzzle)),
  };
  const solved = search(puzzle, grid, state);
  return { grid, solved, work: state.work };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++)
      s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Smallest puzzles first, so every instance gets an answer even if a big one
// eats its budget; the work budget per puzzle scales with its cell count,
// and a global cap keeps the whole set far inside the 60 s wall.
const ids = readdirSync(I).sort();
const jobs: { id: string; puzzle: Puzzle }[] = [];
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  jobs.push({ id, puzzle: parsePuzzle(text) });
}
jobs.sort((a, b) => {
  const sa = a.puzzle.width * a.puzzle.height;
  const sb = b.puzzle.width * b.puzzle.height;
  return sa - sb || (a.id < b.id ? -1 : 1);
});
let globalWork = 0;
const GLOBAL_BUDGET = 700000;
for (const { id, puzzle } of jobs) {
  const cells = puzzle.width * puzzle.height;
  // Big puzzles are effectively unsolvable by exact search (the kit's own
  // reference search fails them at 2M work), so they get a modest budget:
  // enough for a real attempt, not enough to eat the 60 s wall. Small and
  // medium puzzles get headroom above what they need.
  const workBudget =
    cells <= 1000 ? 60000 : cells <= 2500 ? 400000 : 120000;
  const { grid, work } = solvePuzzle(puzzle, workBudget, () =>
    Math.max(0, GLOBAL_BUDGET - globalWork),
  );
  globalWork += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
