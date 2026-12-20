// Exact bitboard solver + opening book for the browser `impossible` tier.
// Mirrors pefforza/agent/search/{bitboard,book,perfect}.py on the 6x7 board.
import geometry from './geometry.json';
import rawBook from './opening-book.json';

const ROWS = geometry.rows;
const COLS = geometry.cols;
const STRIDE = ROWS + 1;
const TOTAL_CELLS = ROWS * COLS;

const ZERO = BigInt(0);
const ONE = BigInt(1);
const TWO = BigInt(2);
const THREE = BigInt(3);
const ROW_MASK = (ONE << BigInt(ROWS)) - ONE;

const COLUMN_MASKS: bigint[] = Array.from(
  { length: COLS },
  (_, c) => ROW_MASK << BigInt(c * STRIDE),
);
const BOTTOM_MASKS: bigint[] = Array.from(
  { length: COLS },
  (_, c) => ONE << BigInt(c * STRIDE),
);
const TOP_MASKS: bigint[] = Array.from(
  { length: COLS },
  (_, c) => ONE << BigInt(ROWS - 1 + c * STRIDE),
);
const BOTTOM_MASK = BOTTOM_MASKS.reduce((a, b) => a | b, ZERO);
const BOARD_MASK = COLUMN_MASKS.reduce((a, b) => a | b, ZERO);
const MOVE_ORDER = [3, 2, 4, 1, 5, 0, 6];

const SHIFTS = [ONE, BigInt(STRIDE), BigInt(STRIDE - 1), BigInt(STRIDE + 1)];
const NON_VERTICAL_SHIFTS = [
  BigInt(STRIDE),
  BigInt(STRIDE - 1),
  BigInt(STRIDE + 1),
];

function popcount(bits: bigint): number {
  let x = bits;
  let count = 0;
  while (x > ZERO) {
    x &= x - ONE;
    count++;
  }
  return count;
}

function mirrorBits(bits: bigint): bigint {
  let out = ZERO;
  for (let c = 0; c < COLS; c++) {
    const colBits = (bits >> BigInt(c * STRIDE)) & ROW_MASK;
    out |= colBits << BigInt((COLS - 1 - c) * STRIDE);
  }
  return out;
}

function computeWinningPositions(bits: bigint, mask: bigint): bigint {
  let r = (bits << ONE) & (bits << TWO) & (bits << THREE);
  for (const shift of NON_VERTICAL_SHIFTS) {
    const s2 = shift * TWO;
    const s3 = shift * THREE;
    let p = (bits << shift) & (bits << s2);
    r |= p & (bits << s3);
    r |= p & (bits >> shift);
    p = (bits >> shift) & (bits >> s2);
    r |= p & (bits << shift);
    r |= p & (bits >> s3);
  }
  return r & (BOARD_MASK ^ mask);
}

export function hasAlignment(bits: bigint): boolean {
  for (const shift of SHIFTS) {
    const pair = bits & (bits >> shift);
    if ((pair & (pair >> (shift * TWO))) !== ZERO) return true;
  }
  return false;
}

export interface BitPosition {
  readonly current: bigint;
  readonly mask: bigint;
  readonly moves: number;
}

export function fromBoard(
  board: readonly number[],
  toMove: number,
): BitPosition {
  let current = ZERO;
  let mask = ZERO;
  let moves = 0;
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const cell = board[r * COLS + c];
      if (cell === geometry.empty) continue;
      const bit = ONE << BigInt(c * STRIDE + (ROWS - 1 - r));
      mask |= bit;
      moves++;
      if (cell === toMove) current |= bit;
    }
  }
  return { current, mask, moves };
}

function positionKey(current: bigint, mask: bigint): bigint {
  return current + mask;
}

function canonicalKeyOf(
  current: bigint,
  mask: bigint,
): { key: bigint; mirrored: boolean } {
  const k = positionKey(current, mask);
  const mk = positionKey(mirrorBits(current), mirrorBits(mask));
  if (mk < k) return { key: mk, mirrored: true };
  return { key: k, mirrored: false };
}

function possibleMovesMask(mask: bigint): bigint {
  return (mask + BOTTOM_MASK) & BOARD_MASK;
}

function winningMovesMask(current: bigint, mask: bigint): bigint {
  return computeWinningPositions(current, mask) & possibleMovesMask(mask);
}

function nonLosingMovesMask(current: bigint, mask: bigint): bigint {
  let possible = possibleMovesMask(mask);
  const opponentWins = computeWinningPositions(current ^ mask, mask);
  const forced = possible & opponentWins;
  if (forced !== ZERO) {
    if ((forced & (forced - ONE)) !== ZERO) return ZERO;
    possible = forced;
  }
  return possible & ~(opponentWins >> ONE);
}

function moveBit(mask: bigint, col: number): bigint {
  return (mask + BOTTOM_MASKS[col]) & COLUMN_MASKS[col];
}

function playCol(pos: BitPosition, col: number): BitPosition {
  const nextMask = pos.mask | moveBit(pos.mask, col);
  return {
    current: pos.current ^ pos.mask,
    mask: nextMask,
    moves: pos.moves + 1,
  };
}

// ---------------------------------------------------------------- Opening book
interface DecodedBook {
  maxPly: number;
  keys: Float64Array;
  moves: Uint8Array;
}

let cachedBook: DecodedBook | null = null;

function getBook(): DecodedBook {
  if (cachedBook !== null) return cachedBook;
  const parts = rawBook.deltas ? rawBook.deltas.split(',') : [];
  const n = parts.length;
  const keys = new Float64Array(n);
  const moves = new Uint8Array(n);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += parseInt(parts[i], 36);
    keys[i] = acc;
    moves[i] = rawBook.moves.charCodeAt(i) - 48;
  }
  cachedBook = { maxPly: rawBook.maxPly, keys, moves };
  return cachedBook;
}

export function lookupBook(pos: BitPosition): number | null {
  const book = getBook();
  if (pos.moves > book.maxPly) return null;
  const { key, mirrored } = canonicalKeyOf(pos.current, pos.mask);
  const target = Number(key);
  let lo = 0;
  let hi = book.keys.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const v = book.keys[mid];
    if (v === target) {
      const move = book.moves[mid];
      return mirrored ? COLS - 1 - move : move;
    }
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return null;
}

// ----------------------------------------------------------- Transposition TT
const BOUND_NONE = 0;
const BOUND_EXACT = 1;
const BOUND_LOWER = 2;
const BOUND_UPPER = 3;
const NO_MOVE = 255;

const STATUS_OK = 0;
const STATUS_NODE_LIMIT = 1;
const STATUS_TIMEOUT = 2;

const ROOT_NODE_ALLOWANCE = 2048;

export interface RootDecision {
  move: number;
  source: 'book' | 'proven' | 'fallback';
  outcome:
    | 'book'
    | 'win_now'
    | 'proven_win'
    | 'proven_draw'
    | 'timeout_draw'
    | 'all_lost'
    | 'fallback';
  nodes: number;
}

export class ExactSolver {
  private readonly indexMask: number;
  private readonly keys: Float64Array;
  private readonly values: Int8Array;
  private readonly bounds: Uint8Array;
  private readonly moves: Uint8Array;
  private nodes = 0;
  private nodeLimit = 0;
  private deadline = 0;
  private status = STATUS_OK;

  constructor(tableSizeBits = 18) {
    const size = 1 << tableSizeBits;
    this.indexMask = size - 1;
    this.keys = new Float64Array(size);
    this.values = new Int8Array(size);
    this.bounds = new Uint8Array(size);
    this.moves = new Uint8Array(size);
    this.moves.fill(NO_MOVE);
  }

  private ttIndex(keyNum: number): number {
    // 32-bit mix matching a uniform hash into [0, size)
    const lo = keyNum >>> 0;
    const hi = Math.floor(keyNum / 4294967296) >>> 0;
    return (lo ^ Math.imul(hi, 2654435761)) & this.indexMask;
  }

  private ttGet(keyNum: number): number {
    const idx = this.ttIndex(keyNum);
    return this.bounds[idx] !== BOUND_NONE && this.keys[idx] === keyNum
      ? idx
      : -1;
  }

  private ttPut(
    keyNum: number,
    value: number,
    bound: number,
    move: number,
  ): void {
    const idx = this.ttIndex(keyNum);
    this.keys[idx] = keyNum;
    this.values[idx] = value;
    this.bounds[idx] = bound;
    this.moves[idx] = move;
  }

  private orderedColumns(
    current: bigint,
    mask: bigint,
    movesMask: bigint,
    ttMove: number,
  ): number[] {
    const cols: number[] = [];
    const scores: number[] = [];
    for (const c of MOVE_ORDER) {
      if ((movesMask & COLUMN_MASKS[c]) !== ZERO) {
        const bit = moveBit(mask, c);
        const spots = popcount(
          computeWinningPositions(current | bit, mask | bit),
        );
        cols.push(c);
        scores.push(spots);
      }
    }
    // Insertion sort (<= 7 elements), stable so ties keep MOVE_ORDER.
    for (let i = 1; i < cols.length; i++) {
      const col = cols[i];
      const sc = scores[i];
      let j = i - 1;
      while (j >= 0 && scores[j] < sc) {
        cols[j + 1] = cols[j];
        scores[j + 1] = scores[j];
        j--;
      }
      cols[j + 1] = col;
      scores[j + 1] = sc;
    }
    if (ttMove !== NO_MOVE) {
      const idx = cols.indexOf(ttMove);
      if (idx > 0) {
        cols.splice(idx, 1);
        cols.unshift(ttMove);
      }
    }
    return cols;
  }

  private negamax(
    current: bigint,
    mask: bigint,
    moves: number,
    alpha: number,
    beta: number,
  ): number {
    this.nodes++;
    if (this.nodeLimit > 0 && this.nodes > this.nodeLimit) {
      this.status = STATUS_NODE_LIMIT;
      return 0;
    }
    if (this.deadline > 0 && (this.nodes & 1023) === 0) {
      if (Date.now() >= this.deadline) {
        this.status = STATUS_TIMEOUT;
        return 0;
      }
    }

    if (winningMovesMask(current, mask) !== ZERO) {
      return Math.floor((TOTAL_CELLS + 1 - moves) / 2);
    }

    const possible = nonLosingMovesMask(current, mask);
    if (possible === ZERO) {
      return -Math.floor((TOTAL_CELLS - moves) / 2);
    }

    if (moves >= TOTAL_CELLS - 2) return 0;

    const alphaIn = alpha;
    const betaIn = beta;

    const minScore = -Math.floor((TOTAL_CELLS - 2 - moves) / 2);
    if (alpha < minScore) {
      alpha = minScore;
      if (alpha >= beta) return alpha;
    }

    const maxScore = Math.floor((TOTAL_CELLS - 1 - moves) / 2);
    if (beta > maxScore) {
      beta = maxScore;
      if (alpha >= beta) return beta;
    }

    const { key, mirrored } = canonicalKeyOf(current, mask);
    const keyNum = Number(key);
    let ttMove = NO_MOVE;
    const slot = this.ttGet(keyNum);
    if (slot !== -1) {
      const value = this.values[slot];
      const bound = this.bounds[slot];
      const storedMove = this.moves[slot];
      if (storedMove !== NO_MOVE) {
        ttMove = mirrored ? COLS - 1 - storedMove : storedMove;
      }
      if (bound === BOUND_EXACT) return value;
      if (bound === BOUND_LOWER) alpha = Math.max(alpha, value);
      else beta = Math.min(beta, value);
      if (alpha >= beta) return value;
    }

    const ordered = this.orderedColumns(current, mask, possible, ttMove);
    let best = -100;
    let bestCol = NO_MOVE;
    const nextCurrent = current ^ mask;
    for (const col of ordered) {
      const nextMask = mask | moveBit(mask, col);
      const score = -this.negamax(nextCurrent, nextMask, moves + 1, -beta, -alpha);
      if (this.status !== STATUS_OK) return 0;
      if (score > best) {
        best = score;
        bestCol = col;
      }
      if (best > alpha) alpha = best;
      if (alpha >= beta) break;
    }

    let bound = BOUND_EXACT;
    if (best <= alphaIn) bound = BOUND_UPPER;
    else if (best >= betaIn) bound = BOUND_LOWER;
    const storedCol =
      bestCol === NO_MOVE ? NO_MOVE : mirrored ? COLS - 1 - bestCol : bestCol;
    this.ttPut(keyNum, best, bound, storedCol);
    return best;
  }

  solveWeak(pos: BitPosition, timeBudgetMs = 0): number | null {
    this.nodes = 0;
    this.nodeLimit = 0;
    this.status = STATUS_OK;
    this.deadline = timeBudgetMs > 0 ? Date.now() + timeBudgetMs : 0;
    if (winningMovesMask(pos.current, pos.mask) !== ZERO) return 1;
    const v = this.negamax(pos.current, pos.mask, pos.moves, -1, 1);
    if (this.status !== STATUS_OK) return null;
    return v > 0 ? 1 : v < 0 ? -1 : 0;
  }

  solveRoot(
    pos: BitPosition,
    timeBudgetMs = 1500,
    useBook = true,
  ): RootDecision {
    if (useBook) {
      const bookMove = lookupBook(pos);
      if (bookMove !== null && (pos.mask & TOP_MASKS[bookMove]) === ZERO) {
        return { move: bookMove, source: 'book', outcome: 'book', nodes: 0 };
      }
    }

    const wins = winningMovesMask(pos.current, pos.mask);
    if (wins !== ZERO) {
      const col = MOVE_ORDER.find((c) => (wins & COLUMN_MASKS[c]) !== ZERO)!;
      return { move: col, source: 'proven', outcome: 'win_now', nodes: 0 };
    }

    const safe = nonLosingMovesMask(pos.current, pos.mask);
    if (safe === ZERO) {
      const legal = MOVE_ORDER.find((c) => (pos.mask & TOP_MASKS[c]) === ZERO);
      return {
        move: legal ?? 0,
        source: 'proven',
        outcome: 'all_lost',
        nodes: 0,
      };
    }

    const { key, mirrored } = canonicalKeyOf(pos.current, pos.mask);
    const slot = this.ttGet(Number(key));
    let hint = NO_MOVE;
    if (slot !== -1 && this.moves[slot] !== NO_MOVE) {
      hint = mirrored ? COLS - 1 - this.moves[slot] : this.moves[slot];
    }
    const ordered = this.orderedColumns(pos.current, pos.mask, safe, hint);

    this.nodes = 0;
    this.deadline = Date.now() + timeBudgetMs;
    const provenDraws = new Set<number>();
    const provenLosing = new Set<number>();
    let unresolved = [...ordered];
    let timedOut = false;
    let allowance = ROOT_NODE_ALLOWANCE;

    while (unresolved.length > 0 && !timedOut) {
      const roundCols = unresolved;
      for (const col of roundCols) {
        this.status = STATUS_OK;
        this.nodeLimit = this.nodes + allowance;
        const child = playCol(pos, col);
        const value = this.negamax(
          child.current,
          child.mask,
          child.moves,
          -1,
          1,
        );
        this.nodeLimit = 0;
        if (this.status === STATUS_NODE_LIMIT) continue;
        if (this.status === STATUS_TIMEOUT) {
          timedOut = true;
          break;
        }
        unresolved = unresolved.filter((c) => c !== col);
        const outcome = value > 0 ? 1 : value < 0 ? -1 : 0;
        if (outcome < 0) {
          return {
            move: col,
            source: 'proven',
            outcome: 'proven_win',
            nodes: this.nodes,
          };
        }
        if (outcome === 0) provenDraws.add(col);
        else provenLosing.add(col);
      }
      allowance *= 4;
    }

    if (provenDraws.size > 0) {
      const draw = ordered.find((c) => provenDraws.has(c))!;
      return timedOut
        ? {
            move: draw,
            source: 'fallback',
            outcome: 'timeout_draw',
            nodes: this.nodes,
          }
        : {
            move: draw,
            source: 'proven',
            outcome: 'proven_draw',
            nodes: this.nodes,
          };
    }
    if (!timedOut) {
      return {
        move: ordered[0],
        source: 'proven',
        outcome: 'all_lost',
        nodes: this.nodes,
      };
    }
    const survivor = ordered.find((c) => !provenLosing.has(c)) ?? ordered[0];
    return {
      move: survivor,
      source: 'fallback',
      outcome: 'fallback',
      nodes: this.nodes,
    };
  }
}

let sharedSolver: ExactSolver | null = null;

export function chooseImpossibleMove(
  board: readonly number[],
  timeBudgetMs = 1500,
): number | null {
  const pos = fromBoard(board, geometry.ai);
  if (
    hasAlignment(pos.current) ||
    hasAlignment(pos.current ^ pos.mask) ||
    pos.moves >= TOTAL_CELLS
  ) {
    return null;
  }
  if (sharedSolver === null) sharedSolver = new ExactSolver(18);
  return sharedSolver.solveRoot(pos, timeBudgetMs, true).move;
}
