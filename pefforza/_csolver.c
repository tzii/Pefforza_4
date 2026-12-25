/*
 * pefforza._csolver - the exact solver's search core in C.
 *
 * A line-for-line port of PerfectSolver._negamax and its transposition table
 * (pefforza/agent/search/perfect.py): the same bitboard layout (7 bits per
 * column, 6 cells plus a sentinel), the same pruning rules, the same move
 * ordering and the same table indexing and replacement. Given the same
 * table size it visits exactly the nodes the Python search visits and
 * returns exactly its values, which tests/test_csolver.py checks. The root
 * logic (interleaved proofs, null-window narrowing, fallbacks) stays in
 * Python and calls Solver.negamax.
 *
 * The search releases the GIL, so a GUI or camera thread keeps running
 * while it thinks. One Solver must not be searched from two threads at once
 * (it raises RuntimeError rather than corrupting its table).
 *
 * Copyright (C) Pefforza contributors. AGPL-3.0-or-later.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#define ROWS 6
#define COLS 7
#define STRIDE (ROWS + 1)
#define TOTAL_CELLS (ROWS * COLS)

#define COLUMN_MASK(c) ((((uint64_t)1 << ROWS) - 1) << ((c) * STRIDE))
#define BOTTOM_BIT(c) ((uint64_t)1 << ((c) * STRIDE))

/* Bounds, as in perfect.py's _BOUND_TO_CODE. */
#define BOUND_EXACT 0
#define BOUND_LOWER 1
#define BOUND_UPPER 2
#define NO_MOVE 7

/* Search status returned to Python. */
#define SEARCH_OK 0
#define SEARCH_NODE_LIMIT 1
#define SEARCH_TIMEOUT 2

/* The deadline is checked every DEADLINE_STRIDE nodes (a power of two). */
#define DEADLINE_STRIDE 1024

static const int MOVE_ORDER[COLS] = {3, 2, 4, 1, 5, 0, 6};

static uint64_t BOTTOM_MASK;
static uint64_t BOARD_MASK;

static void
init_masks(void)
{
    BOTTOM_MASK = 0;
    BOARD_MASK = 0;
    for (int c = 0; c < COLS; c++) {
        BOTTOM_MASK |= BOTTOM_BIT(c);
        BOARD_MASK |= COLUMN_MASK(c);
    }
}

static inline int
popcount64(uint64_t x)
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    return (int)__popcnt64(x);
#else
    int n = 0;
    while (x) {
        x &= x - 1;
        n++;
    }
    return n;
#endif
}

/* bitboard.compute_winning_positions: empty cells completing a four of bits. */
static inline uint64_t
winning_positions(uint64_t bits, uint64_t mask)
{
    uint64_t r = (bits << 1) & (bits << 2) & (bits << 3);
    static const int shifts[3] = {STRIDE, STRIDE - 1, STRIDE + 1};
    for (int i = 0; i < 3; i++) {
        int s = shifts[i];
        uint64_t p = (bits << s) & (bits << (2 * s));
        r |= p & (bits << (3 * s));
        r |= p & (bits >> s);
        p = (bits >> s) & (bits >> (2 * s));
        r |= p & (bits << s);
        r |= p & (bits >> (3 * s));
    }
    return r & (BOARD_MASK ^ mask);
}

static inline uint64_t
mirror_bits(uint64_t bits)
{
    const uint64_t column_local = ((uint64_t)1 << ROWS) - 1;
    uint64_t out = 0;
    for (int c = 0; c < COLS; c++) {
        out |= ((bits >> (c * STRIDE)) & column_local) << ((COLS - 1 - c) * STRIDE);
    }
    return out;
}

/* ------------------------------------------------------------- the clock */

static double
monotonic_seconds(void)
{
#if defined(_WIN32)
    static LARGE_INTEGER frequency = {0};
    LARGE_INTEGER now;
    if (frequency.QuadPart == 0) {
        QueryPerformanceFrequency(&frequency);
    }
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

/* ------------------------------------------------------------ the solver */

typedef struct {
    PyObject_HEAD
    uint64_t *keys;      /* UINT64_MAX marks an empty slot */
    uint16_t *entries;   /* ((value + 32) << 5) | (bound << 3) | move */
    uint64_t index_mask;
    int size_bits;
    int busy;
    /* Per-search state. */
    uint64_t nodes;
    uint64_t node_limit; /* 0: none */
    double deadline;     /* < 0: none */
    int status;
} SolverObject;

static void
table_clear(SolverObject *self)
{
    size_t size = (size_t)self->index_mask + 1;
    memset(self->keys, 0xff, size * sizeof(uint64_t));
    memset(self->entries, 0, size * sizeof(uint16_t));
}

/* _TranspositionTable._index: the top size_bits bits of key * 2^64/phi. The
 * low bits of a key hold only the leftmost columns, so using them directly
 * maps every position that differs elsewhere to the same slot. */
static inline uint64_t
table_index(const SolverObject *self, uint64_t key)
{
    return (key * UINT64_C(0x9E3779B97F4A7C15)) >> (64 - self->size_bits);
}

static inline void
table_put(SolverObject *self, uint64_t key, int value, int bound, int move)
{
    uint64_t index = table_index(self, key);
    self->keys[index] = key;
    self->entries[index] = (uint16_t)(((value + 32) << 5) | (bound << 3) | move);
}

static inline int
table_get(SolverObject *self, uint64_t key, int *value, int *bound, int *move)
{
    uint64_t index = table_index(self, key);
    if (self->keys[index] != key) {
        return 0;
    }
    uint16_t packed = self->entries[index];
    *move = packed & 0x7;
    *bound = (packed >> 3) & 0x3;
    *value = ((packed >> 5) & 0x3f) - 32;
    return 1;
}

/* PerfectSolver._negamax. On abort it sets self->status and returns 0; the
 * callers return at once without storing anything, like the Python
 * exceptions unwinding the recursion. */
static int
negamax(SolverObject *self, uint64_t current, uint64_t mask, int moves, int alpha, int beta)
{
    self->nodes++;
    if (self->deadline >= 0 && (self->nodes & (DEADLINE_STRIDE - 1)) == 0 &&
        monotonic_seconds() >= self->deadline) {
        self->status = SEARCH_TIMEOUT;
        return 0;
    }
    if (self->node_limit && self->nodes > self->node_limit) {
        self->status = SEARCH_NODE_LIMIT;
        return 0;
    }

    uint64_t playable = (mask + BOTTOM_MASK) & BOARD_MASK;
    if (winning_positions(current, mask) & playable) {
        return (TOTAL_CELLS + 1 - moves) / 2;
    }

    /* BitPosition.non_losing_moves_mask (no immediate win at this point). */
    uint64_t opponent_win = winning_positions(current ^ mask, mask);
    uint64_t possible = playable;
    uint64_t forced = playable & opponent_win;
    if (forced) {
        if (forced & (forced - 1)) {
            return -((TOTAL_CELLS - moves) / 2);
        }
        possible = forced;
    }
    possible &= ~(opponent_win >> 1);
    if (!possible) {
        return -((TOTAL_CELLS - moves) / 2);
    }

    if (moves >= TOTAL_CELLS - 2) {
        return 0;
    }

    int alpha_in = alpha;
    int beta_in = beta;

    int min_score = -((TOTAL_CELLS - 2 - moves) / 2);
    if (alpha < min_score) {
        alpha = min_score;
        if (alpha >= beta) {
            return alpha;
        }
    }
    int max_score = (TOTAL_CELLS - 1 - moves) / 2;
    if (beta > max_score) {
        beta = max_score;
        if (alpha >= beta) {
            return beta;
        }
    }

    uint64_t key = current + mask;
    uint64_t flipped = mirror_bits(current) + mirror_bits(mask);
    int canonical = key <= flipped;
    if (!canonical) {
        key = flipped;
    }

    int tt_move = NO_MOVE;
    int value, bound, move;
    if (table_get(self, key, &value, &bound, &move)) {
        tt_move = move;
        if (tt_move != NO_MOVE && !canonical) {
            tt_move = COLS - 1 - tt_move;
        }
        if (bound == BOUND_EXACT) {
            return value;
        }
        if (bound == BOUND_LOWER) {
            if (value > alpha) {
                alpha = value;
            }
        }
        else if (value < beta) {
            beta = value;
        }
        if (alpha >= beta) {
            return value;
        }
    }

    /* PerfectSolver._ordered_columns: center-first, then a stable sort by
     * the winning spots each move creates, then the table move first. */
    int cols[COLS];
    int spots[COLS];
    uint64_t bits[COLS];
    int n = 0;
    for (int i = 0; i < COLS; i++) {
        int c = MOVE_ORDER[i];
        uint64_t bit = possible & COLUMN_MASK(c);
        if (!bit) {
            continue;
        }
        int count = popcount64(winning_positions(current | bit, mask | bit));
        int j = n;
        while (j > 0 && spots[j - 1] < count) {
            cols[j] = cols[j - 1];
            spots[j] = spots[j - 1];
            bits[j] = bits[j - 1];
            j--;
        }
        cols[j] = c;
        spots[j] = count;
        bits[j] = bit;
        n++;
    }
    if (tt_move != NO_MOVE) {
        for (int i = 0; i < n; i++) {
            if (cols[i] == tt_move) {
                uint64_t bit = bits[i];
                for (int j = i; j > 0; j--) {
                    cols[j] = cols[j - 1];
                    bits[j] = bits[j - 1];
                }
                cols[0] = tt_move;
                bits[0] = bit;
                break;
            }
        }
    }

    int best = -100;
    int best_col = NO_MOVE;
    for (int i = 0; i < n; i++) {
        int score = -negamax(self, current ^ mask, mask | bits[i], moves + 1, -beta, -alpha);
        if (self->status != SEARCH_OK) {
            return 0;
        }
        if (score > best) {
            best = score;
            best_col = cols[i];
        }
        if (score > alpha) {
            alpha = score;
        }
        if (alpha >= beta) {
            break;
        }
    }

    int store_bound;
    if (best <= alpha_in) {
        store_bound = BOUND_UPPER;
    }
    else if (best >= beta_in) {
        store_bound = BOUND_LOWER;
    }
    else {
        store_bound = BOUND_EXACT;
    }
    int store_move = (best_col == NO_MOVE || canonical) ? best_col : COLS - 1 - best_col;
    table_put(self, key, best, store_bound, store_move);
    return best;
}

/* ------------------------------------------------------ the Python type */

static int
Solver_init(SolverObject *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"table_size_bits", NULL};
    int size_bits = 20;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|i", kwlist, &size_bits)) {
        return -1;
    }
    if (size_bits < 4 || size_bits > 30) {
        PyErr_SetString(PyExc_ValueError, "table_size_bits must be in [4, 30]");
        return -1;
    }
    if (self->busy) {
        /* Re-initializing would free the table under the running search. */
        PyErr_SetString(PyExc_RuntimeError, "Solver is already searching in another thread");
        return -1;
    }
    size_t size = (size_t)1 << size_bits;
    /* On a 32-bit size_t, 2^29 keys of 8 bytes wrap to a 0-byte request:
     * the allocation could succeed while index_mask still spans 2^29. */
    if (size > SIZE_MAX / sizeof(uint64_t)) {
        PyErr_Format(PyExc_OverflowError,
                     "table_size_bits=%d is too large for this platform's address space",
                     size_bits);
        return -1;
    }
    uint64_t *keys = (uint64_t *)PyMem_RawMalloc(size * sizeof(uint64_t));
    uint16_t *entries = (uint16_t *)PyMem_RawMalloc(size * sizeof(uint16_t));
    if (keys == NULL || entries == NULL) {
        PyMem_RawFree(keys);
        PyMem_RawFree(entries);
        PyErr_NoMemory();
        return -1;
    }
    PyMem_RawFree(self->keys);
    PyMem_RawFree(self->entries);
    self->keys = keys;
    self->entries = entries;
    self->index_mask = (uint64_t)size - 1;
    self->size_bits = size_bits;
    self->busy = 0;
    table_clear(self);
    return 0;
}

static void
Solver_dealloc(SolverObject *self)
{
    PyMem_RawFree(self->keys);
    PyMem_RawFree(self->entries);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int
check_ready(SolverObject *self)
{
    if (self->keys == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "Solver is not initialized");
        return 0;
    }
    if (self->busy) {
        PyErr_SetString(PyExc_RuntimeError, "Solver is already searching in another thread");
        return 0;
    }
    return 1;
}

PyDoc_STRVAR(Solver_negamax_doc,
"negamax(current, mask, moves, alpha, beta, node_limit=0, time_limit=-1.0)\n"
"--\n\n"
"Fail-soft negamax from the position (current, mask, moves), as\n"
"PerfectSolver._negamax. node_limit > 0 stops the search after that many\n"
"nodes; time_limit >= 0 stops it after that many seconds. Returns\n"
"(status, value, nodes): status 0 = finished, 1 = node limit, 2 = time\n"
"limit (value is then meaningless; as in the Python search, subtrees that\n"
"finished before the abort stay in the table, the aborted ones do not).");

static PyObject *
Solver_negamax(SolverObject *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"current", "mask", "moves", "alpha", "beta", "node_limit",
                             "time_limit", NULL};
    PyObject *current_obj, *mask_obj;
    long long node_limit = 0;
    int moves, alpha, beta;
    double time_limit = -1.0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!O!iii|Ld", kwlist, &PyLong_Type,
                                     &current_obj, &PyLong_Type, &mask_obj, &moves, &alpha,
                                     &beta, &node_limit, &time_limit)) {
        return NULL;
    }
    /* Checked conversions: a negative or oversized int raises OverflowError
     * instead of wrapping around into some other bitboard. */
    unsigned long long current = PyLong_AsUnsignedLongLong(current_obj);
    if (current == (unsigned long long)-1 && PyErr_Occurred()) {
        return NULL;
    }
    unsigned long long mask = PyLong_AsUnsignedLongLong(mask_obj);
    if (mask == (unsigned long long)-1 && PyErr_Occurred()) {
        return NULL;
    }
    if (node_limit < 0) {
        PyErr_SetString(PyExc_ValueError, "node_limit must be >= 0 (0: none)");
        return NULL;
    }
    if (time_limit != time_limit) {
        PyErr_SetString(PyExc_ValueError, "time_limit must not be NaN");
        return NULL;
    }
    if (!check_ready(self)) {
        return NULL;
    }
    if ((current & ~mask) || (mask & ~BOARD_MASK) || popcount64(mask) != moves) {
        PyErr_SetString(PyExc_ValueError, "not a valid (current, mask, moves) position");
        return NULL;
    }
    if (alpha >= beta || alpha < -64 || beta > 64) {
        PyErr_SetString(PyExc_ValueError, "need -64 <= alpha < beta <= 64");
        return NULL;
    }

    self->busy = 1;
    self->nodes = 0;
    self->node_limit = (uint64_t)node_limit;
    self->status = SEARCH_OK;
    int value = 0;
    Py_BEGIN_ALLOW_THREADS
    double start = monotonic_seconds();
    self->deadline = time_limit < 0 ? -1.0 : start + time_limit;
    if (time_limit >= 0 && time_limit == 0.0) {
        /* Already expired: the Python search would count one node and stop. */
        self->nodes = 1;
        self->status = SEARCH_TIMEOUT;
    }
    else {
        /* The deadline is checked every DEADLINE_STRIDE nodes, so a search
         * may finish a few microseconds past it; a finished proof is kept. */
        value = negamax(self, (uint64_t)current, (uint64_t)mask, moves, alpha, beta);
    }
    Py_END_ALLOW_THREADS
    self->busy = 0;
    return Py_BuildValue("iiK", self->status, self->status == SEARCH_OK ? value : 0,
                         (unsigned long long)self->nodes);
}

PyDoc_STRVAR(Solver_get_doc,
"get(key)\n--\n\n"
"The table entry stored under the canonical key: (value, bound, move) with\n"
"bound 0 = exact, 1 = lower, 2 = upper and move 7 = none; or None.");

static PyObject *
Solver_get(SolverObject *self, PyObject *arg)
{
    /* Refused mid-search: an entry being written could be read half-old. */
    if (!check_ready(self)) {
        return NULL;
    }
    unsigned long long key = PyLong_AsUnsignedLongLong(arg);
    if (key == (unsigned long long)-1 && PyErr_Occurred()) {
        return NULL;
    }
    int value, bound, move;
    if (!table_get(self, (uint64_t)key, &value, &bound, &move)) {
        Py_RETURN_NONE;
    }
    return Py_BuildValue("iii", value, bound, move);
}

static PyObject *
Solver_clear(SolverObject *self, PyObject *Py_UNUSED(ignored))
{
    if (!check_ready(self)) {
        return NULL;
    }
    table_clear(self);
    Py_RETURN_NONE;
}

static PyObject *
Solver_get_size_bits(SolverObject *self, void *Py_UNUSED(closure))
{
    return PyLong_FromLong(self->size_bits);
}

static PyMethodDef Solver_methods[] = {
    {"negamax", (PyCFunction)(void (*)(void))Solver_negamax, METH_VARARGS | METH_KEYWORDS,
     Solver_negamax_doc},
    {"get", (PyCFunction)Solver_get, METH_O, Solver_get_doc},
    {"clear", (PyCFunction)Solver_clear, METH_NOARGS, "clear()\n--\n\nEmpty the table."},
    {NULL, NULL, 0, NULL},
};

static PyGetSetDef Solver_getset[] = {
    {"table_size_bits", (getter)Solver_get_size_bits, NULL, "log2 of the table size", NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyTypeObject SolverType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pefforza._csolver.Solver",
    .tp_doc = "Solver(table_size_bits=20)\n--\n\n"
              "The exact solver's negamax and transposition table, in C.",
    .tp_basicsize = sizeof(SolverObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)Solver_init,
    .tp_dealloc = (destructor)Solver_dealloc,
    .tp_methods = Solver_methods,
    .tp_getset = Solver_getset,
};

static struct PyModuleDef csolver_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "pefforza._csolver",
    .m_doc = "The exact solver's search core in C (see pefforza.agent.search.perfect).",
    .m_size = -1,
};

PyMODINIT_FUNC
PyInit__csolver(void)
{
    init_masks();
    if (PyType_Ready(&SolverType) < 0) {
        return NULL;
    }
    PyObject *module = PyModule_Create(&csolver_module);
    if (module == NULL) {
        return NULL;
    }
    Py_INCREF(&SolverType);
    if (PyModule_AddObject(module, "Solver", (PyObject *)&SolverType) < 0) {
        Py_DECREF(&SolverType);
        Py_DECREF(module);
        return NULL;
    }
    if (PyModule_AddIntConstant(module, "STATUS_OK", SEARCH_OK) < 0 ||
        PyModule_AddIntConstant(module, "STATUS_NODE_LIMIT", SEARCH_NODE_LIMIT) < 0 ||
        PyModule_AddIntConstant(module, "STATUS_TIMEOUT", SEARCH_TIMEOUT) < 0) {
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
