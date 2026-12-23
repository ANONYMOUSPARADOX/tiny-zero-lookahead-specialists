/* Pattern-based Othello engine, logistello-style.
 *
 * Evaluator: 5 stages by empties. Per stage pattern types:
 *   line8 x3 (edge / second / inner rows+cols), diag8, diag7, diag6,
 *   diag5, diag4, corner 3x3. Weights tied under reversal/transpose
 *   symmetry and colour-swap antisymmetry: w(swap(c)) = -w(c).
 *   Stored canonical int8 weights: 12483 per stage, 62415 total,
 *   plus 4 feature weights per stage (mobility, potential mobility,
 *   disc diff, bias) = 62435 parameter bytes.
 * Search: negamax alpha-beta, hash TT, history + static ordering,
 *   opponent-mobility ordering in endgame, iterative deepening under
 *   a ms/move budget or fixed depth, exact solve at <= solve empties.
 * Baselines replicate tonight's tiny engine (64-byte table, depth 5,
 *   solve <=8) and simple disc+mobility search (depth 6, solve <=8)
 *   from ~/workspace/tiny-engine-test/othello_engine.py in C.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#ifdef __BMI2__
#include <immintrin.h>
#endif

typedef uint64_t u64;
static const u64 ALL = ~0ULL;
static const u64 NOT_A = 0xFEFEFEFEFEFEFEFEULL;
static const u64 NOT_H = 0x7F7F7F7F7F7F7F7FULL;

static inline u64 shiftb(u64 m, int s, u64 mask) {
    if (s > 0) return ((m << s) & mask);
    return (m >> (-s)) & mask;
}
/* directions: shift, source mask for legal generation */
static const int DIR_S[8] = {1,-1,8,-8,9,-9,7,-7};
static const u64 DIR_SRC[8] = {0x7F7F7F7F7F7F7F7FULL,0xFEFEFEFEFEFEFEFEULL,
    ~0ULL,~0ULL,0x7F7F7F7F7F7F7F7FULL,0xFEFEFEFEFEFEFEFEULL,
    0xFEFEFEFEFEFEFEFEULL,0x7F7F7F7F7F7F7F7FULL};
static const u64 DIR_DST[8] = {0xFEFEFEFEFEFEFEFEULL,0x7F7F7F7F7F7F7F7FULL,
    ~0ULL,~0ULL,0xFEFEFEFEFEFEFEFEULL,0x7F7F7F7F7F7F7F7FULL,
    0x7F7F7F7F7F7F7F7FULL,0xFEFEFEFEFEFEFEFEULL};

static inline u64 legal_moves(u64 me, u64 opp) {
    u64 empty = ~(me | opp);
    u64 moves = 0;
    for (int d = 0; d < 8; d++) {
        int s = DIR_S[d]; u64 sm = DIR_SRC[d];
        u64 cand;
        if (s > 0) {
            cand = ((me & sm) << s) & opp;
            cand |= ((cand & sm) << s) & opp;
            cand |= ((cand & sm) << s) & opp;
            cand |= ((cand & sm) << s) & opp;
            cand |= ((cand & sm) << s) & opp;
            cand |= ((cand & sm) << s) & opp;
            moves |= ((cand & sm) << s) & empty;
        } else {
            int t = -s;
            cand = ((me & sm) >> t) & opp;
            cand |= ((cand & sm) >> t) & opp;
            cand |= ((cand & sm) >> t) & opp;
            cand |= ((cand & sm) >> t) & opp;
            cand |= ((cand & sm) >> t) & opp;
            cand |= ((cand & sm) >> t) & opp;
            moves |= ((cand & sm) >> t) & empty;
        }
    }
    return moves;
}
static inline u64 flips_for(u64 me, u64 opp, int mv) {
    u64 bit = 1ULL << mv;
    u64 total = 0;
    for (int d = 0; d < 8; d++) {
        int s = DIR_S[d]; u64 mask = DIR_DST[d];
        u64 cand = shiftb(bit, s, mask) & opp;
        u64 run = cand;
        while (cand) {
            cand = shiftb(cand, s, mask);
            if (cand & me) { total |= run; break; }
            if (!(cand & opp)) break;
            run |= cand;
        }
    }
    return total;
}
static inline void apply_move(u64 me, u64 opp, int mv, u64 *nme, u64 *nopp) {
    u64 f = flips_for(me, opp, mv);
    *nme = me | (1ULL << mv) | f;
    *nopp = opp & ~f;
}
static inline int popc(u64 m) { return __builtin_popcountll(m); }
static inline u64 dilate(u64 m) {
    u64 r = 0;
    for (int d = 0; d < 8; d++) r |= shiftb(m, DIR_S[d], DIR_DST[d]);
    return r;
}
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
/* RNG: splitmix64 */
typedef struct { u64 s; } Rng;
static inline u64 rng_next(Rng *r) {
    u64 z = (r->s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline int rng_int(Rng *r, int n) { return (int)(rng_next(r) % (u64)n); }
static inline double rng_double(Rng *r) { return (rng_next(r) >> 11) * (1.0/9007199254740992.0); }

#define START_BLACK ((1ULL<<28)|(1ULL<<35))
#define START_WHITE ((1ULL<<27)|(1ULL<<36))

static const int WEIGHTS64[64] = {
    120,-20,20,5,5,20,-20,120,
    -20,-40,-5,-5,-5,-5,-40,-20,
    20,-5,15,3,3,15,-5,20,
    5,-5,3,3,3,3,-5,5,
    5,-5,3,3,3,3,-5,5,
    20,-5,15,3,3,15,-5,20,
    -20,-40,-5,-5,-5,-5,-40,-20,
    120,-20,20,5,5,20,-20,120
};

/* ---------- patterns ---------- */
#define NSTAGE 5
#define NTYPE 9
/* shapes: 0 len8, 1 len7, 2 len6, 3 len5, 4 len4, 5 corner9 */
static const int SHAPE_LEN[6] = {8,7,6,5,4,9};
static int SHAPE_SIZE[6];
static const int TYPE_SHAPE[NTYPE] = {0,0,0,0,1,2,3,4,5};
static int TYPE_FULL_OFF[NTYPE];   /* offset in expanded full table per stage */
static int TYPE_CANON_OFF[NTYPE];  /* offset in canonical weights per stage */
static int TYPE_CANON_CNT[NTYPE];
#define FULL_PER_STAGE 49167
#define CANON_PER_STAGE 12483
#define NFEAT 4
#define PARAM_BYTES (NSTAGE*CANON_PER_STAGE + NSTAGE*NFEAT)

/* per shape: canonical position (-1 if forced zero) and sign per config */
static int16_t *shape_pos[6];
static int8_t *shape_sign[6];

typedef struct { uint8_t cells[9]; uint8_t len; uint8_t type;
                 u64 mask; const int16_t *btable; } Instance;
static Instance INST[64];
static int NINST = 0;

static int pow3i(int k){ int r=1; while(k--) r*=3; return r; }

static void init_patterns(void) {
    static int done = 0; if (done) return; done = 1;
    for (int s = 0; s < 6; s++) SHAPE_SIZE[s] = pow3i(SHAPE_LEN[s]);
    int full_off = 0, canon_off = 0;
    for (int t = 0; t < NTYPE; t++) {
        TYPE_FULL_OFF[t] = full_off;
        full_off += SHAPE_SIZE[TYPE_SHAPE[t]];
        TYPE_CANON_OFF[t] = canon_off;
        /* canon count filled below per shape (same for types sharing shape) */
    }
    /* canonical mapping per shape */
    for (int s = 0; s < 6; s++) {
        int k = SHAPE_LEN[s], n = SHAPE_SIZE[s];
        shape_pos[s] = malloc(n * sizeof(int16_t));
        shape_sign[s] = malloc(n * sizeof(int8_t));
        int *rep = malloc(n * sizeof(int));
        int *sgn = malloc(n * sizeof(int));
        int *forced = calloc(n, sizeof(int));
        for (int idx = 0; idx < n; idx++) {
            int dig[9], tmp = idx;
            for (int i = k-1; i >= 0; i--) { dig[i] = tmp % 3; tmp /= 3; }
            int best = idx, best_sign = 1;
            /* transforms: identity+, sym+, swap-, sym+swap- */
            for (int tr = 0; tr < 4; tr++) {
                int d2[9];
                for (int i = 0; i < k; i++) {
                    int src;
                    if (tr == 0 || tr == 2) src = i;
                    else if (s == 5) src = (i % 3) * 3 + i / 3; /* transpose */
                    else src = k - 1 - i;                       /* reversal */
                    int d = dig[src];
                    if (tr >= 2 && d) d = 3 - d;                /* colour swap */
                    d2[i] = d;
                }
                int j = 0; for (int i = 0; i < k; i++) j = j * 3 + d2[i];
                int sign = (tr >= 2) ? -1 : 1;
                if (j < best) { best = j; best_sign = sign; }
                else if (j == best && sign != best_sign) forced[idx] = 1;
            }
            rep[idx] = best; sgn[idx] = best_sign;
        }
        /* forced-zero propagates to whole orbit: rep forced if any member forced */
        int *rep_forced = calloc(n, sizeof(int));
        for (int idx = 0; idx < n; idx++) if (forced[idx]) rep_forced[rep[idx]] = 1;
        int *pos_of_rep = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++) pos_of_rep[i] = -1;
        int cnt = 0;
        for (int idx = 0; idx < n; idx++)
            if (rep[idx] == idx && !rep_forced[idx]) pos_of_rep[idx] = cnt++;
        for (int idx = 0; idx < n; idx++) {
            if (rep_forced[rep[idx]]) { shape_pos[s][idx] = -1; shape_sign[s][idx] = 0; }
            else { shape_pos[s][idx] = (int16_t)pos_of_rep[rep[idx]];
                   shape_sign[s][idx] = (int8_t)sgn[idx]; }
        }
        /* record count on first type using this shape; verify others match */
        for (int t = 0; t < NTYPE; t++) if (TYPE_SHAPE[t] == s) TYPE_CANON_CNT[t] = cnt;
        free(rep); free(sgn); free(forced); free(rep_forced); free(pos_of_rep);
    }
    canon_off = 0;
    for (int t = 0; t < NTYPE; t++) { TYPE_CANON_OFF[t] = canon_off; canon_off += TYPE_CANON_CNT[t]; }
    if (full_off != FULL_PER_STAGE || canon_off != CANON_PER_STAGE) {
        fprintf(stderr, "pattern count mismatch full=%d canon=%d\n", full_off, canon_off);
        exit(1);
    }
    /* instances: lines */
    for (int r = 0; r < 8; r++) {
        Instance *in = &INST[NINST++];
        in->len = 8; in->type = (r==0||r==7)?0:(r==1||r==6)?1:2;
        for (int c = 0; c < 8; c++) in->cells[c] = r*8+c;
    }
    for (int c = 0; c < 8; c++) {
        Instance *in = &INST[NINST++];
        in->len = 8; in->type = (c==0||c==7)?0:(c==1||c==6)?1:2;
        for (int r = 0; r < 8; r++) in->cells[r] = r*8+c;
    }
    /* diagonals, both directions, length >= 4 */
    const int dd[2][2] = {{1,1},{1,-1}};
    for (int dir = 0; dir < 2; dir++) {
        int dr = dd[dir][0], dc = dd[dir][1];
        for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) {
            int pr = r - dr, pc = c - dc;
            if (pr >= 0 && pr < 8 && pc >= 0 && pc < 8) continue; /* not a start */
            int cells[8], len = 0, rr = r, cc = c;
            while (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
                cells[len++] = rr*8+cc; rr += dr; cc += dc;
            }
            if (len < 4) continue;
            Instance *in = &INST[NINST++];
            in->len = len;
            in->type = (len==8)?3:(len==7)?4:(len==6)?5:(len==5)?6:7;
            for (int i = 0; i < len; i++) in->cells[i] = cells[i];
        }
    }
    /* corner 3x3 */
    const int corners[4][4] = {{0,0,1,1},{0,7,1,-1},{7,0,-1,1},{7,7,-1,-1}};
    for (int i = 0; i < 4; i++) {
        Instance *in = &INST[NINST++];
        in->len = 9; in->type = 8;
        int k = 0;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++)
            in->cells[k++] = (corners[i][0] + corners[i][2]*a)*8 + (corners[i][1] + corners[i][3]*b);
    }
    /* extraction tables: (me_bits, opp_bits) in ascending-cell order ->
       ternary pattern index in pattern order. Generic per length, plus
       one per corner instance (pattern order is not ascending there). */
    static int16_t *generic_table[10];
    for (int len = 4; len <= 8; len++) {
        int n = 1 << (2*len);
        generic_table[len] = malloc(n * sizeof(int16_t));
        for (int key = 0; key < n; key++) {
            int me_bits = key & ((1<<len)-1), opp_bits = key >> len, idx = 0;
            for (int i = 0; i < len; i++) {
                int d = ((me_bits>>i)&1) ? 1 : ((opp_bits>>i)&1) ? 2 : 0;
                idx = idx*3 + d;
            }
            generic_table[len][key] = (int16_t)idx;
        }
    }
    for (int i = 0; i < NINST; i++) {
        Instance *in = &INST[i];
        in->mask = 0;
        for (int j = 0; j < in->len; j++) in->mask |= 1ULL << in->cells[j];
        if (in->type != 8) { in->btable = generic_table[in->len]; continue; }
        /* corner: sorted cell order -> pattern order permutation */
        int sorted[9]; memcpy(sorted, in->cells, 9);
        for (int a = 1; a < 9; a++) { int x=sorted[a],b=a-1;
            while (b>=0 && sorted[b]>x){sorted[b+1]=sorted[b];b--;} sorted[b+1]=x; }
        int pos_of_pattern[9];
        for (int j = 0; j < 9; j++)
            for (int a = 0; a < 9; a++) if (sorted[a]==in->cells[j]) pos_of_pattern[j]=a;
        int16_t *tab = malloc((1<<18) * sizeof(int16_t));
        for (int key = 0; key < (1<<18); key++) {
            int me_bits = key & 511, opp_bits = key >> 9, idx = 0;
            for (int j = 0; j < 9; j++) {
                int a = pos_of_pattern[j];
                int d = ((me_bits>>a)&1) ? 1 : ((opp_bits>>a)&1) ? 2 : 0;
                idx = idx*3 + d;
            }
            tab[key] = (int16_t)idx;
        }
        in->btable = tab;
    }
}

static inline int stage_of(int empties) {
    if (empties >= 45) return 0;
    if (empties >= 35) return 1;
    if (empties >= 25) return 2;
    if (empties >= 15) return 3;
    return 4;
}
static inline int pattern_index(const Instance *in, u64 me, u64 opp) {
#ifdef __BMI2__
    return in->btable[_pext_u64(me, in->mask) | (_pext_u64(opp, in->mask) << in->len)];
#else
    int idx = 0;
    for (int i = 0; i < in->len; i++) {
        int c = in->cells[i];
        idx = idx * 3 + (int)((me >> c) & 1ULL) + 2 * (int)((opp >> c) & 1ULL);
    }
    return idx;
#endif
}
static inline void feature_values_mob(u64 me, u64 opp, int fv[NFEAT], int mob_me) {
    u64 empty = ~(me | opp);
    if (mob_me < 0) mob_me = popc(legal_moves(me, opp));
    fv[0] = mob_me - popc(legal_moves(opp, me));
    fv[1] = popc(empty & dilate(opp)) - popc(empty & dilate(me));
    fv[2] = popc(me) - popc(opp);
    fv[3] = 1;
}

/* float weights: canonical [NSTAGE*CANON_PER_STAGE], feat [NSTAGE*NFEAT] */
static double eval_float(const float *W, const float *feat, u64 me, u64 opp, int empties) {
    int st = stage_of(empties);
    const float *w = W + st * CANON_PER_STAGE;
    double sum = 0;
    for (int i = 0; i < NINST; i++) {
        const Instance *in = &INST[i];
        int idx = pattern_index(in, me, opp);
        int shape = TYPE_SHAPE[in->type];
        int pos = shape_pos[shape][idx];
        if (pos >= 0) sum += shape_sign[shape][idx] * w[TYPE_CANON_OFF[in->type] + pos];
    }
    int fv[NFEAT]; feature_values_mob(me, opp, fv, -1);
    for (int f = 0; f < NFEAT; f++) sum += feat[st*NFEAT+f] * fv[f];
    return sum;
}

/* ---------- engine / search ---------- */
enum { KIND_PATTERN=0, KIND_TINY=1, KIND_SIMPLE=2 };
typedef struct {
    u64 key; int32_t val; int8_t depth; int8_t flag; int8_t best; int8_t pad;
} TTEntry;
typedef struct {
    int kind;
    int depth;        /* fixed depth if time_ms==0 */
    int time_ms;      /* iterative deepening budget if >0 */
    int solve;        /* exact solve at <= solve empties */
    int use_patterns; /* pattern kind only */
    int stage_override; /* -1 none */
    const int16_t *table; /* expanded [NSTAGE*FULL_PER_STAGE] */
    int scale;        /* eval units per disc (pattern kind) */
    int feat_q[NSTAGE*NFEAT];
    TTEntry *tt; int tt_mask;
    long nodes;
    double deadline; int abort;
    int history[64];
    int last_depth;
} Engine;

static void engine_init_tt(Engine *e, int tt_bits) {
    e->tt = calloc(1u << tt_bits, sizeof(TTEntry));
    e->tt_mask = (1 << tt_bits) - 1;
}
static void engine_clear_tt(Engine *e) {
    memset(e->tt, 0, (size_t)(e->tt_mask + 1) * sizeof(TTEntry));
    memset(e->history, 0, sizeof(e->history));
}

static u64 weight_masks[16]; static int weight_mask_vals[16]; static int n_weight_masks = 0;
static void init_weight_masks(void) {
    if (n_weight_masks) return;
    for (int i = 0; i < 64; i++) {
        int w = WEIGHTS64[i], j;
        for (j = 0; j < n_weight_masks; j++) if (weight_mask_vals[j] == w) break;
        if (j == n_weight_masks) { weight_mask_vals[j] = w; weight_masks[j] = 0; n_weight_masks++; }
        weight_masks[j] |= 1ULL << i;
    }
}

static inline int eval_engine(Engine *e, u64 me, u64 opp, int empties, int mob_me) {
    if (e->kind == KIND_TINY) {
        int score = 0;
        for (int i = 0; i < n_weight_masks; i++)
            score += weight_mask_vals[i] * (popc(me & weight_masks[i]) - popc(opp & weight_masks[i]));
        if (mob_me < 0) mob_me = popc(legal_moves(me, opp));
        score += 8 * (mob_me - popc(legal_moves(opp, me)));
        return score;
    }
    if (e->kind == KIND_SIMPLE) {
        if (mob_me < 0) mob_me = popc(legal_moves(me, opp));
        return (popc(me) - popc(opp))
             + 5 * (mob_me - popc(legal_moves(opp, me)));
    }
    int st = (e->stage_override >= 0) ? e->stage_override : stage_of(empties);
    int sum = 0;
    if (e->use_patterns) {
        const int16_t *tab = e->table + st * FULL_PER_STAGE;
        for (int i = 0; i < NINST; i++) {
            const Instance *in = &INST[i];
            sum += tab[TYPE_FULL_OFF[in->type] + pattern_index(in, me, opp)];
        }
    }
    int fv[NFEAT]; feature_values_mob(me, opp, fv, mob_me);
    for (int f = 0; f < NFEAT; f++) sum += e->feat_q[st*NFEAT+f] * fv[f];
    return sum;
}
static inline int terminal_value(Engine *e, u64 me, u64 opp) {
    int diff = popc(me) - popc(opp);
    if (e->kind == KIND_PATTERN) return diff * e->scale;
    return 100 * diff; /* matches tonight's Python baselines */
}

#define INFV 1000000000
static int negamax(Engine *e, u64 me, u64 opp, int empties, int depth, int alpha, int beta) {
    e->nodes++;
    if (e->time_ms && (e->nodes & 4095) == 0 && now_ms() > e->deadline) { e->abort = 1; return 0; }
    u64 moves = legal_moves(me, opp);
    if (depth == 0) {
        if (!moves && !legal_moves(opp, me)) return terminal_value(e, me, opp);
        return eval_engine(e, me, opp, empties, popc(moves));
    }
    if (!moves) {
        if (!legal_moves(opp, me)) return terminal_value(e, me, opp);
        return -negamax(e, opp, me, empties, depth, -beta, -alpha); /* pass keeps depth */
    }
    /* TT key: mix each bitboard independently. Weaker mixes had
       structural collisions in the tree (found by selftest-search):
       me ^ rot(opp) collides on related boards, and me ^ opp*C is
       unchanged by flipping the colour of the top corner bits. */
    u64 h1 = me + 0x9E3779B97F4A7C15ULL;
    h1 = (h1 ^ (h1 >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h1 = (h1 ^ (h1 >> 27)) * 0x94D049BB133111EBULL;
    h1 ^= h1 >> 31;
    u64 h2 = opp + 0xBF58476D1CE4E5B9ULL;
    h2 = (h2 ^ (h2 >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h2 = (h2 ^ (h2 >> 27)) * 0x94D049BB133111EBULL;
    h2 ^= h2 >> 31;
    u64 key = h1 ^ h2;
    TTEntry *tte = &e->tt[(key ^ (key >> 33)) & (u64)e->tt_mask];
    int tt_move = -1;
    if (tte->key == key) {
        tt_move = tte->best;
        if (tte->depth >= depth) {
            if (tte->flag == 0) return tte->val;
            if (tte->flag == 1 && tte->val > alpha) alpha = tte->val;
            if (tte->flag == 2 && tte->val < beta) beta = tte->val;
            if (alpha >= beta) return tte->val;
        }
    }
    int mv_list[32], mv_score[32], nm = 0;
    u64 m = moves;
    while (m) {
        int mv = __builtin_ctzll(m); m &= m - 1;
        int sc = WEIGHTS64[mv] * 16 + e->history[mv];
        if (mv == tt_move) sc += 100000000;
        if (empties <= 16) {
            u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
            sc -= popc(legal_moves(nopp, nme)) * 100000;
            if (mv==0||mv==7||mv==56||mv==63) sc += 5000000;
        }
        mv_list[nm] = mv; mv_score[nm] = sc; nm++;
    }
    for (int i = 1; i < nm; i++) { /* insertion sort desc */
        int mv = mv_list[i], sc = mv_score[i], j = i - 1;
        while (j >= 0 && mv_score[j] < sc) { mv_list[j+1]=mv_list[j]; mv_score[j+1]=mv_score[j]; j--; }
        mv_list[j+1] = mv; mv_score[j+1] = sc;
    }
    int alpha0 = alpha, best = -INFV, best_mv = mv_list[0];
    for (int i = 0; i < nm; i++) {
        int mv = mv_list[i];
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        int val;
        if (i == 0) {
            val = -negamax(e, nopp, nme, empties - 1, depth - 1, -beta, -alpha);
        } else {
            val = -negamax(e, nopp, nme, empties - 1, depth - 1, -alpha - 1, -alpha);
            if (!e->abort && val > alpha && val < beta)
                val = -negamax(e, nopp, nme, empties - 1, depth - 1, -beta, -alpha);
        }
        if (e->abort) return 0;
        if (val > best) { best = val; best_mv = mv; }
        if (best > alpha) alpha = best;
        if (alpha >= beta) {
            e->history[mv] += depth * depth;
            break;
        }
    }
    /* clamp stored bound to the window: a fail-soft return outside the
       window can overshoot the true value, so best itself is not a
       valid bound; alpha0 (upper) and beta (lower) are. */
    tte->key = key; tte->depth = (int8_t)depth;
    tte->best = (int8_t)best_mv;
    if (best <= alpha0) { tte->val = alpha0; tte->flag = 2; }
    else if (best >= beta) { tte->val = beta; tte->flag = 1; }
    else { tte->val = best; tte->flag = 0; }
    return best;
}

/* root search at given depth; order_hint scores per move (or NULL).
   Returns best move; fills move_scores indexed by square if non-NULL. */
static int root_search(Engine *e, u64 me, u64 opp, int empties, int depth,
                       int *order_hint, int *move_scores) {
    u64 moves = legal_moves(me, opp);
    int mv_list[32], mv_score[32], nm = 0;
    u64 m = moves;
    while (m) {
        int mv = __builtin_ctzll(m); m &= m - 1;
        int sc = order_hint ? order_hint[mv] : WEIGHTS64[mv] * 16 + e->history[mv];
        if (!order_hint && empties <= 16) {
            u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
            sc -= popc(legal_moves(nopp, nme)) * 100000;
        }
        mv_list[nm] = mv; mv_score[nm] = sc; nm++;
    }
    for (int i = 1; i < nm; i++) {
        int mv = mv_list[i], sc = mv_score[i], j = i - 1;
        while (j >= 0 && mv_score[j] < sc) { mv_list[j+1]=mv_list[j]; mv_score[j+1]=mv_score[j]; j--; }
        mv_list[j+1] = mv; mv_score[j+1] = sc;
    }
    int alpha = -INFV, best_mv = mv_list[0];
    for (int i = 0; i < nm; i++) {
        int mv = mv_list[i];
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        int val = -negamax(e, nopp, nme, empties - 1, depth - 1, -INFV, -alpha);
        if (e->abort) return -1;
        if (move_scores) move_scores[mv] = val;
        if (val > alpha) { alpha = val; best_mv = mv; }
    }
    return best_mv;
}

/* choose a move; returns square. Updates e->nodes, e->last_depth. */
static int engine_move(Engine *e, u64 me, u64 opp) {
    int empties = 64 - popc(me | opp);
    e->abort = 0;
    if (e->solve > 0 && empties <= e->solve) {
        int saved = e->time_ms; e->time_ms = 0;
        int mv = root_search(e, me, opp, empties, empties, NULL, NULL);
        e->time_ms = saved;
        e->last_depth = empties;
        return mv;
    }
    if (e->time_ms > 0) {
        e->deadline = now_ms() + e->time_ms;
        int hint[64]; for (int i = 0; i < 64; i++) hint[i] = -INFV;
        int best_mv = -1;
        for (int depth = 1; depth <= 24; depth++) {
            int scores[64]; for (int i = 0; i < 64; i++) scores[i] = -INFV;
            e->abort = 0;
            int mv = root_search(e, me, opp, empties, depth, depth > 1 ? hint : NULL, scores);
            if (e->abort || mv < 0) break;
            best_mv = mv; e->last_depth = depth;
            memcpy(hint, scores, sizeof(hint));
            if (now_ms() > e->deadline) break;
            if (depth >= empties) break;
        }
        if (best_mv < 0) { /* fallback: static best legal */
            u64 moves = legal_moves(me, opp);
            best_mv = __builtin_ctzll(moves);
        }
        return best_mv;
    }
    e->last_depth = e->depth;
    return root_search(e, me, opp, empties, e->depth, NULL, NULL);
}


/* plain alpha-beta reference for search correctness self-test */
static int plain_negamax(Engine *e, u64 me, u64 opp, int empties, int depth, int alpha, int beta) {
    u64 moves = legal_moves(me, opp);
    if (depth == 0) {
        if (!moves && !legal_moves(opp, me)) return terminal_value(e, me, opp);
        return eval_engine(e, me, opp, empties, popc(moves));
    }
    if (!moves) {
        if (!legal_moves(opp, me)) return terminal_value(e, me, opp);
        return -plain_negamax(e, opp, me, empties, depth, -beta, -alpha);
    }
    int best = -INFV;
    while (moves) {
        int mv = __builtin_ctzll(moves); moves &= moves - 1;
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        int val = -plain_negamax(e, nopp, nme, empties-1, depth-1, -beta, -alpha);
        if (val > best) best = val;
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;
    }
    return best;
}

static long perft(u64 me, u64 opp, int depth) {
    if (depth == 0) return 1;
    u64 moves = legal_moves(me, opp);
    if (!moves) {
        if (!legal_moves(opp, me)) return 1;
        return perft(opp, me, depth - 1);
    }
    long total = 0;
    while (moves) {
        int mv = __builtin_ctzll(moves); moves &= moves - 1;
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        total += perft(nopp, nme, depth - 1);
    }
    return total;
}

/* ---------- weights IO / expansion / quantization ---------- */
static int save_float_weights(const char *path, const float *W, const float *feat) {
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    fwrite("OTHW1", 1, 5, f);
    fwrite(W, sizeof(float), NSTAGE*CANON_PER_STAGE, f);
    fwrite(feat, sizeof(float), NSTAGE*NFEAT, f);
    fclose(f); return 0;
}
static int load_float_weights(const char *path, float *W, float *feat) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    char magic[5]; if (fread(magic,1,5,f)!=5 || memcmp(magic,"OTHW1",5)) { fclose(f); return -2; }
    if (fread(W, sizeof(float), NSTAGE*CANON_PER_STAGE, f) != (size_t)(NSTAGE*CANON_PER_STAGE)) { fclose(f); return -3; }
    if (fread(feat, sizeof(float), NSTAGE*NFEAT, f) != (size_t)(NSTAGE*NFEAT)) { fclose(f); return -3; }
    fclose(f); return 0;
}
/* expand canonical float weights to full int16 table at given scale */
static int16_t *expand_float(const float *W, int scale) {
    int16_t *tab = malloc((size_t)NSTAGE * FULL_PER_STAGE * sizeof(int16_t));
    for (int st = 0; st < NSTAGE; st++)
        for (int t = 0; t < NTYPE; t++) {
            int shape = TYPE_SHAPE[t];
            for (int idx = 0; idx < SHAPE_SIZE[shape]; idx++) {
                int pos = shape_pos[shape][idx];
                int v = 0;
                if (pos >= 0) {
                    double w = shape_sign[shape][idx] *
                        W[st*CANON_PER_STAGE + TYPE_CANON_OFF[t] + pos] * scale;
                    long q = lround(w);
                    if (q > 30000) q = 30000; if (q < -30000) q = -30000;
                    v = (int)q;
                }
                tab[st*FULL_PER_STAGE + TYPE_FULL_OFF[t] + idx] = (int16_t)v;
            }
        }
    return tab;
}
/* quantized params file: 2-byte header ('O', scale) + PARAM_BYTES int8.
   Order: stage, type, canonical rep; then stage, feature. */
static int save_quantized(const char *path, const float *W, const float *feat,
                          int scale, int *clipped_out, double *maxabs_out) {
    FILE *f = fopen(path, "wb"); if (!f) return -1;
    fputc('O', f); fputc(scale, f);
    int clipped = 0; double maxabs = 0;
    for (int i = 0; i < NSTAGE*CANON_PER_STAGE; i++) {
        double a = fabs(W[i]); if (a > maxabs) maxabs = a;
        long q = lround(W[i] * scale);
        if (q > 127) { q = 127; clipped++; }
        if (q < -127) { q = -127; clipped++; }
        fputc((int)(int8_t)q, f);
    }
    for (int i = 0; i < NSTAGE*NFEAT; i++) {
        long q = lround(feat[i] * scale);
        if (q > 127) { q = 127; clipped++; }
        if (q < -127) { q = -127; clipped++; }
        fputc((int)(int8_t)q, f);
    }
    fclose(f);
    if (clipped_out) *clipped_out = clipped;
    if (maxabs_out) *maxabs_out = maxabs;
    return 0;
}
static int load_quantized(const char *path, int16_t **table_out, int *scale_out,
                          int feat_q[NSTAGE*NFEAT], long *file_bytes_out) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (file_bytes_out) *file_bytes_out = sz;
    if (sz != 2 + PARAM_BYTES) { fclose(f); return -2; }
    int magic = fgetc(f), scale = fgetc(f);
    if (magic != 'O' || scale <= 0) { fclose(f); return -3; }
    int8_t *payload = malloc(PARAM_BYTES);
    if (fread(payload, 1, PARAM_BYTES, f) != (size_t)PARAM_BYTES) { fclose(f); free(payload); return -4; }
    fclose(f);
    int16_t *tab = malloc((size_t)NSTAGE * FULL_PER_STAGE * sizeof(int16_t));
    for (int st = 0; st < NSTAGE; st++)
        for (int t = 0; t < NTYPE; t++) {
            int shape = TYPE_SHAPE[t];
            for (int idx = 0; idx < SHAPE_SIZE[shape]; idx++) {
                int pos = shape_pos[shape][idx];
                int v = 0;
                if (pos >= 0)
                    v = shape_sign[shape][idx] *
                        payload[st*CANON_PER_STAGE + TYPE_CANON_OFF[t] + pos];
                tab[st*FULL_PER_STAGE + TYPE_FULL_OFF[t] + idx] = (int16_t)v;
            }
        }
    for (int i = 0; i < NSTAGE*NFEAT; i++)
        feat_q[i] = payload[NSTAGE*CANON_PER_STAGE + i];
    free(payload);
    *table_out = tab; *scale_out = scale;
    return 0;
}

/* ---------- holdout positions ---------- */
typedef struct { u64 me, opp; int8_t label; int8_t empties; } HoldPos;
static HoldPos *load_holdout(const char *path, int *n_out) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    int n = (int)(sz / (long)sizeof(HoldPos));
    HoldPos *arr = malloc(sz > 0 ? sz : 1);
    if (n > 0 && fread(arr, sizeof(HoldPos), n, f) != (size_t)n) { fclose(f); free(arr); return NULL; }
    fclose(f); *n_out = n; return arr;
}
static void validate_float(const float *W, const float *feat, const HoldPos *hp, int n,
                           double *mae, double *rmse, double *corr, double *signacc) {
    double sae=0, sse=0, sp=0, sy=0, spp=0, syy=0, spy=0; int sign_ok=0, sign_n=0;
    for (int i = 0; i < n; i++) {
        double p = eval_float(W, feat, hp[i].me, hp[i].opp, hp[i].empties);
        double y = hp[i].label;
        sae += fabs(p-y); sse += (p-y)*(p-y);
        sp += p; sy += y; spp += p*p; syy += y*y; spy += p*y;
        if (y != 0) { sign_n++; if ((p>0)==(y>0)) sign_ok++; }
    }
    *mae = sae/n; *rmse = sqrt(sse/n);
    double cov = spy/n - (sp/n)*(sy/n);
    double vp = spp/n - (sp/n)*(sp/n), vy = syy/n - (sy/n)*(sy/n);
    *corr = (vp>0 && vy>0) ? cov/sqrt(vp*vy) : 0;
    *signacc = sign_n ? (double)sign_ok/sign_n : 0;
}

/* ---------- training ---------- */
static float bc1_inv[20001], bc2_inv[20001];
static void init_bc(void) {
    for (int i = 0; i <= 20000; i++) {
        bc1_inv[i] = (float)(1.0 / (1.0 - pow(0.9, i)));
        bc2_inv[i] = (float)(1.0 / (1.0 - pow(0.999, i)));
    }
}
enum { OPT_ADAM=0, OPT_ADAGRAD=1 };
static inline void opt_update(float *w, float *m, float *v, uint32_t *cnt,
                              double g, double lr, int mode) {
    if (mode == OPT_ADAGRAD) {
        *v += (float)(g * g);
        *w -= (float)(lr * g / (sqrt((double)*v) + 1e-8));
        (*cnt)++;
    } else {
        (*cnt)++;
        *m = (float)(0.9 * *m + 0.1 * g);
        *v = (float)(0.999 * *v + 0.001 * g * g);
        int c = *cnt > 20000 ? 20000 : (int)*cnt;
        double mhat = *m * bc1_inv[c];
        double vhat = *v * bc2_inv[c];
        *w -= (float)(lr * mhat / (sqrt(vhat) + 1e-8));
    }
}

typedef struct {
    u64 me[64], opp[64]; int player[64], empties[64], n;
    int final_diff; /* black - white */
} RecordedGame;

/* play one game: random opening, then eps-greedy engine play. Records
   positions after the opening. Returns final black-white diff. */
static int play_recorded(Engine *eng, Rng *rng, double eps,
                         int open_min, int open_max, RecordedGame *rec) {
    u64 black = START_BLACK, white = START_WHITE;
    int player = 0, passes = 0;
    int opening = open_min + (open_max > open_min ? rng_int(rng, open_max - open_min + 1) : 0);
    int ply = 0;
    rec->n = 0;
    while (passes < 2) {
        u64 me = player == 0 ? black : white;
        u64 opp = player == 0 ? white : black;
        u64 moves = legal_moves(me, opp);
        if (!moves) { passes++; player = 1 - player; ply++; continue; }
        passes = 0;
        int empties = 64 - popc(me | opp);
        int mv;
        if (ply < opening) {
            int list[32], nm = 0; u64 mm = moves;
            while (mm) { list[nm++] = __builtin_ctzll(mm); mm &= mm - 1; }
            mv = list[rng_int(rng, nm)];
        } else {
            rec->me[rec->n] = me; rec->opp[rec->n] = opp;
            rec->player[rec->n] = player; rec->empties[rec->n] = empties; rec->n++;
            if (eps > 0 && empties > 14 && rng_double(rng) < eps) {
                int list[32], nm = 0; u64 mm = moves;
                while (mm) { list[nm++] = __builtin_ctzll(mm); mm &= mm - 1; }
                mv = list[rng_int(rng, nm)];
            } else {
                mv = engine_move(eng, me, opp);
            }
        }
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        if (player == 0) { black = nme; white = nopp; }
        else { white = nme; black = nopp; }
        player = 1 - player; ply++;
    }
    rec->final_diff = popc(black) - popc(white);
    return rec->final_diff;
}

typedef struct {
    int games, depth, solve, teacher; /* teacher: KIND_TINY or KIND_PATTERN */
    double eps, lr, l2;
    int opt_mode, open_min, open_max;
    u64 seed;
    const int16_t *snap_table; int snap_feat_q[NSTAGE*NFEAT];
    /* local weights + optimizer state (copied in, averaged out) */
    float *W, *m, *v; uint32_t *cnt;
    float feat[NSTAGE*NFEAT], feat_m[NSTAGE*NFEAT], feat_v[NSTAGE*NFEAT];
    uint32_t feat_cnt[NSTAGE*NFEAT];
    long positions; double sse;
} TrainThread;

static void train_update_position(TrainThread *tt, u64 me, u64 opp, int empties, double y) {
    int st = stage_of(empties);
    float *w = tt->W + st * CANON_PER_STAGE;
    int idxs[NINST]; int poss[NINST]; int signs[NINST];
    double p = 0;
    for (int i = 0; i < NINST; i++) {
        const Instance *in = &INST[i];
        int idx = pattern_index(in, me, opp);
        int shape = TYPE_SHAPE[in->type];
        int pos = shape_pos[shape][idx];
        idxs[i] = idx;
        poss[i] = (pos >= 0) ? TYPE_CANON_OFF[in->type] + pos : -1;
        signs[i] = shape_sign[shape][idx];
        if (poss[i] >= 0) p += signs[i] * w[poss[i]];
    }
    (void)idxs;
    int fv[NFEAT]; feature_values_mob(me, opp, fv, -1);
    for (int f = 0; f < NFEAT; f++) p += tt->feat[st*NFEAT+f] * fv[f];
    double resid = p - y;
    tt->sse += resid * resid; tt->positions++;
    double gp = resid / 20.0;
    if (gp > 2.5) gp = 2.5; if (gp < -2.5) gp = -2.5;
    float *mw = tt->m + st * CANON_PER_STAGE;
    float *vw = tt->v + st * CANON_PER_STAGE;
    uint32_t *cw = tt->cnt + st * CANON_PER_STAGE;
    for (int i = 0; i < NINST; i++) {
        if (poss[i] < 0) continue;
        int j = poss[i];
        double g = signs[i] * gp + tt->l2 * w[j];
        opt_update(&w[j], &mw[j], &vw[j], &cw[j], g, tt->lr, tt->opt_mode);
    }
    for (int f = 0; f < NFEAT; f++) {
        int j = st * NFEAT + f;
        double g = gp * fv[f] + tt->l2 * tt->feat[j];
        opt_update(&tt->feat[j], &tt->feat_m[j], &tt->feat_v[j], &tt->feat_cnt[j],
                   g, tt->lr, tt->opt_mode);
    }
}

static void *train_thread_main(void *arg) {
    TrainThread *tt = arg;
    Engine eng; memset(&eng, 0, sizeof(eng));
    eng.kind = tt->teacher;
    eng.depth = tt->depth;
    eng.solve = tt->solve;
    eng.use_patterns = 1;
    eng.stage_override = -1;
    eng.table = tt->snap_table;
    eng.scale = 256;
    memcpy(eng.feat_q, tt->snap_feat_q, sizeof(eng.feat_q));
    engine_init_tt(&eng, 18);
    Rng rng; rng.s = tt->seed;
    RecordedGame rec;
    for (int g = 0; g < tt->games; g++) {
        play_recorded(&eng, &rng, tt->eps, tt->open_min, tt->open_max, &rec);
        /* shuffle positions */
        for (int i = rec.n - 1; i > 0; i--) {
            int j = rng_int(&rng, i + 1);
            u64 tme = rec.me[i]; rec.me[i] = rec.me[j]; rec.me[j] = tme;
            u64 topp = rec.opp[i]; rec.opp[i] = rec.opp[j]; rec.opp[j] = topp;
            int tp = rec.player[i]; rec.player[i] = rec.player[j]; rec.player[j] = tp;
            int te = rec.empties[i]; rec.empties[i] = rec.empties[j]; rec.empties[j] = te;
        }
        for (int i = 0; i < rec.n; i++) {
            double y = rec.player[i] == 0 ? rec.final_diff : -rec.final_diff;
            if (y > 48) y = 48; if (y < -48) y = -48;
            train_update_position(tt, rec.me[i], rec.opp[i], rec.empties[i], y);
        }
    }
    free(eng.tt);
    return NULL;
}

/* ---------- match ---------- */
typedef struct {
    int kind, depth, time_ms, solve, use_patterns, stage_override;
    char str[256];
} Spec;
static int parse_spec(const char *s, Spec *sp) {
    memset(sp, 0, sizeof(*sp));
    snprintf(sp->str, sizeof(sp->str), "%s", s);
    sp->kind = KIND_PATTERN; sp->depth = 7; sp->solve = 14;
    sp->use_patterns = 1; sp->stage_override = -1;
    char buf[256]; snprintf(buf, sizeof(buf), "%s", s);
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        char *eq = strchr(tok, '='); if (!eq) return -1;
        *eq = 0; const char *val = eq + 1;
        if (!strcmp(tok, "kind")) {
            if (!strcmp(val, "pattern")) sp->kind = KIND_PATTERN;
            else if (!strcmp(val, "tiny")) { sp->kind = KIND_TINY; sp->depth = 5; sp->solve = 8; }
            else if (!strcmp(val, "simple")) { sp->kind = KIND_SIMPLE; sp->depth = 6; sp->solve = 8; }
            else return -1;
        }
        else if (!strcmp(tok, "depth")) sp->depth = atoi(val);
        else if (!strcmp(tok, "time")) sp->time_ms = atoi(val);
        else if (!strcmp(tok, "solve")) sp->solve = atoi(val);
        else if (!strcmp(tok, "patterns")) sp->use_patterns = atoi(val);
        else if (!strcmp(tok, "stage")) sp->stage_override = atoi(val);
        else return -1;
    }
    return 0;
}
static void engine_from_spec(Engine *e, const Spec *sp,
                             const int16_t *table, int scale, const int feat_q[]) {
    memset(e, 0, sizeof(*e));
    e->kind = sp->kind; e->depth = sp->depth; e->time_ms = sp->time_ms;
    e->solve = sp->solve; e->use_patterns = sp->use_patterns;
    e->stage_override = sp->stage_override;
    e->table = table; e->scale = scale;
    if (feat_q) memcpy(e->feat_q, feat_q, sizeof(e->feat_q));
    engine_init_tt(e, 20);
}
typedef struct {
    int margin_a; /* A discs - B discs */
    double time_a, time_b; int moves_a, moves_b;
    long nodes_a, nodes_b; double depth_a, depth_b;
} GameResult;

static void play_match_game(Engine *ea, Engine *eb, int a_is_black,
                            const int *opening, int opening_plies, GameResult *res) {
    memset(res, 0, sizeof(*res));
    engine_clear_tt(ea); engine_clear_tt(eb);
    u64 black = START_BLACK, white = START_WHITE;
    int player = 0, passes = 0, ply = 0;
    while (passes < 2) {
        u64 me = player == 0 ? black : white;
        u64 opp = player == 0 ? white : black;
        if (!legal_moves(me, opp)) { passes++; player = 1 - player; ply++; continue; }
        passes = 0;
        int mv;
        if (ply < opening_plies) {
            mv = opening[ply];
            if (mv < 0) { player = 1 - player; ply++; continue; }
        } else {
            int is_a = (player == 0) == (a_is_black != 0);
            Engine *e = is_a ? ea : eb;
            long nodes0 = e->nodes;
            double t0 = now_ms();
            mv = engine_move(e, me, opp);
            double dt = now_ms() - t0;
            if (is_a) { res->time_a += dt; res->moves_a++; res->nodes_a += e->nodes - nodes0; res->depth_a += e->last_depth; }
            else { res->time_b += dt; res->moves_b++; res->nodes_b += e->nodes - nodes0; res->depth_b += e->last_depth; }
        }
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        if (player == 0) { black = nme; white = nopp; }
        else { white = nme; black = nopp; }
        player = 1 - player; ply++;
    }
    int diff = popc(black) - popc(white);
    res->margin_a = a_is_black ? diff : -diff;
}

typedef struct {
    Spec spec_a, spec_b;
    const int16_t *table_a, *table_b; int scale_a, scale_b;
    int feat_q_a[NSTAGE*NFEAT], feat_q_b[NSTAGE*NFEAT];
    int (*openings)[32]; int opening_plies; int ngames;
    GameResult *results;
    atomic_int next;
} MatchJob;
static void *match_thread_main(void *arg) {
    MatchJob *job = arg;
    Engine ea, eb;
    engine_from_spec(&ea, &job->spec_a, job->table_a, job->scale_a, job->feat_q_a);
    engine_from_spec(&eb, &job->spec_b, job->table_b, job->scale_b, job->feat_q_b);
    for (;;) {
        int gi = atomic_fetch_add(&job->next, 1);
        if (gi >= job->ngames) break;
        int pair = gi / 2;
        int a_is_black = (gi % 2 == 0);
        play_match_game(&ea, &eb, a_is_black, job->openings[pair],
                        job->opening_plies, &job->results[gi]);
    }
    free(ea.tt); free(eb.tt);
    return NULL;
}

/* ---------- CLI ---------- */
static const char *get_arg(int argc, char **argv, const char *name, const char *def) {
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], name)) return argv[i+1];
    return def;
}
static int has_flag(int argc, char **argv, const char *name) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], name)) return 1;
    return 0;
}

static int cmd_train(int argc, char **argv) {
    int rounds = atoi(get_arg(argc, argv, "--rounds", "10"));
    int games_per_round = atoi(get_arg(argc, argv, "--games-per-round", "4000"));
    int threads = atoi(get_arg(argc, argv, "--threads", "4"));
    int depth_first = atoi(get_arg(argc, argv, "--depth-first", "4"));
    int depth = atoi(get_arg(argc, argv, "--depth", "5"));
    int teacher_first = atoi(get_arg(argc, argv, "--teacher-first-rounds", "1"));
    int solve = atoi(get_arg(argc, argv, "--solve", "10"));
    double eps0 = atof(get_arg(argc, argv, "--eps", "0.15"));
    double eps_decay = atof(get_arg(argc, argv, "--eps-decay", "0.9"));
    double eps_min = atof(get_arg(argc, argv, "--eps-min", "0.03"));
    double lr0 = atof(get_arg(argc, argv, "--lr", "0.01"));
    double lr_decay = atof(get_arg(argc, argv, "--lr-decay", "0.95"));
    double l2 = atof(get_arg(argc, argv, "--l2", "0"));
    int opt_mode = !strcmp(get_arg(argc, argv, "--opt", "adam"), "adagrad") ? OPT_ADAGRAD : OPT_ADAM;
    int open_min = atoi(get_arg(argc, argv, "--open-min", "6"));
    int open_max = atoi(get_arg(argc, argv, "--open-max", "14"));
    u64 seed = strtoull(get_arg(argc, argv, "--seed", "12345"), NULL, 10);
    int round_offset = atoi(get_arg(argc, argv, "--round-offset", "0"));
    long games_offset = atol(get_arg(argc, argv, "--games-offset", "0"));
    const char *init = get_arg(argc, argv, "--init", "");
    const char *out = get_arg(argc, argv, "--out", "weights");
    const char *holdout_path = get_arg(argc, argv, "--holdout", "");

    int NW = NSTAGE * CANON_PER_STAGE;
    float *W = calloc(NW, sizeof(float));
    float *m = calloc(NW, sizeof(float));
    float *v = calloc(NW, sizeof(float));
    uint32_t *cnt = calloc(NW, sizeof(uint32_t));
    float feat[NSTAGE*NFEAT] = {0}, feat_m[NSTAGE*NFEAT] = {0}, feat_v[NSTAGE*NFEAT] = {0};
    uint32_t feat_cnt[NSTAGE*NFEAT] = {0};
    for (int st = 0; st < NSTAGE; st++) {
        feat[st*NFEAT+0] = 0.3f; feat[st*NFEAT+1] = 0.05f;
        feat[st*NFEAT+2] = (float[]){0,0,0.1f,0.3f,0.7f}[st];
        feat[st*NFEAT+3] = 0;
    }
    if (init[0]) {
        if (load_float_weights(init, W, feat)) { fprintf(stderr, "cannot load init %s\n", init); return 1; }
        printf("{\"event\":\"init\",\"path\":\"%s\"}\n", init); fflush(stdout);
    }
    HoldPos *hp = NULL; int nhp = 0;
    if (holdout_path[0]) hp = load_holdout(holdout_path, &nhp);

    long total_games = games_offset;
    double t_start = now_ms();
    for (int round = 0; round < rounds; round++) {
        int gr = round_offset + round;
        int teacher = (gr < teacher_first) ? KIND_TINY : KIND_PATTERN;
        int use_depth = (gr < teacher_first) ? depth_first : depth;
        double eps = eps0 * pow(eps_decay, gr); if (eps < eps_min) eps = eps_min;
        double lr = lr0 * pow(lr_decay, gr);
        /* snapshot for pattern teacher */
        int16_t *snap = NULL; int snap_feat_q[NSTAGE*NFEAT] = {0};
        if (teacher == KIND_PATTERN) {
            snap = expand_float(W, 256);
            for (int i = 0; i < NSTAGE*NFEAT; i++) snap_feat_q[i] = (int)lround(feat[i] * 256);
        }
        TrainThread *tts = calloc(threads, sizeof(TrainThread));
        pthread_t *ths = calloc(threads, sizeof(pthread_t));
        for (int t = 0; t < threads; t++) {
            TrainThread *tt = &tts[t];
            tt->games = games_per_round / threads + (t < games_per_round % threads ? 1 : 0);
            tt->depth = use_depth; tt->solve = solve; tt->teacher = teacher;
            tt->eps = eps; tt->lr = lr; tt->l2 = l2; tt->opt_mode = opt_mode;
            tt->open_min = open_min; tt->open_max = open_max;
            tt->seed = seed + (u64)gr * 1000003ULL + (u64)t * 7919ULL;
            tt->snap_table = snap;
            memcpy(tt->snap_feat_q, snap_feat_q, sizeof(snap_feat_q));
            tt->W = malloc(NW*sizeof(float)); memcpy(tt->W, W, NW*sizeof(float));
            tt->m = malloc(NW*sizeof(float)); memcpy(tt->m, m, NW*sizeof(float));
            tt->v = malloc(NW*sizeof(float)); memcpy(tt->v, v, NW*sizeof(float));
            tt->cnt = malloc(NW*sizeof(uint32_t)); memcpy(tt->cnt, cnt, NW*sizeof(uint32_t));
            memcpy(tt->feat, feat, sizeof(feat));
            memcpy(tt->feat_m, feat_m, sizeof(feat_m));
            memcpy(tt->feat_v, feat_v, sizeof(feat_v));
            memcpy(tt->feat_cnt, feat_cnt, sizeof(feat_cnt));
        }
        double rt0 = now_ms();
        for (int t = 0; t < threads; t++) pthread_create(&ths[t], NULL, train_thread_main, &tts[t]);
        for (int t = 0; t < threads; t++) pthread_join(ths[t], NULL);
        double round_sec = (now_ms() - rt0) / 1000.0;
        /* average local weights + optimizer state */
        memset(W, 0, NW*sizeof(float)); memset(m, 0, NW*sizeof(float));
        memset(v, 0, NW*sizeof(float)); memset(cnt, 0, NW*sizeof(uint32_t));
        memset(feat, 0, sizeof(feat)); memset(feat_m, 0, sizeof(feat_m));
        memset(feat_v, 0, sizeof(feat_v)); memset(feat_cnt, 0, sizeof(feat_cnt));
        long positions = 0; double sse = 0;
        for (int t = 0; t < threads; t++) {
            positions += tts[t].positions; sse += tts[t].sse;
            for (int i = 0; i < NW; i++) {
                W[i] += tts[t].W[i] / threads;
                m[i] += tts[t].m[i] / threads;
                v[i] += tts[t].v[i] / threads;
                cnt[i] += tts[t].cnt[i] / threads;
            }
            for (int i = 0; i < NSTAGE*NFEAT; i++) {
                feat[i] += tts[t].feat[i] / threads;
                feat_m[i] += tts[t].feat_m[i] / threads;
                feat_v[i] += tts[t].feat_v[i] / threads;
                feat_cnt[i] += tts[t].feat_cnt[i] / threads;
            }
            free(tts[t].W); free(tts[t].m); free(tts[t].v); free(tts[t].cnt);
        }
        free(tts); free(ths); free(snap);
        double maxabs = 0;
        for (int i = 0; i < NW; i++) {
            if (W[i] > 45) W[i] = 45; if (W[i] < -45) W[i] = -45;
            double a = fabs(W[i]); if (a > maxabs) maxabs = a;
        }
        total_games += games_per_round;
        char path[512];
        snprintf(path, sizeof(path), "%s_r%d.bin", out, gr);
        save_float_weights(path, W, feat);
        snprintf(path, sizeof(path), "%s_latest.bin", out);
        save_float_weights(path, W, feat);
        double mae=0, rmse=0, corr=0, signacc=0;
        if (hp) validate_float(W, feat, hp, nhp, &mae, &rmse, &corr, &signacc);
        printf("{\"event\":\"round\",\"round\":%d,\"teacher\":\"%s\",\"depth\":%d,"
               "\"eps\":%.4f,\"lr\":%.6f,\"games_round\":%d,\"games_total\":%ld,"
               "\"positions\":%ld,\"train_rmse\":%.3f,\"round_sec\":%.2f,"
               "\"elapsed_sec\":%.2f,\"maxabs_w\":%.3f,"
               "\"holdout_mae\":%.3f,\"holdout_rmse\":%.3f,\"holdout_corr\":%.4f,"
               "\"holdout_signacc\":%.4f,\"feat_mob\":[%.3f,%.3f,%.3f,%.3f,%.3f],"
               "\"feat_disc\":[%.3f,%.3f,%.3f,%.3f,%.3f]}\n",
               gr, teacher==KIND_TINY?"tiny":"pattern", use_depth, eps, lr,
               games_per_round, total_games, positions,
               positions?sqrt(sse/positions):0, round_sec,
               (now_ms()-t_start)/1000.0, maxabs, mae, rmse, corr, signacc,
               feat[0],feat[4],feat[8],feat[12],feat[16],
               feat[2],feat[6],feat[10],feat[14],feat[18]);
        fflush(stdout);
    }
    return 0;
}

static int cmd_match(int argc, char **argv) {
    Spec sa, sb;
    if (parse_spec(get_arg(argc, argv, "--a", "kind=pattern,time=50"), &sa) ||
        parse_spec(get_arg(argc, argv, "--b", "kind=tiny"), &sb)) {
        fprintf(stderr, "bad spec\n"); return 1;
    }
    int games = atoi(get_arg(argc, argv, "--games", "40"));
    int opening_plies = atoi(get_arg(argc, argv, "--opening", "6"));
    u64 seed = strtoull(get_arg(argc, argv, "--seed", "12345"), NULL, 10);
    int threads = atoi(get_arg(argc, argv, "--threads", "1"));
    const char *params = get_arg(argc, argv, "--params", "params.bin");
    const char *params_a = get_arg(argc, argv, "--params-a", params);
    const char *params_b = get_arg(argc, argv, "--params-b", params);
    const char *name = get_arg(argc, argv, "--name", "match");
    const char *out = get_arg(argc, argv, "--out", "");
    if (games % 2) { fprintf(stderr, "games must be even (paired)\n"); return 1; }
    int16_t *table_a = NULL, *table_b = NULL;
    int scale_a = 1, scale_b = 1;
    int feat_q_a[NSTAGE*NFEAT] = {0}, feat_q_b[NSTAGE*NFEAT] = {0};
    long file_bytes = 0;
    if (sa.kind == KIND_PATTERN) {
        if (load_quantized(params_a, &table_a, &scale_a, feat_q_a, &file_bytes)) {
            fprintf(stderr, "cannot load params %s\n", params_a); return 1;
        }
    }
    if (sb.kind == KIND_PATTERN) {
        if (load_quantized(params_b, &table_b, &scale_b, feat_q_b, &file_bytes)) {
            fprintf(stderr, "cannot load params %s\n", params_b); return 1;
        }
    }
    int scale = scale_a;
    int pairs = games / 2;
    int (*openings)[32] = calloc(pairs, sizeof(*openings));
    Rng rng; rng.s = seed;
    for (int p = 0; p < pairs; p++) {
        u64 black = START_BLACK, white = START_WHITE; int player = 0;
        for (int ply = 0; ply < opening_plies; ply++) {
            u64 me = player==0?black:white, opp = player==0?white:black;
            u64 moves = legal_moves(me, opp);
            if (!moves) { openings[p][ply] = -1; player = 1-player; continue; }
            int list[32], nm = 0; u64 mm = moves;
            while (mm) { list[nm++] = __builtin_ctzll(mm); mm &= mm-1; }
            int mv = list[rng_int(&rng, nm)];
            openings[p][ply] = mv;
            u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
            if (player==0) { black=nme; white=nopp; } else { white=nme; black=nopp; }
            player = 1-player;
        }
    }
    MatchJob job; memset(&job, 0, sizeof(job));
    job.spec_a = sa; job.spec_b = sb;
    job.table_a = table_a; job.table_b = table_b;
    job.scale_a = scale_a; job.scale_b = scale_b;
    memcpy(job.feat_q_a, feat_q_a, sizeof(feat_q_a));
    memcpy(job.feat_q_b, feat_q_b, sizeof(feat_q_b));
    job.openings = openings; job.opening_plies = opening_plies; job.ngames = games;
    job.results = calloc(games, sizeof(GameResult));
    atomic_init(&job.next, 0);
    double t0 = now_ms();
    if (threads <= 1) {
        match_thread_main(&job);
    } else {
        pthread_t *ths = calloc(threads, sizeof(pthread_t));
        for (int t = 0; t < threads; t++) pthread_create(&ths[t], NULL, match_thread_main, &job);
        for (int t = 0; t < threads; t++) pthread_join(ths[t], NULL);
        free(ths);
    }
    double elapsed = (now_ms() - t0) / 1000.0;
    int W=0,D=0,L=0; double margin_sum=0, ta=0, tb=0, da=0, db=0;
    long na=0, nb=0; int ma=0, mb=0;
    for (int i = 0; i < games; i++) {
        GameResult *r = &job.results[i];
        if (r->margin_a > 0) W++; else if (r->margin_a < 0) L++; else D++;
        margin_sum += r->margin_a;
        ta += r->time_a; tb += r->time_b; ma += r->moves_a; mb += r->moves_b;
        na += r->nodes_a; nb += r->nodes_b; da += r->depth_a; db += r->depth_b;
    }
    double score = (W + 0.5*D) / games;
    char buf[8192]; int off = 0;
    off += snprintf(buf+off, sizeof(buf)-off,
        "{\"name\":\"%s\",\"a\":\"%s\",\"b\":\"%s\",\"params_a\":\"%s\",\"params_b\":\"%s\",\"games\":%d,\"pairs\":%d,"
        "\"opening_plies\":%d,\"seed\":%llu,\"threads\":%d,\"param_bytes\":%d,"
        "\"params_file_bytes\":%ld,\"scale\":%d,"
        "\"wins_a\":%d,\"draws\":%d,\"losses_a\":%d,\"score_a\":%.4f,"
        "\"avg_margin_a\":%.2f,\"ms_per_move_a\":%.2f,\"ms_per_move_b\":%.2f,"
        "\"nodes_per_move_a\":%ld,\"nodes_per_move_b\":%ld,"
        "\"avg_depth_a\":%.2f,\"avg_depth_b\":%.2f,\"elapsed_sec\":%.2f,\"margins_a\":[",
        name, sa.str, sb.str, params_a, params_b, games, pairs, opening_plies,
        (unsigned long long)seed, threads, PARAM_BYTES, file_bytes, scale,
        W, D, L, score, margin_sum/games,
        ma?ta/ma:0, mb?tb/mb:0, ma?na/ma:0, mb?nb/mb:0,
        ma?da/ma:0, mb?db/mb:0, elapsed);
    for (int i = 0; i < games; i++)
        off += snprintf(buf+off, sizeof(buf)-off, "%s%d", i?",":"", job.results[i].margin_a);
    off += snprintf(buf+off, sizeof(buf)-off, "]}\n");
    fputs(buf, stdout); fflush(stdout);
    if (out[0]) { FILE *f = fopen(out, "w"); if (f) { fputs(buf, f); fclose(f); } }
    return 0;
}

int main(int argc, char **argv) {
    init_patterns();
    init_weight_masks();
    init_bc();
    if (argc < 2) { fprintf(stderr, "usage: othello <info|perft|bench|gen-holdout|train|validate|quantize|match>\n"); return 1; }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "info")) {
        printf("{\"instances\":%d,\"canon_per_stage\":%d,\"full_per_stage\":%d,"
               "\"param_bytes\":%d,\"file_bytes\":%d,\"types\":[", NINST,
               CANON_PER_STAGE, FULL_PER_STAGE, PARAM_BYTES, PARAM_BYTES+2);
        const char *tn[NTYPE] = {"line_edge8","line_second8","line_inner8","diag8","diag7","diag6","diag5","diag4","corner3x3"};
        for (int t = 0; t < NTYPE; t++)
            printf("%s{\"name\":\"%s\",\"canon\":%d,\"full\":%d}", t?",":"", tn[t],
                   TYPE_CANON_CNT[t], SHAPE_SIZE[TYPE_SHAPE[t]]);
        printf("]}\n");
        return 0;
    }
    if (!strcmp(cmd, "perft")) {
        int depth = atoi(get_arg(argc, argv, "--depth", "8"));
        double t0 = now_ms();
        long n = perft(START_BLACK, START_WHITE, depth);
        printf("{\"perft_depth\":%d,\"nodes\":%ld,\"ms\":%.1f}\n", depth, n, now_ms()-t0);
        return 0;
    }
    if (!strcmp(cmd, "bench")) {
        const char *params = get_arg(argc, argv, "--params", "");
        /* midgame position: 12 random plies seed 42 */
        Rng rng; rng.s = 42;
        u64 black = START_BLACK, white = START_WHITE; int player = 0;
        for (int ply = 0; ply < 12; ply++) {
            u64 me = player==0?black:white, opp = player==0?white:black;
            u64 moves = legal_moves(me, opp);
            int list[32], nm=0; u64 mm=moves;
            while (mm) { list[nm++]=__builtin_ctzll(mm); mm&=mm-1; }
            int mv = list[rng_int(&rng, nm)];
            u64 nme,nopp; apply_move(me,opp,mv,&nme,&nopp);
            if (player==0){black=nme;white=nopp;}else{white=nme;black=nopp;}
            player=1-player;
        }
        u64 me = player==0?black:white, opp = player==0?white:black;
        int empties = 64 - popc(me|opp);
        int16_t *table=NULL; int scale=1; int feat_q[NSTAGE*NFEAT]={0};
        Engine e; memset(&e,0,sizeof(e));
        e.stage_override=-1; e.use_patterns=1; e.solve=14;
        if (params[0]) {
            if (load_quantized(params,&table,&scale,feat_q,NULL)) { fprintf(stderr,"bad params\n"); return 1; }
            e.kind=KIND_PATTERN; e.table=table; e.scale=scale;
            memcpy(e.feat_q,feat_q,sizeof(feat_q));
        } else e.kind = KIND_TINY;
        engine_init_tt(&e,20);
        printf("{\"bench_empties\":%d,\"kind\":\"%s\",\"depths\":[", empties,
               e.kind==KIND_PATTERN?"pattern":"tiny");
        for (int depth = 5; depth <= 10; depth++) {
            engine_clear_tt(&e); e.nodes=0; e.time_ms=0; e.depth=depth; e.solve=0;
            double t0=now_ms();
            int mv = engine_move(&e, me, opp);
            double ms = now_ms()-t0;
            printf("%s{\"depth\":%d,\"move\":%d,\"nodes\":%ld,\"ms\":%.2f,\"knps\":%.0f}",
                   depth>5?",":"", depth, mv, e.nodes, ms, ms>0?e.nodes/ms:0);
            fflush(stdout);
        }
        printf("]}\n");
        return 0;
    }
    if (!strcmp(cmd, "gen-holdout")) {
        int games = atoi(get_arg(argc, argv, "--games", "1000"));
        int depth = atoi(get_arg(argc, argv, "--depth", "4"));
        double eps = atof(get_arg(argc, argv, "--eps", "0.1"));
        u64 seed = strtoull(get_arg(argc, argv, "--seed", "999"), NULL, 10);
        const char *out = get_arg(argc, argv, "--out", "holdout.bin");
        Engine e; memset(&e,0,sizeof(e));
        e.kind=KIND_TINY; e.depth=depth; e.solve=10; e.stage_override=-1;
        engine_init_tt(&e,18);
        Rng rng; rng.s = seed;
        FILE *f = fopen(out,"wb"); if(!f){perror("out");return 1;}
        long total=0; double t0=now_ms();
        RecordedGame rec;
        for (int g=0; g<games; g++) {
            play_recorded(&e,&rng,eps,6,14,&rec);
            for (int i=0;i<rec.n;i++) {
                HoldPos hp; hp.me=rec.me[i]; hp.opp=rec.opp[i];
                hp.label=(int8_t)(rec.player[i]==0?rec.final_diff:-rec.final_diff);
                hp.empties=(int8_t)rec.empties[i];
                fwrite(&hp,sizeof(hp),1,f); total++;
            }
        }
        fclose(f);
        printf("{\"holdout_games\":%d,\"positions\":%ld,\"sec\":%.2f,\"out\":\"%s\"}\n",
               games,total,(now_ms()-t0)/1000.0,out);
        return 0;
    }
    if (!strcmp(cmd, "validate")) {
        const char *wp = get_arg(argc,argv,"--weights","");
        const char *hp_path = get_arg(argc,argv,"--holdout","holdout.bin");
        float *W=malloc(NSTAGE*CANON_PER_STAGE*sizeof(float));
        float feat[NSTAGE*NFEAT];
        if (load_float_weights(wp,W,feat)) { fprintf(stderr,"bad weights\n"); return 1; }
        int n=0; HoldPos *hp=load_holdout(hp_path,&n);
        if(!hp){fprintf(stderr,"bad holdout\n");return 1;}
        double mae,rmse,corr,signacc;
        validate_float(W,feat,hp,n,&mae,&rmse,&corr,&signacc);
        printf("{\"n\":%d,\"mae\":%.3f,\"rmse\":%.3f,\"corr\":%.4f,\"signacc\":%.4f,\"by_stage\":[",n,mae,rmse,corr,signacc);
        for (int st=0;st<NSTAGE;st++) {
            HoldPos *sub=malloc(n*sizeof(HoldPos)); int sn=0;
            for(int i=0;i<n;i++) if(stage_of(hp[i].empties)==st) sub[sn++]=hp[i];
            double a,r,c,s; validate_float(W,feat,sub,sn,&a,&r,&c,&s);
            printf("%s{\"stage\":%d,\"n\":%d,\"mae\":%.3f,\"rmse\":%.3f,\"corr\":%.4f,\"signacc\":%.4f}",
                   st?",":"",st,sn,a,r,c,s);
            free(sub);
        }
        printf("],\"feat\":[");
        for(int st=0;st<NSTAGE;st++)
            printf("%s[%.3f,%.3f,%.3f,%.3f]",st?",":"",feat[st*4],feat[st*4+1],feat[st*4+2],feat[st*4+3]);
        printf("]}\n");
        return 0;
    }
    if (!strcmp(cmd, "quantize")) {
        const char *wp = get_arg(argc,argv,"--weights","");
        const char *hp_path = get_arg(argc,argv,"--holdout","");
        const char *out = get_arg(argc,argv,"--out","params.bin");
        int force_scale = atoi(get_arg(argc,argv,"--scale","0"));
        float *W=malloc(NSTAGE*CANON_PER_STAGE*sizeof(float));
        float feat[NSTAGE*NFEAT];
        if (load_float_weights(wp,W,feat)) { fprintf(stderr,"bad weights\n"); return 1; }
        int n=0; HoldPos *hp=NULL;
        if (hp_path[0]) hp=load_holdout(hp_path,&n);
        double fmae=0,frmse=0,fcorr=0,fsign=0;
        if (hp) validate_float(W,feat,hp,n,&fmae,&frmse,&fcorr,&fsign);
        int best_scale=force_scale; double best_rmse=1e18;
        float *Wq=malloc(NSTAGE*CANON_PER_STAGE*sizeof(float));
        if (!force_scale) {
            for (int S=1;S<=32;S++) {
                for(int i=0;i<NSTAGE*CANON_PER_STAGE;i++){
                    long q=lround(W[i]*S); if(q>127)q=127; if(q<-127)q=-127;
                    Wq[i]=(float)q/S;
                }
                float fq[NSTAGE*NFEAT];
                for(int i=0;i<NSTAGE*NFEAT;i++){
                    long q=lround(feat[i]*S); if(q>127)q=127; if(q<-127)q=-127;
                    fq[i]=(float)q/S;
                }
                double a,r,c,s;
                if (hp) { validate_float(Wq,fq,hp,n,&a,&r,&c,&s); }
                else { /* weight-space rmse */
                    double sse=0; for(int i=0;i<NSTAGE*CANON_PER_STAGE;i++){double d=Wq[i]-W[i];sse+=d*d;}
                    r=sqrt(sse/(NSTAGE*CANON_PER_STAGE));
                }
                if (r<best_rmse){best_rmse=r;best_scale=S;}
            }
        }
        int clipped=0; double maxabs=0;
        if (save_quantized(out,W,feat,best_scale,&clipped,&maxabs)) { fprintf(stderr,"cannot save\n"); return 1; }
        /* quantized holdout metrics at chosen scale */
        double qmae=0,qrmse=0,qcorr=0,qsign=0;
        if (hp) {
            for(int i=0;i<NSTAGE*CANON_PER_STAGE;i++){
                long q=lround(W[i]*best_scale); if(q>127)q=127; if(q<-127)q=-127;
                Wq[i]=(float)q/best_scale;
            }
            float fq[NSTAGE*NFEAT];
            for(int i=0;i<NSTAGE*NFEAT;i++){
                long q=lround(feat[i]*best_scale); if(q>127)q=127; if(q<-127)q=-127;
                fq[i]=(float)q/best_scale;
            }
            validate_float(Wq,fq,hp,n,&qmae,&qrmse,&qcorr,&qsign);
        }
        printf("{\"scale\":%d,\"param_bytes\":%d,\"file_bytes\":%d,\"clipped\":%d,"
               "\"maxabs_w\":%.3f,\"float_holdout_rmse\":%.3f,\"quant_holdout_rmse\":%.3f,"
               "\"float_holdout_mae\":%.3f,\"quant_holdout_mae\":%.3f,"
               "\"float_signacc\":%.4f,\"quant_signacc\":%.4f,\"out\":\"%s\"}\n",
               best_scale,PARAM_BYTES,PARAM_BYTES+2,clipped,maxabs,
               frmse,qrmse,fmae,qmae,fsign,qsign,out);
        return 0;
    }

    if (!strcmp(cmd, "selftest-search")) {
        const char *params = get_arg(argc,argv,"--params","smoke_params.bin");
        int depth = atoi(get_arg(argc,argv,"--depth","7"));
        int npos = atoi(get_arg(argc,argv,"--positions","40"));
        int16_t *table=NULL; int scale=1; int feat_q[NSTAGE*NFEAT]={0};
        if (load_quantized(params,&table,&scale,feat_q,NULL)) return 1;
        int mismatches=0, checked=0;
        const char *kindsel = get_arg(argc,argv,"--kind","both");
        int kind_lo = !strcmp(kindsel,"tiny")?1:0;
        int kind_hi = !strcmp(kindsel,"pattern")?1:2;
        for (int kind=kind_lo; kind<kind_hi; kind++) {
            Rng rng; rng.s = 4242;
            for (int p=0;p<npos;p++) {
                u64 black=START_BLACK, white=START_WHITE; int player=0;
                int plies = 10 + rng_int(&rng,20);
                for (int ply=0;ply<plies;ply++) {
                    u64 me=player==0?black:white, opp=player==0?white:black;
                    u64 moves=legal_moves(me,opp);
                    if(!moves){player=1-player;continue;}
                    int list[32],nm=0; u64 mm=moves;
                    while(mm){list[nm++]=__builtin_ctzll(mm);mm&=mm-1;}
                    int mv=list[rng_int(&rng,nm)];
                    u64 nme,nopp; apply_move(me,opp,mv,&nme,&nopp);
                    if(player==0){black=nme;white=nopp;}else{white=nme;black=nopp;}
                    player=1-player;
                }
                u64 me=player==0?black:white, opp=player==0?white:black;
                if(!legal_moves(me,opp)) continue;
                int empties=64-popc(me|opp);
                Engine e; memset(&e,0,sizeof(e));
                e.kind = kind==0?KIND_PATTERN:KIND_TINY;
                e.table=table; e.scale=scale; e.use_patterns=1; e.stage_override=-1;
                memcpy(e.feat_q,feat_q,sizeof(feat_q));
                engine_init_tt(&e,20);
                int v_fast = negamax(&e,me,opp,empties,depth,-INFV,INFV);
                int v_plain = plain_negamax(&e,me,opp,empties,depth,-INFV,INFV);
                checked++;
                if (v_fast!=v_plain){ mismatches++;
                    printf("{\"mismatch\":1,\"kind\":%d,\"pos\":%d,\"fast\":%d,\"plain\":%d}\n",kind,p,v_fast,v_plain); }
                free(e.tt);
            }
        }
        printf("{\"selftest_search\":1,\"depth\":%d,\"checked\":%d,\"mismatches\":%d}\n",depth,checked,mismatches);
        return mismatches?2:0;
    }
    if (!strcmp(cmd, "train")) return cmd_train(argc, argv);
    if (!strcmp(cmd, "match")) return cmd_match(argc, argv);

    if (!strcmp(cmd, "move")) {
        Spec sp;
        if (parse_spec(get_arg(argc,argv,"--spec","kind=tiny"), &sp)) return 1;
        u64 black = strtoull(get_arg(argc,argv,"--black","0"), NULL, 0);
        u64 white = strtoull(get_arg(argc,argv,"--white","0"), NULL, 0);
        int player = atoi(get_arg(argc,argv,"--player","0"));
        const char *params = get_arg(argc,argv,"--params","");
        int16_t *table=NULL; int scale=1; int feat_q[NSTAGE*NFEAT]={0};
        if (sp.kind==KIND_PATTERN && params[0])
            if (load_quantized(params,&table,&scale,feat_q,NULL)) return 1;
        Engine e; engine_from_spec(&e,&sp,table,scale,feat_q);
        u64 me = player==0?black:white, opp = player==0?white:black;
        int empties = 64-popc(me|opp);
        int eval = eval_engine(&e,me,opp,empties,-1);
        int mv = legal_moves(me,opp) ? engine_move(&e,me,opp) : -1;
        printf("{\"move\":%d,\"eval\":%d,\"empties\":%d,\"nodes\":%ld}\n",mv,eval,empties,e.nodes);
        return 0;
    }
    fprintf(stderr, "unknown command %s\n", cmd);
    return 1;
}
