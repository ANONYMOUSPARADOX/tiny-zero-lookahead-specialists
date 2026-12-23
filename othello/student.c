/* Zero-lookahead Othello student: distill pattern teacher search scores
   into one forward evaluation per legal move, argmax, no search, no solve.
   Student = pattern table (subset of teacher types plus corner6/edge6)
   + small MLP over 44 rich per-move features.
   Teacher code reused by inclusion; its main is renamed away. */
#define main orig_main
#include "../../tiny-engine-method/othello/othello.c"
#undef main

#define NF 44
#define NTYPES_S 11
static const int CANON_S[NTYPES_S] = {1640,1640,1640,1640,560,182,65,20,5096,200,182};
/* types 0..8 teacher, 9 corner6, 10 edge6 */

typedef struct { int type; int len; int cells[9]; } SInst;
static SInst SINST[64];
static int NSINST = 0;
static int16_t *custom_pos[2];
static int8_t *custom_sign[2];

static void build_custom_canon(int which, const int perm[6]) {
    int n = 729;
    custom_pos[which] = malloc(n * sizeof(int16_t));
    custom_sign[which] = malloc(n * sizeof(int8_t));
    int *rep = malloc(n*sizeof(int)), *sgn = malloc(n*sizeof(int));
    int *forced = calloc(n, sizeof(int));
    for (int idx = 0; idx < n; idx++) {
        int dig[6], tmp = idx;
        for (int i = 5; i >= 0; i--) { dig[i] = tmp % 3; tmp /= 3; }
        int best = idx, best_sign = 1;
        for (int tr = 0; tr < 4; tr++) {
            int d2[6];
            for (int i = 0; i < 6; i++) {
                int src = (tr == 0 || tr == 2) ? i : perm[i];
                int d = dig[src];
                if (tr >= 2 && d) d = 3 - d;
                d2[i] = d;
            }
            int j = 0; for (int i = 0; i < 6; i++) j = j*3 + d2[i];
            int sign = tr >= 2 ? -1 : 1;
            if (j < best) { best = j; best_sign = sign; }
            else if (j == best && sign != best_sign) forced[idx] = 1;
        }
        rep[idx] = best; sgn[idx] = best_sign;
    }
    int *rep_forced = calloc(n, sizeof(int));
    for (int i = 0; i < n; i++) if (forced[i]) rep_forced[rep[i]] = 1;
    int *pos_of_rep = malloc(n*sizeof(int));
    for (int i = 0; i < n; i++) pos_of_rep[i] = -1;
    int cnt = 0;
    for (int i = 0; i < n; i++) if (rep[i] == i && !rep_forced[i]) pos_of_rep[i] = cnt++;
    for (int i = 0; i < n; i++) {
        if (rep_forced[rep[i]]) { custom_pos[which][i] = -1; custom_sign[which][i] = 0; }
        else { custom_pos[which][i] = (int16_t)pos_of_rep[rep[i]];
               custom_sign[which][i] = (int8_t)sgn[i]; }
    }
    if (cnt != CANON_S[9 + which]) {
        fprintf(stderr, "custom canon mismatch type %d cnt %d\n", 9+which, cnt);
        exit(1);
    }
    free(rep); free(sgn); free(forced); free(rep_forced); free(pos_of_rep);
}

static void init_student_instances(void) {
    static int done = 0; if (done) return; done = 1;
    for (int i = 0; i < NINST; i++) {
        SINST[NSINST].type = INST[i].type;
        SINST[NSINST].len = INST[i].len;
        for (int j = 0; j < INST[i].len; j++) SINST[NSINST].cells[j] = INST[i].cells[j];
        NSINST++;
    }
    const int perm_corner6[6] = {0,2,1,4,3,5};
    const int perm_edge6[6] = {5,4,3,2,1,0};
    build_custom_canon(0, perm_corner6);
    build_custom_canon(1, perm_edge6);
    const int corners[4][4] = {{0,0,1,1},{0,7,1,-1},{7,0,-1,1},{7,7,-1,-1}};
    const int offs[6][2] = {{0,0},{0,1},{1,0},{0,2},{2,0},{1,1}};
    for (int i = 0; i < 4; i++) {
        SInst *in = &SINST[NSINST++];
        in->type = 9; in->len = 6;
        for (int j = 0; j < 6; j++)
            in->cells[j] = (corners[i][0] + corners[i][2]*offs[j][0])*8
                         + (corners[i][1] + corners[i][3]*offs[j][1]);
    }
    /* edge6 segments: top, bottom, left, right, starts 0 and 2 */
    for (int e = 0; e < 4; e++) for (int s = 0; s < 2; s++) {
        SInst *in = &SINST[NSINST++];
        in->type = 10; in->len = 6;
        for (int j = 0; j < 6; j++) {
            int p = s*2 + j;
            if (e == 0) in->cells[j] = p;
            else if (e == 1) in->cells[j] = 56 + p;
            else if (e == 2) in->cells[j] = p*8;
            else in->cells[j] = p*8 + 7;
        }
    }
}

/* canonical pos/sign of one instance on board (me to move perspective
   is NOT assumed; me/opp are the two colours as given) */
static inline void inst_pos_sign(const SInst *in, u64 me, u64 opp,
                                 int *pos_out, int *sign_out) {
    int idx = 0;
    for (int i = 0; i < in->len; i++) {
        int c = in->cells[i];
        idx = idx*3 + (int)((me >> c) & 1ULL) + 2*(int)((opp >> c) & 1ULL);
    }
    if (in->type < 9) {
        int shape = TYPE_SHAPE[in->type];
        *pos_out = shape_pos[shape][idx];
        *sign_out = shape_sign[shape][idx];
    } else {
        int w = in->type - 9;
        *pos_out = custom_pos[w][idx];
        *sign_out = custom_sign[w][idx];
    }
}

/* ---------- rich per-move features ---------- */
static const int CORNERS[4] = {0, 7, 56, 63};
static const int XSQR[4] = {9, 14, 49, 54};
static const int CSQR[4][2] = {{1,8},{6,15},{48,57},{55,62}};

static int frontier_count(u64 discs, u64 empty) {
    return popc(discs & dilate(empty));
}
static int stable_approx(u64 discs) {
    u64 marked = 0;
    for (int i = 0; i < 4; i++) {
        int cr = CORNERS[i] / 8, cc = CORNERS[i] % 8;
        if (!((discs >> CORNERS[i]) & 1ULL)) continue;
        int dr = cr == 0 ? 1 : -1, dc = cc == 0 ? 1 : -1;
        for (int k = 0; k < 8; k++) {
            int sq = cr*8 + cc + dc*k;
            if (!((discs >> sq) & 1ULL)) break;
            marked |= 1ULL << sq;
        }
        for (int k = 0; k < 8; k++) {
            int sq = (cr + dr*k)*8 + cc;
            if (!((discs >> sq) & 1ULL)) break;
            marked |= 1ULL << sq;
        }
    }
    return popc(marked);
}
static void empty_regions(u64 empty, int *odd_out, int *largest_out, int *nreg_out) {
    int odd = 0, largest = 0, nreg = 0;
    u64 rest = empty;
    while (rest) {
        int start = __builtin_ctzll(rest);
        u64 region = 1ULL << start, frontier = region;
        while (frontier) {
            u64 grown = frontier;
            grown |= (frontier & NOT_H) << 1;
            grown |= (frontier & NOT_A) >> 1;
            grown |= frontier << 8;
            grown |= frontier >> 8;
            grown &= empty;
            frontier = grown & ~region;
            region |= grown;
        }
        int sz = popc(region);
        if (sz & 1) odd++;
        if (sz > largest) largest = sz;
        nreg++;
        rest &= ~region;
    }
    *odd_out = odd; *largest_out = largest; *nreg_out = nreg;
}

/* features for move mv by me against opp; board after move is
   (nme = mover discs, nopp = opponent discs) */
static void compute_features(u64 me, u64 opp, int mv, float x[NF]) {
    u64 nme, nopp;
    apply_move(me, opp, mv, &nme, &nopp);
    u64 empty = ~(nme | nopp);
    int empties = popc(empty);
    float ef = empties / 64.0f;
    int disc_diff = popc(nme) - popc(nopp);
    int disc_before = popc(me) - popc(opp);
    int flips = popc(flips_for(me, opp, mv));
    u64 opp_moves = legal_moves(nopp, nme);
    u64 my_next = legal_moves(nme, nopp);
    int opp_mob = popc(opp_moves), my_mob = popc(my_next);
    int pot_me = popc(empty & dilate(nopp));
    int pot_opp = popc(empty & dilate(nme));
    int my_front = frontier_count(nme, empty);
    int opp_front = frontier_count(nopp, empty);
    int corner_diff = 0, corner_empty = 0;
    int my_corner_next = 0, opp_corner = 0;
    int x_diff = 0, c_diff = 0, xc_mine = 0;
    for (int i = 0; i < 4; i++) {
        int c = CORNERS[i];
        if ((nme >> c) & 1ULL) {
            corner_diff++;
            if ((nme >> XSQR[i]) & 1ULL) xc_mine++;
            for (int j = 0; j < 2; j++) if ((nme >> CSQR[i][j]) & 1ULL) xc_mine++;
        } else if ((nopp >> c) & 1ULL) {
            corner_diff--;
        } else {
            corner_empty++;
            if ((nme >> XSQR[i]) & 1ULL) x_diff--;
            if ((nopp >> XSQR[i]) & 1ULL) x_diff++;
            for (int j = 0; j < 2; j++) {
                if ((nme >> CSQR[i][j]) & 1ULL) c_diff--;
                if ((nopp >> CSQR[i][j]) & 1ULL) c_diff++;
            }
            if ((my_next >> c) & 1ULL) my_corner_next++;
            if ((opp_moves >> c) & 1ULL) opp_corner++;
        }
    }
    u64 edge_mask = 0xFF818181818181FFULL;
    int edge_diff = popc(nme & edge_mask) - popc(nopp & edge_mask);
    int edge_empty = popc(empty & edge_mask);
    int stable_diff = stable_approx(nme) - stable_approx(nopp);
    int pos_sum = 0;
    for (int i = 0; i < 64; i++) {
        if ((nme >> i) & 1ULL) pos_sum += WEIGHTS64[i];
        else if ((nopp >> i) & 1ULL) pos_sum -= WEIGHTS64[i];
    }
    int mr = mv / 8, mc = mv % 8;
    int is_corner = (mr==0||mr==7) && (mc==0||mc==7);
    int is_x = (mr==1||mr==6) && (mc==1||mc==6);
    int is_c = ((mr==0||mr==7) && (mc==1||mc==6)) || ((mc==0||mc==7) && (mr==1||mr==6));
    int is_edge = (mr==0||mr==7||mc==0||mc==7) && !is_corner;
    u64 my_moves_before = legal_moves(me, opp);
    int corner_access_gain = 0;
    for (int i = 0; i < 4; i++)
        if (((my_next >> CORNERS[i]) & 1ULL) && !((my_moves_before >> CORNERS[i]) & 1ULL))
            corner_access_gain = 1;
    int odd_reg, largest_reg, nreg;
    empty_regions(empty, &odd_reg, &largest_reg, &nreg);
    int internal_empty = popc(empty & ~dilate(nme | nopp));
    int corner_zone_diff = 0;
    for (int i = 0; i < 4; i++) {
        int cr = CORNERS[i]/8, cc = CORNERS[i]%8;
        int dr = cr==0?1:-1, dc = cc==0?1:-1;
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
            int sq = (cr+dr*a)*8 + cc+dc*b;
            if ((nme >> sq) & 1ULL) corner_zone_diff++;
            else if ((nopp >> sq) & 1ULL) corner_zone_diff--;
        }
    }
    x[0] = ef;
    x[1] = ef * ef;
    x[2] = disc_diff / 64.0f;
    x[3] = disc_diff / 64.0f * (1.0f - ef);
    x[4] = flips / 12.0f;
    x[5] = opp_mob / 20.0f;
    x[6] = my_mob / 20.0f;
    x[7] = (my_mob - opp_mob) / 20.0f;
    x[8] = (pot_me - pot_opp) / 20.0f;
    x[9] = (opp_front - my_front) / 32.0f;
    x[10] = corner_diff / 4.0f;
    x[11] = my_corner_next / 4.0f;
    x[12] = opp_corner / 4.0f;
    x[13] = (my_corner_next - opp_corner) / 4.0f;
    x[14] = my_corner_next >= 2 ? 1.0f : 0.0f;
    x[15] = opp_corner >= 2 ? 1.0f : 0.0f;
    x[16] = opp_mob == 0 ? 1.0f : 0.0f;
    x[17] = opp_mob == 1 ? 1.0f : 0.0f;
    x[18] = my_mob == 0 ? 1.0f : 0.0f;
    x[19] = x_diff / 4.0f;
    x[20] = c_diff / 8.0f;
    x[21] = xc_mine / 12.0f;
    x[22] = edge_diff / 28.0f;
    x[23] = stable_diff / 32.0f;
    x[24] = pos_sum / 500.0f;
    x[25] = WEIGHTS64[mv] / 120.0f;
    x[26] = is_corner ? 1.0f : 0.0f;
    x[27] = is_x ? 1.0f : 0.0f;
    x[28] = is_c ? 1.0f : 0.0f;
    x[29] = is_edge ? 1.0f : 0.0f;
    x[30] = corner_access_gain ? 1.0f : 0.0f;
    x[31] = (empties & 1) ? 1.0f : 0.0f;
    x[32] = odd_reg / 8.0f;
    x[33] = largest_reg / 64.0f;
    x[34] = internal_empty / 32.0f;
    x[35] = corner_zone_diff / 36.0f;
    x[36] = edge_empty / 28.0f;
    x[37] = opp_front / 32.0f;
    x[38] = my_front / 32.0f;
    x[39] = (float)(my_mob - opp_mob) / (float)(my_mob + opp_mob + 1);
    x[40] = pot_opp / 20.0f;
    x[41] = pot_me / 20.0f;
    x[42] = corner_empty / 4.0f;
    x[43] = disc_before / 64.0f;
}

/* ---------- student model ---------- */
typedef struct {
    int H, ngroups, perstage, npat;
    int type_included[NTYPES_S];
    int type_offset[NTYPES_S];
    int group_of_empties[65];
    float *pat;      /* npat */
    float *W1;       /* H x NF */
    float *b1;       /* H */
    float *W2;       /* H */
    float b2;
} Student;

static int load_student(const char *path, Student *st) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open student %s\n", path); return -1; }
    char magic[6];
    if (fread(magic, 1, 6, f) != 6 || memcmp(magic, "STU1\0\0", 6)) {
        fprintf(stderr, "bad student magic %s\n", path); fclose(f); return -1;
    }
    int hdr[4];
    if (fread(hdr, sizeof(int), 4, f) != 4) { fclose(f); return -1; }
    st->H = hdr[0]; st->ngroups = hdr[1]; st->perstage = hdr[2]; st->npat = hdr[3];
    if (fread(st->type_included, sizeof(int), NTYPES_S, f) != NTYPES_S) { fclose(f); return -1; }
    if (fread(st->type_offset, sizeof(int), NTYPES_S, f) != NTYPES_S) { fclose(f); return -1; }
    if (fread(st->group_of_empties, sizeof(int), 65, f) != 65) { fclose(f); return -1; }
    st->pat = malloc(sizeof(float) * (st->npat > 0 ? st->npat : 1));
    st->W1 = malloc(sizeof(float) * st->H * NF);
    st->b1 = malloc(sizeof(float) * st->H);
    st->W2 = malloc(sizeof(float) * st->H);
    if (st->npat > 0 && fread(st->pat, sizeof(float), st->npat, f) != (size_t)st->npat) { fclose(f); return -1; }
    if (fread(st->W1, sizeof(float), st->H * NF, f) != (size_t)(st->H * NF)) { fclose(f); return -1; }
    if (fread(st->b1, sizeof(float), st->H, f) != (size_t)st->H) { fclose(f); return -1; }
    if (fread(st->W2, sizeof(float), st->H, f) != (size_t)st->H) { fclose(f); return -1; }
    if (fread(&st->b2, sizeof(float), 1, f) != 1) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

/* one forward evaluation of a candidate move; no search */
static float student_score_move(Student *st, u64 me, u64 opp, int mv) {
    u64 nme, nopp;
    apply_move(me, opp, mv, &nme, &nopp);
    int empties = 64 - popc(nme | nopp);
    int group = st->group_of_empties[empties];
    double sum = st->b2;
    for (int i = 0; i < NSINST; i++) {
        const SInst *in = &SINST[i];
        if (!st->type_included[in->type]) continue;
        int pos, sign;
        inst_pos_sign(in, nme, nopp, &pos, &sign);
        if (pos >= 0)
            sum += sign * st->pat[group * st->perstage + st->type_offset[in->type] + pos];
    }
    float x[NF];
    compute_features(me, opp, mv, x);
    for (int h = 0; h < st->H; h++) {
        double a = st->b1[h];
        const float *w = st->W1 + h * NF;
        for (int j = 0; j < NF; j++) a += w[j] * x[j];
        sum += st->W2[h] * tanh(a);
    }
    return (float)sum;
}
static int student_move(Student *st, u64 me, u64 opp) {
    u64 moves = legal_moves(me, opp);
    int best = -1; float bestv = -1e30f;
    while (moves) {
        int mv = __builtin_ctzll(moves); moves &= moves - 1;
        float v = student_score_move(st, me, opp, mv);
        if (v > bestv) { bestv = v; best = mv; }
    }
    return best;
}

/* ---------- dataset generation with teacher labels ---------- */
typedef struct { u64 me, opp; } Pos;
static Pos *pool = NULL;
static long pool_n = 0, pool_cap = 0;
static void pool_add(u64 me, u64 opp) {
    if (!legal_moves(me, opp)) return;
    if (pool_n >= pool_cap) {
        pool_cap = pool_cap ? pool_cap * 2 : 65536;
        pool = realloc(pool, pool_cap * sizeof(Pos));
    }
    pool[pool_n].me = me; pool[pool_n].opp = opp; pool_n++;
}

static Engine teacher_engine;
static int16_t *teacher_table = NULL;
static int teacher_scale = 13;
static int teacher_feat_q[NSTAGE*NFEAT];
static void init_teacher(const char *params) {
    if (load_quantized(params, &teacher_table, &teacher_scale, teacher_feat_q, NULL)) {
        fprintf(stderr, "cannot load teacher params %s\n", params); exit(1);
    }
}
static void make_engine(Engine *e, int kind, int depth, int solve, int time_ms) {
    memset(e, 0, sizeof(*e));
    e->kind = kind; e->depth = depth; e->solve = solve; e->time_ms = time_ms;
    e->use_patterns = 1; e->stage_override = -1;
    e->table = teacher_table; e->scale = teacher_scale;
    memcpy(e->feat_q, teacher_feat_q, sizeof(e->feat_q));
    engine_init_tt(e, 20);
}
static void make_engine_tt(Engine *e, int kind, int depth, int solve, int time_ms, int tt_bits) {
    make_engine(e, kind, depth, solve, time_ms);
    free(e->tt); engine_init_tt(e, tt_bits);
}

/* exact teacher score per legal move at fixed depth (solve if few empties).
   Returns nmoves, fills moves[] and scores[] in teacher units (scale 13). */
static int teacher_label(Engine *e, u64 me, u64 opp, int depth, int solve,
                         int *moves_out, int *scores_out) {
    int empties = 64 - popc(me | opp);
    int d = (solve > 0 && empties <= solve) ? empties : depth;
    if (d < 1) d = 1;
    u64 moves = legal_moves(me, opp);
    int nm = 0;
    e->abort = 0; e->time_ms = 0;
    while (moves) {
        int mv = __builtin_ctzll(moves); moves &= moves - 1;
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        int val;
        if (empties - 1 == 0) val = terminal_value(e, nme, nopp);
        else val = -negamax(e, nopp, nme, empties - 1, d - 1, -INFV, INFV);
        moves_out[nm] = mv; scores_out[nm] = val; nm++;
    }
    return nm;
}

/* fast labeling: root alpha-beta gives exact best score and upper bounds
   for other moves; moves whose bound is within margin of best are
   re-searched exactly (TT warm). exact_out[k]=1 if score is exact. */
static int teacher_label_fast(Engine *e, u64 me, u64 opp, int depth, int solve,
                              int margin_units, int *moves_out, int *scores_out,
                              int *exact_out) {
    int empties = 64 - popc(me | opp);
    int d = (solve > 0 && empties <= solve) ? empties : depth;
    if (d < 1) d = 1;
    u64 moves = legal_moves(me, opp);
    int mv_list[32], hint[32], nm = 0;
    while (moves) {
        int mv = __builtin_ctzll(moves); moves &= moves - 1;
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        mv_list[nm] = mv;
        hint[nm] = -eval_engine(e, nopp, nme, empties - 1, -1);
        nm++;
    }
    for (int i = 1; i < nm; i++) {
        int mv = mv_list[i], h = hint[i], j = i - 1;
        while (j >= 0 && hint[j] < h) { mv_list[j+1] = mv_list[j]; hint[j+1] = hint[j]; j--; }
        mv_list[j+1] = mv; hint[j+1] = h;
    }
    e->abort = 0; e->time_ms = 0;
    engine_clear_tt(e);
    int alpha = -INFV;
    for (int i = 0; i < nm; i++) {
        int mv = mv_list[i];
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        int val;
        if (empties - 1 == 0) val = terminal_value(e, nme, nopp);
        else val = -negamax(e, nopp, nme, empties - 1, d - 1, -INFV, -alpha);
        moves_out[i] = mv; scores_out[i] = val;
        exact_out[i] = (val > alpha) ? 1 : 0;
        if (val > alpha) alpha = val;
    }
    int best = alpha;
    engine_clear_tt(e);
    for (int i = 0; i < nm; i++) {
        if (exact_out[i]) continue;
        if (scores_out[i] < best - margin_units) continue;
        int mv = moves_out[i];
        u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
        int val;
        if (empties - 1 == 0) val = terminal_value(e, nme, nopp);
        else val = -negamax(e, nopp, nme, empties - 1, d - 1, -INFV, INFV);
        scores_out[i] = val; exact_out[i] = 1;
    }
    return nm;
}

typedef struct {
    Pos *pos; long n; int depth, solve;
    const char *out; int shard, nshard;
    long written;
} LabelJob;
static void *label_thread(void *arg) {
    LabelJob *job = arg;
    Engine e; make_engine_tt(&e, KIND_PATTERN, job->depth, job->solve, 0, 18);
    char path[1024];
    snprintf(path, sizeof(path), "%s.part%d", job->out, job->shard);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    long start = job->n * job->shard / job->nshard;
    long end = job->n * (job->shard + 1) / job->nshard;
    for (long i = start; i < end; i++) {
        u64 me = job->pos[i].me, opp = job->pos[i].opp;
        int moves[32], scores[32], exact[32];
        int nm = teacher_label_fast(&e, me, opp, job->depth, job->solve,
                                    4 * 13, moves, scores, exact);
        if (nm == 0) continue;
        int empties = 64 - popc(me | opp);
        uint8_t hdr[4] = {(uint8_t)empties, (uint8_t)nm, 0, 0};
        fwrite(hdr, 1, 4, f);
        for (int k = 0; k < nm; k++) {
            int16_t y = (int16_t)scores[k];
            uint8_t mvb = (uint8_t)moves[k];
            uint8_t exb = (uint8_t)exact[k];
            fwrite(&mvb, 1, 1, f);
            fwrite(&exb, 1, 1, f);
            fwrite(&y, sizeof(int16_t), 1, f);
            float x[NF]; compute_features(me, opp, moves[k], x);
            int8_t xq[NF];
            for (int j = 0; j < NF; j++) {
                long q = lround(x[j] * 64.0);
                if (q > 127) q = 127; if (q < -127) q = -127;
                xq[j] = (int8_t)q;
            }
            fwrite(xq, 1, NF, f);
            u64 nme, nopp; apply_move(me, opp, moves[k], &nme, &nopp);
            int16_t poss[64]; int8_t signs[64];
            for (int s = 0; s < NSINST; s++) {
                int pos, sign;
                inst_pos_sign(&SINST[s], nme, nopp, &pos, &sign);
                poss[s] = (int16_t)pos; signs[s] = (int8_t)sign;
            }
            fwrite(poss, sizeof(int16_t), NSINST, f);
            fwrite(signs, 1, NSINST, f);
        }
        job->written++;
    }
    fclose(f);
    free(e.tt);
    return NULL;
}

static void write_dataset(Pos *pos, long n, int depth, int solve,
                          const char *out, int threads) {
    LabelJob *jobs = calloc(threads, sizeof(LabelJob));
    pthread_t *ths = calloc(threads, sizeof(pthread_t));
    double t0 = now_ms();
    for (int t = 0; t < threads; t++) {
        jobs[t].pos = pos; jobs[t].n = n; jobs[t].depth = depth;
        jobs[t].solve = solve; jobs[t].out = out;
        jobs[t].shard = t; jobs[t].nshard = threads;
        pthread_create(&ths[t], NULL, label_thread, &jobs[t]);
    }
    long written = 0;
    for (int t = 0; t < threads; t++) { pthread_join(ths[t], NULL); written += jobs[t].written; }
    /* concatenate shards with header */
    FILE *f = fopen(out, "wb");
    if (!f) { perror(out); exit(1); }
    fwrite("OTHD1", 1, 5, f);
    int32_t hdr[3] = {(int32_t)written, NF, NSINST};
    fwrite(hdr, sizeof(int32_t), 3, f);
    for (int t = 0; t < threads; t++) {
        char path[1024]; snprintf(path, sizeof(path), "%s.part%d", out, t);
        FILE *g = fopen(path, "rb");
        char buf[65536]; size_t r;
        while ((r = fread(buf, 1, sizeof(buf), g)) > 0) fwrite(buf, 1, r, f);
        fclose(g); remove(path);
    }
    fclose(f);
    printf("{\"dataset\":\"%s\",\"positions\":%ld,\"depth\":%d,\"solve\":%d,\"sec\":%.2f}\n",
           out, written, depth, solve, (now_ms()-t0)/1000.0);
    fflush(stdout);
    free(jobs); free(ths);
}

/* play generation games, fill pool */
static void gen_pool_init(long target_pool, u64 seed) {
    Rng rng; rng.s = seed;
    Engine pat, simple;
    make_engine(&pat, KIND_PATTERN, 3, 10, 0);
    make_engine(&simple, KIND_SIMPLE, 4, 8, 0);
    long games = 0;
    while (pool_n < target_pool) {
        int mode = rng_int(&rng, 3);
        double eps = mode == 2 ? 0.35 : (mode == 1 ? 0.10 : 0.12);
        int opening = 6 + rng_int(&rng, 5);
        u64 black = START_BLACK, white = START_WHITE;
        int player = 0, passes = 0, ply = 0;
        while (passes < 2) {
            u64 me = player == 0 ? black : white;
            u64 opp = player == 0 ? white : black;
            u64 moves = legal_moves(me, opp);
            if (!moves) { passes++; player = 1-player; ply++; continue; }
            passes = 0;
            if (ply >= opening && rng_double(&rng) < 0.55) pool_add(me, opp);
            int mv;
            if (ply < opening || rng_double(&rng) < eps) {
                int list[32], nm = 0; u64 mm = moves;
                while (mm) { list[nm++] = __builtin_ctzll(mm); mm &= mm-1; }
                mv = list[rng_int(&rng, nm)];
            } else if (mode == 1 && player == 1) {
                mv = engine_move(&simple, me, opp);
            } else {
                mv = engine_move(&pat, me, opp);
            }
            u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
            if (player == 0) { black = nme; white = nopp; }
            else { white = nme; black = nopp; }
            player = 1-player; ply++;
        }
        games++;
    }
    printf("{\"gen_pool\":\"init\",\"games\":%ld,\"pool\":%ld}\n", games, pool_n);
    fflush(stdout);
    free(pat.tt); free(simple.tt);
}

static void gen_pool_dagger(Student *st, long target_pool, u64 seed) {
    Rng rng; rng.s = seed;
    Engine pat, simple, greedy;
    make_engine(&pat, KIND_PATTERN, 4, 10, 0);
    make_engine(&simple, KIND_SIMPLE, 6, 8, 0);
    make_engine(&greedy, KIND_TINY, 1, 0, 0);
    long games = 0;
    while (pool_n < target_pool) {
        int opp_kind = games % 4; /* 0 simple6, 1 pattern d4, 2 greedy, 3 self */
        int student_black = (games / 4) % 2 == 0;
        int opening = 6;
        u64 black = START_BLACK, white = START_WHITE;
        int player = 0, passes = 0, ply = 0;
        while (passes < 2) {
            u64 me = player == 0 ? black : white;
            u64 opp = player == 0 ? white : black;
            u64 moves = legal_moves(me, opp);
            if (!moves) { passes++; player = 1-player; ply++; continue; }
            passes = 0;
            int is_student = opp_kind == 3 || ((player == 0) == (student_black != 0));
            if (ply >= opening && is_student) pool_add(me, opp);
            int mv;
            if (ply < opening) {
                int list[32], nm = 0; u64 mm = moves;
                while (mm) { list[nm++] = __builtin_ctzll(mm); mm &= mm-1; }
                mv = list[rng_int(&rng, nm)];
            } else if (is_student) {
                if (rng_double(&rng) < 0.05) {
                    int list[32], nm = 0; u64 mm = moves;
                    while (mm) { list[nm++] = __builtin_ctzll(mm); mm &= mm-1; }
                    mv = list[rng_int(&rng, nm)];
                } else mv = student_move(st, me, opp);
            } else if (opp_kind == 0) mv = engine_move(&simple, me, opp);
            else if (opp_kind == 1) mv = engine_move(&pat, me, opp);
            else mv = engine_move(&greedy, me, opp);
            u64 nme, nopp; apply_move(me, opp, mv, &nme, &nopp);
            if (player == 0) { black = nme; white = nopp; }
            else { white = nme; black = nopp; }
            player = 1-player; ply++;
        }
        games++;
    }
    printf("{\"gen_pool\":\"dagger\",\"games\":%ld,\"pool\":%ld}\n", games, pool_n);
    fflush(stdout);
    free(pat.tt); free(simple.tt); free(greedy.tt);
}

static Pos *select_pool(long n, u64 seed, long *out_n) {
    Rng rng; rng.s = seed;
    for (long i = pool_n - 1; i > 0; i--) {
        long j = rng_next(&rng) % (u64)(i + 1);
        Pos t = pool[i]; pool[i] = pool[j]; pool[j] = t;
    }
    if (n > pool_n) n = pool_n;
    /* empties distribution report */
    long bins[6] = {0,0,0,0,0,0};
    for (long i = 0; i < n; i++) {
        int e = 64 - popc(pool[i].me | pool[i].opp);
        bins[e >= 45 ? 0 : e >= 35 ? 1 : e >= 25 ? 2 : e >= 15 ? 3 : e >= 8 ? 4 : 5]++;
    }
    printf("{\"selected\":%ld,\"empties_bins_45_35_25_15_8_0\":[%ld,%ld,%ld,%ld,%ld,%ld]}\n",
           n, bins[0], bins[1], bins[2], bins[3], bins[4], bins[5]);
    fflush(stdout);
    *out_n = n;
    return pool;
}

/* ---------- match: student (A) vs spec opponent (B) ---------- */
static int cmd_match_student(int argc, char **argv) {
    const char *stu_path = get_arg(argc, argv, "--student", "");
    const char *opp_spec_s = get_arg(argc, argv, "--opp", "kind=simple,depth=6,solve=8");
    int games = atoi(get_arg(argc, argv, "--games", "40"));
    int opening_plies = atoi(get_arg(argc, argv, "--opening", "6"));
    u64 seed = strtoull(get_arg(argc, argv, "--seed", "12345"), NULL, 10);
    const char *name = get_arg(argc, argv, "--name", "match");
    const char *out = get_arg(argc, argv, "--out", "");
    Student st;
    if (load_student(stu_path, &st)) return 1;
    Spec sp;
    if (parse_spec(opp_spec_s, &sp)) { fprintf(stderr, "bad opp spec\n"); return 1; }
    Engine opp;
    make_engine(&opp, sp.kind, sp.depth, sp.solve, sp.time_ms);
    opp.use_patterns = sp.use_patterns; opp.stage_override = sp.stage_override;
    int pairs = games / 2;
    int (*openings)[32] = calloc(pairs, sizeof(*openings));
    Rng rng; rng.s = seed;
    for (int p = 0; p < pairs; p++) {
        u64 black = START_BLACK, white = START_WHITE; int player = 0;
        for (int ply = 0; ply < opening_plies; ply++) {
            u64 me = player==0?black:white, opp2 = player==0?white:black;
            u64 moves = legal_moves(me, opp2);
            if (!moves) { openings[p][ply] = -1; player = 1-player; continue; }
            int list[32], nm = 0; u64 mm = moves;
            while (mm) { list[nm++] = __builtin_ctzll(mm); mm &= mm-1; }
            int mv = list[rng_int(&rng, nm)];
            openings[p][ply] = mv;
            u64 nme, nopp; apply_move(me, opp2, mv, &nme, &nopp);
            if (player == 0) { black = nme; white = nopp; }
            else { white = nme; black = nopp; }
            player = 1-player;
        }
    }
    int W = 0, D = 0, L = 0;
    double margin_sum = 0, time_a = 0, time_b = 0;
    int moves_a = 0, moves_b = 0;
    int *margins = calloc(games, sizeof(int));
    double t_start = now_ms();
    for (int gi = 0; gi < games; gi++) {
        int pair = gi / 2;
        int a_is_black = (gi % 2 == 0);
        engine_clear_tt(&opp);
        u64 black = START_BLACK, white = START_WHITE;
        int player = 0, passes = 0, ply = 0;
        while (passes < 2) {
            u64 me = player == 0 ? black : white;
            u64 opp2 = player == 0 ? white : black;
            if (!legal_moves(me, opp2)) { passes++; player = 1-player; ply++; continue; }
            passes = 0;
            int mv;
            if (ply < opening_plies) {
                mv = openings[pair][ply];
                if (mv < 0) { player = 1-player; ply++; continue; }
            } else {
                int is_a = (player == 0) == (a_is_black != 0);
                double t0 = now_ms();
                mv = is_a ? student_move(&st, me, opp2) : engine_move(&opp, me, opp2);
                double dt = now_ms() - t0;
                if (is_a) { time_a += dt; moves_a++; }
                else { time_b += dt; moves_b++; }
            }
            u64 nme, nopp; apply_move(me, opp2, mv, &nme, &nopp);
            if (player == 0) { black = nme; white = nopp; }
            else { white = nme; black = nopp; }
            player = 1-player; ply++;
        }
        int diff = popc(black) - popc(white);
        int margin_a = a_is_black ? diff : -diff;
        margins[gi] = margin_a;
        margin_sum += margin_a;
        if (margin_a > 0) W++; else if (margin_a < 0) L++; else D++;
    }
    double score = (W + 0.5*D) / games;
    char buf[8192]; int off = 0;
    off += snprintf(buf+off, sizeof(buf)-off,
        "{\"name\":\"%s\",\"student\":\"%s\",\"opp\":\"%s\",\"games\":%d,\"pairs\":%d,"
        "\"opening_plies\":%d,\"seed\":%llu,\"wins_a\":%d,\"draws\":%d,\"losses_a\":%d,"
        "\"score_a\":%.4f,\"avg_margin_a\":%.2f,\"ms_per_move_a\":%.3f,\"ms_per_move_b\":%.2f,"
        "\"elapsed_sec\":%.2f,\"margins_a\":[",
        name, stu_path, opp_spec_s, games, pairs, opening_plies,
        (unsigned long long)seed, W, D, L, score, margin_sum/games,
        moves_a ? time_a/moves_a : 0, moves_b ? time_b/moves_b : 0,
        (now_ms()-t_start)/1000.0);
    for (int i = 0; i < games; i++)
        off += snprintf(buf+off, sizeof(buf)-off, "%s%d", i?",":"", margins[i]);
    off += snprintf(buf+off, sizeof(buf)-off, "]}\n");
    fputs(buf, stdout); fflush(stdout);
    if (out[0]) { FILE *f = fopen(out, "w"); if (f) { fputs(buf, f); fclose(f); } }
    return 0;
}

int main(int argc, char **argv) {
    init_patterns();
    init_weight_masks();
    init_bc();
    init_student_instances();
    if (argc < 2) {
        fprintf(stderr, "usage: student <info|gen|match>\n");
        return 1;
    }
    const char *cmd = argv[1];
    const char *params = get_arg(argc, argv, "--params",
        "../../tiny-engine-method/othello/params.bin");
    if (!strcmp(cmd, "info")) {
        printf("{\"instances\":%d,\"nf\":%d,\"canon\":[", NSINST, NF);
        for (int t = 0; t < NTYPES_S; t++) printf("%s%d", t?",":"", CANON_S[t]);
        printf("],\"inst_types\":[");
        for (int i = 0; i < NSINST; i++) printf("%s%d", i?",":"", SINST[i].type);
        printf("]}\n");
        return 0;
    }
    if (!strcmp(cmd, "gen")) {
        init_teacher(params);
        const char *mode = get_arg(argc, argv, "--mode", "init");
        long positions = atol(get_arg(argc, argv, "--positions", "26000"));
        u64 seed = strtoull(get_arg(argc, argv, "--seed", "777"), NULL, 10);
        int depth = atoi(get_arg(argc, argv, "--depth", "6"));
        int solve = atoi(get_arg(argc, argv, "--solve", "12"));
        int threads = atoi(get_arg(argc, argv, "--threads", "2"));
        const char *out = get_arg(argc, argv, "--out", "data/init.bin");
        long pool_target = positions * 2 + 5000;
        if (!strcmp(mode, "dagger")) {
            Student st;
            if (load_student(get_arg(argc, argv, "--student", ""), &st)) return 1;
            gen_pool_dagger(&st, pool_target, seed);
        } else {
            gen_pool_init(pool_target, seed);
        }
        long n = 0;
        Pos *sel = select_pool(positions, seed + 99991, &n);
        write_dataset(sel, n, depth, solve, out, threads);
        return 0;
    }
    if (!strcmp(cmd, "match")) {
        init_teacher(params);
        return cmd_match_student(argc, argv);
    }
    fprintf(stderr, "unknown command %s\n", cmd);
    return 1;
}
