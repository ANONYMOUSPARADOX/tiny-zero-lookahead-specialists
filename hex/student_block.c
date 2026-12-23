/* ================= DISTILLATION BLOCK (added) =================
 * Zero-lookahead student: per-move feature vector (NF=40, normalized by
 * fixed hand scales in code, not learned parameters) scored by a 1-hidden
 * layer MLP, argmax over legal moves. Optional learned pattern scalar
 * table (378 entries) added to the MLP score. Weights loaded from a
 * binary file written by train.py; float32 and INT8 versions supported.
 * Feature extraction here is the single code path used both by data
 * generation and by the student engine.
 */
#define NF 40
static float clipf(double x, double lo, double hi) {
    return (float)(x < lo ? lo : x > hi ? hi : x);
}
/* Features for `move` by `player`. me0/opp0/eval0 are the before-move
 * infos and evaluation from player perspective. Fills f[NF]. */
static void move_features(const int8_t *b_in, int player, int move,
                          const PInfo *me0, const PInfo *opp0, double eval0,
                          float *f) {
    int8_t b[CELLS]; memcpy(b, b_in, CELLS);
    EvalCfg cfg = default_cfg(); cfg.use_crit = 1;
    int stone = player + 1;
    int r = move / N, c = move % N;
    int ex_me = me0->ds[move] + me0->dg[move] - 1 - me0->d;
    int ex_opp = opp0->ds[move] + opp0->dg[move] - 1 - opp0->d;
    if (ex_me < 0) ex_me = 0; if (ex_opp < 0) ex_opp = 0;
    int own_nb[6], opp_nb[6], n_own = 0, n_opp = 0, n_emp = 0;
    for (int k = 0; k < NBC[move]; k++) {
        int nb = NB[move][k];
        if (b[nb] == stone) own_nb[n_own++] = nb;
        else if (b[nb] != 0) opp_nb[n_opp++] = nb;
        else n_emp++;
    }
    int bridge_own = 0, bridge_opp = 0;
    for (int a = 0; a < n_own; a++) for (int bb = a + 1; bb < n_own; bb++) {
        int adj = 0;
        for (int k = 0; k < NBC[own_nb[a]]; k++) if (NB[own_nb[a]][k] == own_nb[bb]) adj = 1;
        if (!adj) bridge_own++;
    }
    for (int a = 0; a < n_opp; a++) for (int bb = a + 1; bb < n_opp; bb++) {
        int adj = 0;
        for (int k = 0; k < NBC[opp_nb[a]]; k++) if (NB[opp_nb[a]][k] == opp_nb[bb]) adj = 1;
        if (!adj) bridge_opp++;
    }
    int empties = 0;
    for (int i = 0; i < CELLS; i++) if (b[i] == 0) empties++;
    int own_edge = player == 0 ? (r < 8 - r ? r : 8 - r) : (c < 8 - c ? c : 8 - c);
    int opp_edge = player == 0 ? (c < 8 - c ? c : 8 - c) : (r < 8 - r ? r : 8 - r);
    /* after-move infos */
    b[move] = (int8_t)stone;
    PInfo opp1, me1;
    double eval_after = -evaluate(b, 1 - player, &cfg, &opp1, &me1);
    b[move] = 0;
    f[0]  = clipf((opp0->d - me0->d) / 3.0, -3, 3);
    f[1]  = clipf((opp0->dv - me0->dv) / 3.0, -3, 3);
    f[2]  = clipf((opp0->sd - me0->sd) / 3.0, -3, 3);
    f[3]  = clipf((me0->d > 12 ? 12 : me0->d) / 9.0, 0, 1.5);
    f[4]  = clipf((opp0->d > 12 ? 12 : opp0->d) / 9.0, 0, 1.5);
    f[5]  = empties / 81.0f;
    f[6]  = clipf(ex_me / 3.0, 0, 2);
    f[7]  = clipf(ex_opp / 3.0, 0, 2);
    f[8]  = ex_me == 0 ? 1.0f : 0.0f;
    f[9]  = ex_opp == 0 ? 1.0f : 0.0f;
    f[10] = clipf((me0->ds[move] > 12 ? 12 : me0->ds[move]) / 9.0, 0, 1.5);
    f[11] = clipf((me0->dg[move] > 12 ? 12 : me0->dg[move]) / 9.0, 0, 1.5);
    f[12] = clipf((opp0->ds[move] > 12 ? 12 : opp0->ds[move]) / 9.0, 0, 1.5);
    f[13] = clipf((opp0->dg[move] > 12 ? 12 : opp0->dg[move]) / 9.0, 0, 1.5);
    f[14] = n_own / 6.0f;
    f[15] = n_opp / 6.0f;
    f[16] = clipf(bridge_own / 3.0, 0, 2);
    f[17] = clipf(bridge_opp / 3.0, 0, 2);
    f[18] = 1.0f - (abs(r - 4) + abs(c - 4)) / 8.0f;
    f[19] = own_edge / 4.0f;
    f[20] = opp_edge / 4.0f;
    f[21] = n_emp / 6.0f;
    f[22] = clipf(eval_after, -8, 8) / 3.0f;
    f[23] = clipf(eval_after - eval0, -4, 4) / 3.0f;
    f[24] = clipf((opp1.d - me1.d) / 3.0, -3, 3);
    f[25] = clipf((opp1.dv - me1.dv) / 3.0, -3, 3);
    f[26] = clipf((opp1.sd - me1.sd) / 3.0, -3, 3);
    f[27] = clipf((me1.d > 12 ? 12 : me1.d) / 9.0, 0, 1.5);
    f[28] = clipf((opp1.d > 12 ? 12 : opp1.d) / 9.0, 0, 1.5);
    f[29] = clipf((me1.bridges - opp1.bridges) / 4.0, -2, 2);
    f[30] = clipf(me1.bridges / 4.0, 0, 2);
    f[31] = clipf(opp1.bridges / 4.0, 0, 2);
    f[32] = clipf(me1.win_cells / 6.0, 0, 2);
    f[33] = clipf(opp1.win_cells / 6.0, 0, 2);
    f[34] = me1.dv == 0 ? 1.0f : 0.0f;
    f[35] = opp1.dv == 0 ? 1.0f : 0.0f;
    f[36] = me1.crit == 1 ? 1.0f : 0.0f;
    f[37] = opp1.crit == 1 ? 1.0f : 0.0f;
    f[38] = clipf(me0->d - me1.d, -2, 2);
    f[39] = (opp0->d == 1 && ex_opp == 0) ? 1.0f : 0.0f;
}
/* Teacher: tinyS depth 4 (16 root candidates, as in tinyS_move).
 * Pass 1 is the normal alpha-window search, which gives the exact score
 * for the chosen move and upper bounds for the rest. Pass 2 re-searches
 * with alpha = best-1.2 every candidate whose bound is within 1.2 of
 * the best score, so competitive scores above best-1.2 are exact; clearly
 * losing candidates keep their upper bound (true score is lower, soft
 * target mass at temperature 0.35 is negligible either way).
 * Fills cand_score[81] (valid only where cand_flag), returns chosen
 * move, *value_out = its exact score. */
static int teacher_move(const int8_t *b_in, int player, double *cand_score,
                        int8_t *cand_flag, double *value_out) {
    EvalCfg cfg = default_cfg();
    int8_t b[CELLS]; memcpy(b, b_in, CELLS);
    memset(cand_flag, 0, CELLS);
    int moves[20];
    int nm = gen_candidates(b, player, &cfg, 16, moves);
    int best = moves[0]; double bs = -1e18, alpha = -1e18;
    for (int i = 0; i < nm; i++) {
        int mv = moves[i];
        b[mv] = (int8_t)(player + 1);
        double s = connected_through(b, player, mv) ? 10000
            : -negamax(b, 1 - player, 3, -1e18, -alpha, &cfg, 1, mv);
        b[mv] = 0;
        cand_score[mv] = s; cand_flag[mv] = 1;
        if (s > bs) { bs = s; best = mv; }
        if (s > alpha) alpha = s;
    }
    for (int i = 0; i < nm; i++) {
        int mv = moves[i];
        if (mv == best || cand_score[mv] <= bs - 1.2) continue;
        b[mv] = (int8_t)(player + 1);
        cand_score[mv] = connected_through(b, player, mv) ? 10000
            : -negamax(b, 1 - player, 3, -1e18, -(bs - 1.2), &cfg, 1, mv);
        b[mv] = 0;
    }
    *value_out = bs;
    return best;
}
/* ---- student weights ---- */
typedef struct {
    int loaded, H, use_pat, is_int8;
    float residual; /* coefficient on clipped eval_after feature*3 */
    float *W1, *b1, *W2, b2, *pat;
} Student;
static Student students[2];
static float f16_to_f32(uint16_t h) {
    int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
    double v;
    if (exp == 0) v = ldexp(frac / 1024.0, -14);
    else if (exp == 31) v = frac ? NAN : INFINITY;
    else v = ldexp(1.0 + frac / 1024.0, exp - 15);
    return (float)(sign ? -v : v);
}
static void student_load(int slot, const char *path) {
    Student *s = &students[slot];
    if (s->loaded) return;
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open student weights %s\n", path); exit(1); }
    char magic[4]; if (fread(magic, 1, 4, f) != 4) exit(1);
    int32_t hdr[4]; if (fread(hdr, 4, 4, f) != 4) exit(1);
    /* hdr: NF, H, use_pat, is_int8 ; then float residual */
    if (hdr[0] != NF) { fprintf(stderr, "NF mismatch %d\n", hdr[0]); exit(1); }
    s->H = hdr[1]; s->use_pat = hdr[2]; s->is_int8 = hdr[3];
    if (fread(&s->residual, 4, 1, f) != 1) exit(1);
    int H = s->H;
    s->W1 = malloc(sizeof(float) * H * NF);
    s->b1 = malloc(sizeof(float) * H);
    s->W2 = malloc(sizeof(float) * H);
    s->pat = s->use_pat ? malloc(sizeof(float) * 378) : NULL;
    if (!s->is_int8) {
        if (fread(s->W1, 4, H * NF, f) != (size_t)(H * NF)) exit(1);
        if (fread(s->b1, 4, H, f) != (size_t)H) exit(1);
        if (fread(s->W2, 4, H, f) != (size_t)H) exit(1);
        if (fread(&s->b2, 4, 1, f) != 1) exit(1);
        if (s->use_pat && fread(s->pat, 4, 378, f) != 378) exit(1);
    } else {
        /* 4 float16 scales: W1, b1, W2(+b2), pat ; then int8 arrays */
        uint16_t sc[4]; if (fread(sc, 2, 4, f) != 4) exit(1);
        float sW1 = f16_to_f32(sc[0]), sb1 = f16_to_f32(sc[1]);
        float sW2 = f16_to_f32(sc[2]), spat = f16_to_f32(sc[3]);
        int8_t *buf = malloc(H * NF > 378 ? H * NF : 378);
        if (fread(buf, 1, H * NF, f) != (size_t)(H * NF)) exit(1);
        for (int i = 0; i < H * NF; i++) s->W1[i] = buf[i] * sW1;
        if (fread(buf, 1, H, f) != (size_t)H) exit(1);
        for (int i = 0; i < H; i++) s->b1[i] = buf[i] * sb1;
        if (fread(buf, 1, H + 1, f) != (size_t)(H + 1)) exit(1);
        for (int i = 0; i < H; i++) s->W2[i] = buf[i] * sW2;
        s->b2 = buf[H] * sW2;
        if (s->use_pat) {
            if (fread(buf, 1, 378, f) != 378) exit(1);
            for (int i = 0; i < 378; i++) s->pat[i] = buf[i] * spat;
        }
        free(buf);
    }
    fclose(f);
    s->loaded = 1;
}
static double student_score_move(Student *s, const float *feat, int pat_id) {
    double out = s->b2 + s->residual * (feat[22] * 3.0);
    for (int h = 0; h < s->H; h++) {
        double a = s->b1[h];
        const float *w = s->W1 + h * NF;
        for (int i = 0; i < NF; i++) a += w[i] * feat[i];
        out += s->W2[h] * tanh(a);
    }
    if (s->use_pat) out += s->pat[pat_id];
    return out;
}
static int student_move(int slot, const int8_t *b, int player) {
    const char *path = getenv(slot == 0 ? "STU_FILE" : "STU2_FILE");
    if (!path) { fprintf(stderr, "STU_FILE env not set\n"); exit(1); }
    student_load(slot, path);
    Student *s = &students[slot];
    EvalCfg cfg = default_cfg(); cfg.use_crit = 1;
    PInfo me0, opp0;
    double eval0 = evaluate(b, player, &cfg, &me0, &opp0);
    int best = -1; double bs = -1e18;
    for (int mv = 0; mv < CELLS; mv++) if (b[mv] == 0) {
        float feat[NF];
        move_features(b, player, mv, &me0, &opp0, eval0, feat);
        double sc = student_score_move(s, feat, pattern_id(b, player, mv));
        int r = mv / N, c = mv % N;
        sc -= 0.0001 * (abs(r - 4) + abs(c - 4));
        if (sc > bs) { bs = sc; best = mv; }
    }
    return best;
}
/* ---- data generation ----
 * gen outfile target_positions seed mode
 * mode 0: mix of tinyS vs tinyS, tinyS vs rave750, tiny0 vs rave750,
 *         tinyS vs tiny0, rave750 vs tinyS; random openings 0..8 plies,
 *         8 percent epsilon-random moves. Every visited position with
 *         at least 12 empties is labeled by the depth-4 teacher.
 * mode 1 (DAgger): student (STU_FILE) vs rave750 / tinyS alternating,
 *         student colour alternating, 5 percent epsilon-random student
 *         moves; every visited position labeled by the teacher.
 * Record: uint8 nm, int8 teacher_idx, int16 pad, float teacher_value,
 * int32 game_id, then per move: int16 move, int16 pattern_id,
 * int16 teacher_score_x100 (INT16_MIN if not a teacher candidate),
 * int8 feats[NF] quantized as round(feat*48) clipped to [-127,127].
 */
static int cmd_gen(int argc, char **argv) {
    const char *outfile = argv[2];
    int target = atoi(argv[3]);
    uint64_t seed = strtoull(argv[4], NULL, 10);
    int mode = atoi(argv[5]);
    Rng rng = {seed ? seed : 1};
    FILE *out = fopen(outfile, "wb");
    if (!out) { perror("fopen"); return 1; }
    EvalCfg cfg = default_cfg(); cfg.use_crit = 1;
    Engine eng_tinyS = parse_engine("tinyS");
    Engine eng_tiny0 = parse_engine("tiny0");
    Engine eng_rave = parse_engine("rave750");
    int n_pos = 0, game_id = 0;
    double t0 = now_ms();
    while (n_pos < target) {
        /* choose actors: kind per colour, -1 = student */
        int actor[2];
        if (mode == 1) {
            int stu_colour = game_id % 2;
            actor[stu_colour] = -1;
            actor[1 - stu_colour] = (game_id / 2) % 2 == 0 ? 2 : 5; /* rave / tinyS */
        } else {
            int t = game_id % 10;
            if (t < 4)      { actor[0] = 5; actor[1] = 5; }
            else if (t < 6) { actor[0] = 5; actor[1] = 2; }
            else if (t == 6){ actor[0] = 2; actor[1] = 5; }
            else if (t == 7){ actor[0] = 4; actor[1] = 2; }
            else if (t == 8){ actor[0] = 5; actor[1] = 4; }
            else            { actor[0] = 2; actor[1] = 4; }
        }
        int8_t b[CELLS] = {0};
        int n_open = mode == 1 ? 4 : rng_int(&rng, 9); /* 0..8 */
        int opening[12];
        make_opening(rng_next(&rng), n_open, opening);
        int player = 0;
        for (int i = 0; i < n_open; i++) { b[opening[i]] = (int8_t)(player + 1); player = 1 - player; }
        while (winner_of(b) < 0 && n_pos < target) {
            int empties = 0;
            for (int i = 0; i < CELLS; i++) if (b[i] == 0) empties++;
            int teacher_mv = -1;
            if (empties >= 12) {
                double cand_score[CELLS]; int8_t cand_flag[CELLS];
                double tval;
                teacher_mv = teacher_move(b, player, cand_score, cand_flag, &tval);
                PInfo me0, opp0;
                double eval0 = evaluate(b, player, &cfg, &me0, &opp0);
                uint8_t nm = (uint8_t)empties;
                int8_t tidx = -1; int16_t pad = 0;
                float tf = (float)tval; int32_t gid = game_id;
                /* first pass: find teacher index */
                int idx = 0;
                for (int mv = 0; mv < CELLS; mv++) if (b[mv] == 0) {
                    if (mv == teacher_mv) tidx = (int8_t)idx;
                    idx++;
                }
                fwrite(&nm, 1, 1, out); fwrite(&tidx, 1, 1, out);
                fwrite(&pad, 2, 1, out); fwrite(&tf, 4, 1, out);
                fwrite(&gid, 4, 1, out);
                for (int mv = 0; mv < CELLS; mv++) if (b[mv] == 0) {
                    float feat[NF];
                    move_features(b, player, mv, &me0, &opp0, eval0, feat);
                    int16_t mv16 = (int16_t)mv;
                    int16_t pat16 = (int16_t)pattern_id(b, player, mv);
                    int16_t ts16 = cand_flag[mv]
                        ? (int16_t)clipf(cand_score[mv] * 100.0, -3000, 3000)
                        : (int16_t)-32768;
                    fwrite(&mv16, 2, 1, out); fwrite(&pat16, 2, 1, out);
                    fwrite(&ts16, 2, 1, out);
                    int8_t q[NF];
                    for (int i = 0; i < NF; i++) {
                        long v = lround(feat[i] * 48.0);
                        if (v > 127) v = 127; if (v < -127) v = -127;
                        q[i] = (int8_t)v;
                    }
                    fwrite(q, 1, NF, out);
                }
                n_pos++;
            }
            int mv;
            double eps = mode == 1 ? 0.05 : 0.08;
            if (rng_double(&rng) < eps) {
                int em[CELLS], ne = 0;
                for (int i = 0; i < CELLS; i++) if (b[i] == 0) em[ne++] = i;
                mv = em[rng_int(&rng, ne)];
            } else if (actor[player] == -1) {
                mv = student_move(0, b, player);
            } else if (actor[player] == 5 && teacher_mv >= 0 && mode == 0) {
                mv = teacher_mv; /* reuse label as the tinyS move */
            } else {
                const Engine *e = actor[player] == 5 ? &eng_tinyS
                                : actor[player] == 4 ? &eng_tiny0 : &eng_rave;
                mv = engine_move(e, b, player, &rng);
            }
            b[mv] = (int8_t)(player + 1);
            player = 1 - player;
        }
        game_id++;
        if (game_id % 50 == 0)
            fprintf(stderr, "\rgen mode%d games %d pos %d/%d %.1fs",
                    mode, game_id, n_pos, target, (now_ms() - t0) / 1000.0);
    }
    fclose(out);
    printf("{\"mode\":%d,\"positions\":%d,\"games\":%d,\"seconds\":%.1f}\n",
           mode, n_pos, game_id, (now_ms() - t0) / 1000.0);
    return 0;
}
/* agree weights_file datafile... : teacher agreement of a student file
 * on dumped positions (features dequantized). Prints overall and the
 * gid%%10==9 validation slice. */
static int cmd_agree(int argc, char **argv) {
    setenv("STU_FILE", argv[2], 1);
    student_load(0, argv[2]);
    Student *s = &students[0];
    long tot = 0, agr = 0, totv = 0, agrv = 0;
    for (int a = 3; a < argc; a++) {
        FILE *f = fopen(argv[a], "rb");
        if (!f) { perror("fopen"); return 1; }
        while (1) {
            uint8_t nm; int8_t tidx; int16_t pad; float tf; int32_t gid;
            if (fread(&nm, 1, 1, f) != 1) break;
            if (fread(&tidx, 1, 1, f) != 1) break;
            if (fread(&pad, 2, 1, f) != 1) break;
            if (fread(&tf, 4, 1, f) != 1) break;
            if (fread(&gid, 4, 1, f) != 1) break;
            int best = -1; double bs = -1e18;
            for (int i = 0; i < nm; i++) {
                int16_t mv, pat, ts;
                int8_t q[NF];
                if (fread(&mv, 2, 1, f) != 1) break;
                if (fread(&pat, 2, 1, f) != 1) break;
                if (fread(&ts, 2, 1, f) != 1) break;
                if (fread(q, 1, NF, f) != NF) break;
                float feat[NF];
                for (int k = 0; k < NF; k++) feat[k] = q[k] / 48.0f;
                double sc = student_score_move(s, feat, pat);
                if (sc > bs) { bs = sc; best = i; }
            }
            tot++; if (best == tidx) agr++;
            if (gid % 10 == 9) { totv++; if (best == tidx) agrv++; }
        }
        fclose(f);
    }
    printf("{\"positions\":%ld,\"agreement\":%.4f,\"val_positions\":%ld,\"val_agreement\":%.4f}\n",
           tot, tot ? (double)agr / tot : 0, totv, totv ? (double)agrv / totv : 0);
    return 0;
}
/* ================= END DISTILLATION BLOCK ================= */
