/* Instrumented, trimmed copy of the phased absorption accumulator
 * (worker/absorb.c) for the ICTCS size experiment. STANDALONE: it does not
 * touch the app/worker sources; it copies the monolithic whole-space build path
 * only (no tableau, no dddmp, no Redis) and adds two ablation switches plus a
 * per-tree peak-size meter.
 *
 *   A_COLLAPSE : 1 = decided states free their counters (the absorption collapse,
 *                    the size brake), 0 = decided states COPY their counters
 *                    instead (per the collapse-invariance lemma the function is
 *                    identical; only the diagram grows). 0 = "no absorption".
 *   A_DROP     : 1 = run the drop discipline (phases D, E, F), 0 = skip it.
 *
 * Because all three configs (full=1,1; nodrop=1,0; noabs=0,0) compute the SAME
 * reduced WIN/TIE (collapse-invariance + drop-soundness), bench.c asserts BDD
 * pointer-equality of WIN across them as a built-in correctness check.
 */
#include <stdlib.h>
#include <time.h>

#include "absorb_bench.h"

static int A_COLLAPSE = 1, A_DROP = 1;

/* consuming BDD wrappers (own their args, return a fresh refed node or NULL). */
static DdNode *cDup(DdManager *m, DdNode *a) { (void)m; if (a) Cudd_Ref(a); return a; }
static DdNode *cNot(DdManager *m, DdNode *a) { (void)m; return a ? Cudd_Not(a) : NULL; }
static DdNode *cAnd(DdManager *m, DdNode *a, DdNode *b) {
    if (!a || !b) { if (a) Cudd_RecursiveDeref(m, a); if (b) Cudd_RecursiveDeref(m, b); return NULL; }
    DdNode *r = Cudd_bddAnd(m, a, b); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); Cudd_RecursiveDeref(m, b); return r;
}
static DdNode *cOr(DdManager *m, DdNode *a, DdNode *b) {
    if (!a || !b) { if (a) Cudd_RecursiveDeref(m, a); if (b) Cudd_RecursiveDeref(m, b); return NULL; }
    DdNode *r = Cudd_bddOr(m, a, b); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); Cudd_RecursiveDeref(m, b); return r;
}
static DdNode *cXnor(DdManager *m, DdNode *a, DdNode *b) {
    if (!a || !b) { if (a) Cudd_RecursiveDeref(m, a); if (b) Cudd_RecursiveDeref(m, b); return NULL; }
    DdNode *r = Cudd_bddXnor(m, a, b); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); Cudd_RecursiveDeref(m, b); return r;
}
static DdNode *cIte(DdManager *m, DdNode *c, DdNode *a, DdNode *b) {
    if (!c || !a || !b) {
        if (c) Cudd_RecursiveDeref(m, c); if (a) Cudd_RecursiveDeref(m, a); if (b) Cudd_RecursiveDeref(m, b);
        return NULL;
    }
    DdNode *r = Cudd_bddIte(m, c, a, b); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, c); Cudd_RecursiveDeref(m, a); Cudd_RecursiveDeref(m, b); return r;
}
static DdNode *cExist(DdManager *m, DdNode *a, DdNode *cube) {
    if (!a || !cube) { if (a) Cudd_RecursiveDeref(m, a); return NULL; }
    DdNode *r = Cudd_bddExistAbstract(m, a, cube); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); return r;
}
static DdNode *cSwap(DdManager *m, DdNode *a, DdNode **x, DdNode **y, int n) {
    if (!a) return NULL;
    DdNode *r = Cudd_bddSwapVariables(m, a, x, y, n); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); return r;
}
static void cDeref(DdManager *m, DdNode *a) { if (a) Cudd_RecursiveDeref(m, a); }

static int ceil_log2(int n) { int b = 0; while ((1 << b) < n) b++; return b ? b : 1; }

typedef struct {
    DdManager *m;
    int NC, w, k, D, maxv;
    int CUR_U, CUR_CW, CUR_CL, CUR_DROP;
    int NXT_U, NXT_CW, NXT_CL, NXT_DROP;
    int AUX, S;
    DdNode **curvars, **nxtvars;
    DdNode *curcube, *auxcube;
} Lay;

static DdNode *V(Lay *L, int idx) { return Cudd_bddIthVar(L->m, idx); }

static DdNode *cube_val(Lay *L, int base, int v) {
    DdNode *c = cDup(L->m, Cudd_ReadOne(L->m));
    for (int j = 0; j < L->w; j++)
        c = cAnd(L->m, c, cDup(L->m, ((v >> j) & 1) ? V(L, base + j) : Cudd_Not(V(L, base + j))));
    return c;
}
static DdNode *range_val(Lay *L, int base, int lo, int hi) {
    if (lo < 0) lo = 0;
    if (hi > L->maxv) hi = L->maxv;
    DdNode *r = cDup(L->m, Cudd_ReadLogicZero(L->m));
    for (int v = lo; v <= hi; v++) r = cOr(L->m, r, cube_val(L, base, v));
    return r;
}
static DdNode *eq_bits(Lay *L, int baseA, int baseB, int n) {
    DdNode *r = cDup(L->m, Cudd_ReadOne(L->m));
    for (int j = 0; j < n; j++)
        r = cAnd(L->m, r, cXnor(L->m, cDup(L->m, V(L, baseA + j)), cDup(L->m, V(L, baseB + j))));
    return r;
}
static DdNode *shift_rel(Lay *L, int bc, int bn, int delta) {
    DdNode *r = cDup(L->m, Cudd_ReadLogicZero(L->m));
    for (int u = 0; u <= L->maxv; u++) {
        int nu = u + delta; if (nu < 0) nu = 0; if (nu > L->maxv) nu = L->maxv;
        r = cOr(L->m, r, cAnd(L->m, cube_val(L, bc, u), cube_val(L, bn, nu)));
    }
    return r;
}
static int cur_cnt(Lay *L, int s) { return L->CUR_U + s * L->w; }
static int nxt_cnt(Lay *L, int s) { return L->NXT_U + s * L->w; }
static DdNode *cur_certain(Lay *L) { return cOr(L->m, cDup(L->m, V(L, L->CUR_CW)), cDup(L->m, V(L, L->CUR_CL))); }
static DdNode *eq_all(Lay *L) { return eq_bits(L, L->CUR_U, L->NXT_U, L->S); }
/* equality over counters + drop flags only (NOT the two certain flags). */
static DdNode *eq_counters_drops(Lay *L) {
    return cAnd(L->m, eq_bits(L, L->CUR_U, L->NXT_U, L->k * L->w),
                      eq_bits(L, L->CUR_DROP, L->NXT_DROP, L->k));
}
static DdNode *apply_step(Lay *L, DdNode *Acc, DdNode *Step) {
    return cSwap(L->m, cExist(L->m, cAnd(L->m, Acc, Step), L->curcube), L->curvars, L->nxtvars, L->S);
}

/* Phase A, with the collapse switch: a decided/dropped counter is freed
 * (A_COLLAPSE) or copied (no absorption). */
static DdNode *phaseA(Lay *L, int nl, int pivot, DdNode **votes, DdNode *Acc) {
    DdManager *m = L->m;
    int i = pivot;
    DdNode *cert = cur_certain(L);
    DdNode *flags = cAnd(m, cXnor(m, cDup(m, V(L, L->CUR_CW)), cDup(m, V(L, L->NXT_CW))),
                            cXnor(m, cDup(m, V(L, L->CUR_CL)), cDup(m, V(L, L->NXT_CL))));
    DdNode *Step = cDup(m, Cudd_ReadLogicZero(m));
    for (int lbl = 0; lbl < nl; lbl++) {
        DdNode *trans = cDup(m, flags);
        for (int s = 0; s < L->k; s++) {
            int j = i + 1 + s;
            int delta = (lbl == i) ? -1 : (lbl == j) ? +1 : 0;
            DdNode *cnt = shift_rel(L, cur_cnt(L, s), nxt_cnt(L, s), delta);
            DdNode *cfree = cOr(m, cDup(m, cert), cDup(m, V(L, L->CUR_DROP + s)));  /* cert OR drop_s */
            DdNode *ctrel, *dfree;
            if (A_COLLAPSE) {
                ctrel = cOr(m, cfree, cnt);                                /* free on cert/drop */
                dfree = cOr(m, cDup(m, cert),
                            cXnor(m, cDup(m, V(L, L->CUR_DROP + s)), cDup(m, V(L, L->NXT_DROP + s))));
            } else {
                DdNode *eq_s = eq_bits(L, cur_cnt(L, s), nxt_cnt(L, s), L->w);
                ctrel = cIte(m, cfree, eq_s, cnt);                         /* copy on cert/drop */
                dfree = cXnor(m, cDup(m, V(L, L->CUR_DROP + s)), cDup(m, V(L, L->NXT_DROP + s)));
            }
            trans = cAnd(m, cAnd(m, trans, ctrel), dfree);
        }
        Step = cOr(m, Step, cAnd(m, cDup(m, votes[lbl]), trans));
    }
    cDeref(m, cert); cDeref(m, flags);
    return apply_step(L, Acc, Step);
}

static DdNode *cw_cond(Lay *L, int R) {
    DdNode *r = cDup(L->m, Cudd_ReadOne(L->m));
    for (int s = 0; s < L->k; s++)
        r = cAnd(L->m, r, cOr(L->m, cDup(L->m, V(L, L->CUR_DROP + s)),
                              range_val(L, cur_cnt(L, s), 0, L->D - R - 1)));
    return r;
}
static DdNode *cl_cond(Lay *L, int R) {
    DdNode *r = cDup(L->m, Cudd_ReadLogicZero(L->m));
    for (int s = 0; s < L->k; s++)
        r = cOr(L->m, r, cAnd(L->m, cNot(L->m, cDup(L->m, V(L, L->CUR_DROP + s))),
                              range_val(L, cur_cnt(L, s), L->D + R + 1, L->maxv)));
    return r;
}

/* Phase B/C, with the collapse switch: a state BECOMING certain frees its
 * counters/drops (A_COLLAPSE) or copies them (no absorption). */
static DdNode *phaseBC(Lay *L, DdNode *Acc, DdNode *cond, int set_cw) {
    DdManager *m = L->m;
    DdNode *cert = cur_certain(L);
    DdNode *eqA = eq_all(L);
    DdNode *setflag = set_cw
        ? cAnd(m, cDup(m, V(L, L->NXT_CW)), cNot(m, cDup(m, V(L, L->NXT_CL))))
        : cAnd(m, cNot(m, cDup(m, V(L, L->NXT_CW))), cDup(m, V(L, L->NXT_CL)));
    DdNode *certbranch = cAnd(m, cDup(m, cert), cDup(m, eqA));
    DdNode *setcore = cAnd(m, cAnd(m, cNot(m, cDup(m, cert)), cDup(m, cond)), setflag);
    DdNode *setbranch = A_COLLAPSE ? setcore : cAnd(m, setcore, eq_counters_drops(L));
    DdNode *copybranch = cAnd(m, cAnd(m, cNot(m, cDup(m, cert)), cNot(m, cDup(m, cond))), cDup(m, eqA));
    cDeref(m, cert); cDeref(m, eqA); cDeref(m, cond);
    DdNode *Step = cOr(m, cOr(m, certbranch, setbranch), copybranch);
    return apply_step(L, Acc, Step);
}

static DdNode *phaseD(Lay *L, DdNode *Acc) {
    DdManager *m = L->m;
    DdNode *cert = cur_certain(L);
    DdNode *maxrel = cDup(m, Cudd_ReadLogicZero(m));
    for (int v = L->D; v <= L->maxv; v++) {
        DdNode *term = cube_val(L, L->AUX, v);
        DdNode *achieved = (v == L->D) ? cDup(m, Cudd_ReadOne(m)) : cDup(m, Cudd_ReadLogicZero(m));
        for (int s = 0; s < L->k; s++) {
            term = cAnd(m, term, cOr(m, cDup(m, V(L, L->CUR_DROP + s)), range_val(L, cur_cnt(L, s), 0, v)));
            if (v != L->D)
                achieved = cOr(m, achieved, cAnd(m, cNot(m, cDup(m, V(L, L->CUR_DROP + s))),
                                                 cube_val(L, cur_cnt(L, s), v)));
        }
        maxrel = cOr(m, maxrel, cAnd(m, term, achieved));
    }
    return cAnd(m, Acc, cOr(m, cert, maxrel));
}

static DdNode *phaseE(Lay *L, DdNode *Acc, int s, int R) {
    DdManager *m = L->m;
    DdNode *cert = cur_certain(L);
    DdNode *dropped = cDup(m, V(L, L->CUR_DROP + s));
    DdNode *eqA = eq_all(L);
    DdNode *dropcond = cDup(m, Cudd_ReadLogicZero(m));
    for (int a = L->D; a <= L->maxv; a++)
        for (int b = 0; b <= L->maxv; b++)
            if (a - b >= R + 1)
                dropcond = cOr(m, dropcond, cAnd(m, cube_val(L, L->AUX, a), cube_val(L, cur_cnt(L, s), b)));
    DdNode *eqrest = cAnd(m, cXnor(m, cDup(m, V(L, L->CUR_CW)), cDup(m, V(L, L->NXT_CW))),
                             cXnor(m, cDup(m, V(L, L->CUR_CL)), cDup(m, V(L, L->NXT_CL))));
    for (int t = 0; t < L->k; t++) {
        if (t == s) continue;
        eqrest = cAnd(m, eqrest, cXnor(m, cDup(m, V(L, L->CUR_DROP + t)), cDup(m, V(L, L->NXT_DROP + t))));
        eqrest = cAnd(m, eqrest, eq_bits(L, cur_cnt(L, t), nxt_cnt(L, t), L->w));
    }
    DdNode *live = cAnd(m, cNot(m, cDup(m, cert)), cNot(m, cDup(m, dropped)));
    DdNode *dropbranch = cAnd(m, cAnd(m, cDup(m, live), cDup(m, dropcond)),
                              cAnd(m, cDup(m, V(L, L->NXT_DROP + s)), eqrest));
    DdNode *keepbranch = cAnd(m, cAnd(m, cDup(m, live), cNot(m, dropcond)), cDup(m, eqA));
    DdNode *passbranch = cAnd(m, cOr(m, cert, dropped), eqA);
    cDeref(m, live);
    DdNode *Step = cOr(m, cOr(m, dropbranch, keepbranch), passbranch);
    return apply_step(L, Acc, Step);
}

static void lay_setup(Lay *L, Encoding *e, int k) {
    DdManager *m = e->m;
    L->m = m; L->NC = e->n_vars; L->D = e->f->n_trees; L->maxv = 2 * L->D; L->k = k;
    L->w = ceil_log2(2 * L->D + 1);
    L->S = k * L->w + 2 + k;
    L->CUR_U = L->NC;
    L->CUR_CW = L->CUR_U + k * L->w;
    L->CUR_CL = L->CUR_CW + 1;
    L->CUR_DROP = L->CUR_CL + 1;
    L->NXT_U = L->CUR_U + L->S;
    L->NXT_CW = L->NXT_U + k * L->w;
    L->NXT_CL = L->NXT_CW + 1;
    L->NXT_DROP = L->NXT_CL + 1;
    L->AUX = L->NXT_U + L->S;
    L->curvars = malloc(L->S * sizeof(DdNode *));
    L->nxtvars = malloc(L->S * sizeof(DdNode *));
    for (int t = 0; t < L->S; t++) { L->curvars[t] = V(L, L->CUR_U + t); L->nxtvars[t] = V(L, L->NXT_U + t); }
    L->curcube = cDup(m, Cudd_ReadOne(m));
    for (int t = 0; t < L->S; t++) L->curcube = cAnd(m, L->curcube, cDup(m, V(L, L->CUR_U + t)));
    L->auxcube = cDup(m, Cudd_ReadOne(m));
    for (int j = 0; j < L->w; j++) L->auxcube = cAnd(m, L->auxcube, cDup(m, V(L, L->AUX + j)));
}

MarginResult absorb_build_cfg(Encoding *e, int pivot, int collapse, int drop,
                              long cap, long timeout_ms, long *peak, long *final_sz, int *done) {
    A_COLLAPSE = collapse; A_DROP = drop;
    DdManager *m = e->m;
    int nl = e->f->n_labels, D = e->f->n_trees, k = nl - 1 - pivot;
    *peak = 0; *final_sz = 0; *done = 1;
    if (k <= 0) { MarginResult r = { cDup(m, Cudd_ReadOne(m)), cDup(m, Cudd_ReadLogicZero(m)) }; return r; }

    Lay LL, *L = &LL;
    lay_setup(L, e, k);

    DdNode ***votes = malloc(D * sizeof(DdNode **));   /* whole-space votes (no budget) */
    for (int t = 0; t < D; t++) {
        votes[t] = malloc(nl * sizeof(DdNode *));
        for (int l = 0; l < nl; l++) votes[t][l] = enc_tree_vote(e, e->f->trees[t], l);
    }

    DdNode *Acc = cDup(m, Cudd_ReadOne(m));
    for (int s = 0; s < k; s++) Acc = cAnd(m, Acc, cube_val(L, cur_cnt(L, s), D));
    Acc = cAnd(m, Acc, cNot(m, cDup(m, V(L, L->CUR_CW))));
    Acc = cAnd(m, Acc, cNot(m, cDup(m, V(L, L->CUR_CL))));
    for (int s = 0; s < k; s++) Acc = cAnd(m, Acc, cNot(m, cDup(m, V(L, L->CUR_DROP + s))));

    if (cap >= 0) Cudd_SetMaxLive(m, (unsigned)cap);
    if (timeout_ms > 0) { Cudd_SetTimeLimit(m, (unsigned long)timeout_ms); Cudd_ResetStartTime(m); }

    int M = D / 2 + 1;
    for (int t = 0; t < D; t++) {
        Acc = phaseA(L, nl, pivot, votes[t], Acc);
        int acc = t + 1, R = D - acc;
        if (acc >= M) {
            Acc = phaseBC(L, Acc, cw_cond(L, R), 1);
            Acc = phaseBC(L, Acc, cl_cond(L, R), 0);
            if (A_DROP) {
                Acc = phaseD(L, Acc);
                for (int s = 0; s < k; s++) Acc = phaseE(L, Acc, s, R);
                Acc = cExist(m, Acc, L->auxcube);   /* phase F */
            }
        }
        if (!Acc) { *done = 0; break; }
        long sz = Cudd_DagSize(Acc);
        if (sz > *peak) *peak = sz;
    }

    if (cap >= 0) Cudd_SetMaxLive(m, ~0u);
    if (timeout_ms > 0) Cudd_UnsetTimeLimit(m);
    Cudd_ClearErrorCode(m);

    DdNode *w = NULL, *t = NULL;
    if (Acc) {
        w = cExist(m, cAnd(m, cDup(m, Acc), cDup(m, V(L, L->CUR_CW))), L->curcube);
        t = cExist(m, cAnd(m, cDup(m, Acc),
                           cAnd(m, cNot(m, cDup(m, V(L, L->CUR_CW))), cNot(m, cDup(m, V(L, L->CUR_CL))))),
                   L->curcube);
    }
    if (!w || !t) *done = 0;
    if (w) *final_sz = Cudd_DagSize(w);

    for (int tt = 0; tt < D; tt++) {
        for (int l = 0; l < nl; l++) if (votes[tt][l]) Cudd_RecursiveDeref(m, votes[tt][l]);
        free(votes[tt]);
    }
    free(votes);
    if (Acc) Cudd_RecursiveDeref(m, Acc);
    if (L->curcube) Cudd_RecursiveDeref(m, L->curcube);
    if (L->auxcube) Cudd_RecursiveDeref(m, L->auxcube);
    free(L->curvars); free(L->nxtvars);

    MarginResult res = { w, t };
    return res;
}
