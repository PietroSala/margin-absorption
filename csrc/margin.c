#include <stdlib.h>

#include "margin.h"

static int ceil_log2(int n) { int b = 0; while ((1 << b) < n) b++; return b ? b : 1; }

/* --- consuming BDD wrappers: each takes ownership of its node args (derefs
 * them) and returns a fresh refed node, or NULL. NULL propagates: a NULL arg
 * frees the others and yields NULL. This makes a budget abort (CUDD returns
 * NULL when max-live is exceeded) flow cleanly through the construction. --- */

static DdNode *cDup(DdManager *m, DdNode *a) { if (a) Cudd_Ref(a); return a; }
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
static DdNode *cExist(DdManager *m, DdNode *a, DdNode *cube) {  /* cube not consumed */
    if (!a) return NULL;
    DdNode *r = Cudd_bddExistAbstract(m, a, cube); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); return r;
}
static DdNode *cSwap(DdManager *m, DdNode *a, DdNode **x, DdNode **y, int n) {
    if (!a) return NULL;
    DdNode *r = Cudd_bddSwapVariables(m, a, x, y, n); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); return r;
}
static DdNode *cCofactor(DdManager *m, DdNode *a, DdNode *cube) {  /* cube not consumed */
    if (!a) return NULL;
    DdNode *r = Cudd_Cofactor(m, a, cube); if (r) Cudd_Ref(r);
    Cudd_RecursiveDeref(m, a); return r;
}

/* --- counter helpers (no budget; small) --- */
static DdNode *ctr_cube(DdManager *m, int base, int w, int v) {
    DdNode *c = Cudd_ReadOne(m); Cudd_Ref(c);
    for (int j = 0; j < w; j++) {
        DdNode *var = Cudd_bddIthVar(m, base + j);
        c = cAnd(m, c, cDup(m, ((v >> j) & 1) ? var : Cudd_Not(var)));
    }
    return c;
}
static DdNode *ctr_range(DdManager *m, int base, int w, int lo, int hi) {
    DdNode *r = Cudd_ReadLogicZero(m); Cudd_Ref(r);
    for (int v = lo; v <= hi; v++) r = cOr(m, r, ctr_cube(m, base, w, v));
    return r;
}
static DdNode *ctr_add(DdManager *m, int bc, int bn, int w, int delta, int maxv) {
    DdNode *r = Cudd_ReadLogicZero(m); Cudd_Ref(r);
    int mod = 1 << w;
    for (int v = 0; v <= maxv; v++) {
        int nv = (((v + delta) % mod) + mod) % mod;
        r = cOr(m, r, cAnd(m, ctr_cube(m, bc, w, v), ctr_cube(m, bn, w, nv)));
    }
    return r;
}

/* Build the reduced WIN/TIE for `pivot`, restricted to the assignment `cube`
 * (the votes are cofactored to the cube first, so the accumulation runs over the
 * free cell bits only). The accumulation runs under max-live `budget` (-1 =
 * unlimited); returns 1 on success (sets *win,*tie refed, over the free bits), 0
 * if the budget aborted the build. */
int margin_reduced_restricted(Encoding *e, int pivot, DdNode *cube, long budget,
                              DdNode **win, DdNode **tie) {
    DdManager *m = e->m;
    int D = e->f->n_trees, L = e->f->n_labels;
    int w = ceil_log2(2 * D + 1), bias = D, maxv = 2 * D;
    int bc = e->n_vars, bn = e->n_vars + w;

    /* pre-build the restricted votes (NO budget: these are the reduced formulas). */
    DdNode **vp = calloc(D, sizeof(DdNode *));        /* pivot votes per tree */
    DdNode ***vr = calloc(L, sizeof(DdNode **));      /* vr[r][t] for successors */
    for (int t = 0; t < D; t++)
        vp[t] = cCofactor(m, enc_tree_vote(e, e->f->trees[t], pivot), cube);
    for (int r = pivot + 1; r < L; r++) {
        vr[r] = calloc(D, sizeof(DdNode *));
        for (int t = 0; t < D; t++)
            vr[r][t] = cCofactor(m, enc_tree_vote(e, e->f->trees[t], r), cube);
    }

    /* counter machinery */
    DdNode **curv = malloc(w * sizeof(DdNode *)), **nextv = malloc(w * sizeof(DdNode *));
    DdNode *curcube = Cudd_ReadOne(m); Cudd_Ref(curcube);
    for (int j = 0; j < w; j++) {
        curv[j] = Cudd_bddIthVar(m, bc + j);
        nextv[j] = Cudd_bddIthVar(m, bn + j);
        curcube = cAnd(m, curcube, cDup(m, curv[j]));
    }
    DdNode *addp = ctr_add(m, bc, bn, w, +1, maxv);
    DdNode *addm = ctr_add(m, bc, bn, w, -1, maxv);
    DdNode *add0 = ctr_add(m, bc, bn, w, 0, maxv);

    if (budget >= 0) Cudd_SetMaxLive(m, (unsigned)budget);

    DdNode *WIN = cDup(m, Cudd_ReadOne(m));
    DdNode *GE = cDup(m, Cudd_ReadOne(m));
    DdNode *EQ = cDup(m, Cudd_ReadLogicZero(m));
    for (int r = pivot + 1; r < L; r++) {
        DdNode *R = ctr_cube(m, bc, w, bias);   /* margin 0 */
        for (int t = 0; t < D; t++) {
            DdNode *a = cAnd(m, cDup(m, vp[t]), cDup(m, addp));
            DdNode *b = cAnd(m, cDup(m, vr[r][t]), cDup(m, addm));
            DdNode *npr = cAnd(m, cNot(m, cDup(m, vp[t])), cNot(m, cDup(m, vr[r][t])));
            DdNode *c = cAnd(m, npr, cDup(m, add0));
            DdNode *step = cOr(m, cOr(m, a, b), c);
            R = cSwap(m, cExist(m, cAnd(m, R, step), curcube), curv, nextv, w);
        }
        DdNode *gt0 = cExist(m, cAnd(m, cDup(m, R), ctr_range(m, bc, w, bias + 1, maxv)), curcube);
        DdNode *eq0 = cExist(m, cAnd(m, cDup(m, R), ctr_cube(m, bc, w, bias)), curcube);
        DdNode *ge0 = cExist(m, cAnd(m, cDup(m, R), ctr_range(m, bc, w, bias, maxv)), curcube);
        if (R) Cudd_RecursiveDeref(m, R);
        WIN = cAnd(m, WIN, gt0);
        GE = cAnd(m, GE, ge0);
        EQ = cOr(m, EQ, eq0);
    }
    DdNode *TIE = cAnd(m, GE, EQ);

    if (budget >= 0) { Cudd_SetMaxLive(m, ~0u); Cudd_ClearErrorCode(m); }

    int ok = (WIN != NULL && TIE != NULL);
    if (ok) { *win = WIN; *tie = TIE; }
    else { if (WIN) Cudd_RecursiveDeref(m, WIN); if (TIE) Cudd_RecursiveDeref(m, TIE); *win = *tie = NULL; }

    /* cleanup */
    for (int t = 0; t < D; t++) if (vp[t]) Cudd_RecursiveDeref(m, vp[t]);
    for (int r = pivot + 1; r < L; r++) { for (int t = 0; t < D; t++) if (vr[r][t]) Cudd_RecursiveDeref(m, vr[r][t]); free(vr[r]); }
    free(vp); free(vr);
    Cudd_RecursiveDeref(m, addp); Cudd_RecursiveDeref(m, addm); Cudd_RecursiveDeref(m, add0);
    Cudd_RecursiveDeref(m, curcube); free(curv); free(nextv);
    return ok;
}

MarginResult margin_build(Encoding *e, int pivot) {
    DdNode *w, *t;
    margin_reduced_restricted(e, pivot, Cudd_ReadOne(e->m), -1, &w, &t);
    MarginResult res = { w, t };
    return res;
}

/* recursive budgeted tableau: build WIN/TIE over the cells in `cube`, splitting a
 * free cell bit when the budget aborts the accumulation, and OR-ing the children. */
static void tableau_rec(Encoding *e, int pivot, DdNode *cube, int *fixed, long budget,
                        DdNode **win, DdNode **tie, long *leaves, long *splits) {
    DdManager *m = e->m;
    DdNode *w, *t;
    if (margin_reduced_restricted(e, pivot, cube, budget, &w, &t)) {
        *win = cAnd(m, w, cDup(m, cube));   /* place the leaf in its cube region */
        *tie = cAnd(m, t, cDup(m, cube));
        (*leaves)++;
        return;
    }
    int x = -1;
    for (int v = 0; v < e->n_vars; v++) if (fixed[v] == -1) { x = v; break; }
    if (x < 0) { *win = cDup(m, Cudd_ReadLogicZero(m)); *tie = cDup(m, Cudd_ReadLogicZero(m)); return; }
    (*splits)++;
    DdNode *var = Cudd_bddIthVar(m, x);
    DdNode *w0, *t0, *w1, *t1;
    DdNode *cube0 = cAnd(m, cDup(m, cube), cNot(m, cDup(m, var)));
    fixed[x] = 0; tableau_rec(e, pivot, cube0, fixed, budget, &w0, &t0, leaves, splits);
    Cudd_RecursiveDeref(m, cube0);
    DdNode *cube1 = cAnd(m, cDup(m, cube), cDup(m, var));
    fixed[x] = 1; tableau_rec(e, pivot, cube1, fixed, budget, &w1, &t1, leaves, splits);
    Cudd_RecursiveDeref(m, cube1);
    fixed[x] = -1;
    *win = cOr(m, w0, w1);
    *tie = cOr(m, t0, t1);
}

MarginResult tableau_win(Encoding *e, int pivot, long budget, long *leaves, long *splits) {
    int *fixed = malloc((e->n_vars > 0 ? e->n_vars : 1) * sizeof(int));
    for (int v = 0; v < e->n_vars; v++) fixed[v] = -1;
    *leaves = *splits = 0;
    DdNode *w, *t;
    tableau_rec(e, pivot, Cudd_ReadOne(e->m), fixed, budget, &w, &t, leaves, splits);
    free(fixed);
    MarginResult res = { w, t };
    return res;
}
