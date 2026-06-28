#include <stdlib.h>

#include "encode.h"

static int ceil_log2(int n) {
    int b = 0;
    while ((1 << b) < n) b++;
    return b ? b : 1;   /* at least one bit */
}

Encoding *encoding_new(DdManager *m, const Forest *f) {
    Encoding *e = calloc(1, sizeof(Encoding));
    e->m = m;
    e->f = f;
    e->bits = calloc(f->n_features, sizeof(int));
    e->base = calloc(f->n_features, sizeof(int));
    e->leq = calloc(f->n_features, sizeof(DdNode **));
    int v = 0;
    for (int i = 0; i < f->n_features; i++) {
        e->bits[i] = ceil_log2(f->features[i].n_cells);
        e->base[i] = v;
        v += e->bits[i];
        e->leq[i] = calloc(f->features[i].n_cells, sizeof(DdNode *));
    }
    e->n_vars = v;
    return e;
}

void encoding_free(Encoding *e) {
    if (!e) return;
    for (int i = 0; i < e->f->n_features; i++) {
        if (e->leq[i]) {
            for (int k = 0; k < e->f->features[i].n_cells; k++)
                if (e->leq[i][k]) Cudd_RecursiveDeref(e->m, e->leq[i][k]);
            free(e->leq[i]);
        }
    }
    free(e->leq);
    free(e->bits);
    free(e->base);
    free(e);
}

/* cube where feature `feat`'s bits encode the integer `c`. Refed; caller owns. */
static DdNode *cell_cube(Encoding *e, int feat, int c) {
    DdNode *cube = Cudd_ReadOne(e->m);
    Cudd_Ref(cube);
    for (int j = 0; j < e->bits[feat]; j++) {
        DdNode *var = Cudd_bddIthVar(e->m, e->base[feat] + j);
        DdNode *lit = ((c >> j) & 1) ? var : Cudd_Not(var);
        DdNode *t = Cudd_bddAnd(e->m, cube, lit);
        Cudd_Ref(t);
        Cudd_RecursiveDeref(e->m, cube);
        cube = t;
    }
    return cube;
}

DdNode *enc_leq(Encoding *e, int feat, int k) {
    if (!e->leq[feat][k]) {
        DdNode *r = Cudd_ReadLogicZero(e->m);
        Cudd_Ref(r);
        for (int c = 0; c <= k; c++) {
            DdNode *cube = cell_cube(e, feat, c);
            DdNode *t = Cudd_bddOr(e->m, r, cube);
            Cudd_Ref(t);
            Cudd_RecursiveDeref(e->m, r);
            Cudd_RecursiveDeref(e->m, cube);
            r = t;
        }
        e->leq[feat][k] = r;   /* cache owns this reference */
    }
    return e->leq[feat][k];
}

DdNode *enc_tree_vote(Encoding *e, const FNode *n, int label) {
    if (n->feature < 0) {                       /* leaf */
        DdNode *r = (n->label == label) ? Cudd_ReadOne(e->m) : Cudd_ReadLogicZero(e->m);
        Cudd_Ref(r);
        return r;
    }
    DdNode *C = enc_leq(e, n->feature, n->threshold);   /* cache-owned, do not deref */
    DdNode *lo = enc_tree_vote(e, n->low, label);
    DdNode *hi = enc_tree_vote(e, n->high, label);
    DdNode *clo = Cudd_bddAnd(e->m, C, lo);
    Cudd_Ref(clo);
    DdNode *chi = Cudd_bddAnd(e->m, Cudd_Not(C), hi);
    Cudd_Ref(chi);
    DdNode *r = Cudd_bddOr(e->m, clo, chi);
    Cudd_Ref(r);
    Cudd_RecursiveDeref(e->m, lo);
    Cudd_RecursiveDeref(e->m, hi);
    Cudd_RecursiveDeref(e->m, clo);
    Cudd_RecursiveDeref(e->m, chi);
    return r;
}

DdNode *enc_tree_vote_cube(Encoding *e, const FNode *n, int label, DdNode *cube) {
    DdManager *m = e->m;
    if (n->feature < 0) {                       /* leaf */
        DdNode *r = (n->label == label) ? Cudd_ReadOne(m) : Cudd_ReadLogicZero(m);
        Cudd_Ref(r);
        return r;
    }
    DdNode *Cfull = enc_leq(e, n->feature, n->threshold);   /* cache-owned */
    DdNode *C = Cudd_Cofactor(m, Cfull, cube);              /* comparator under the cube */
    Cudd_Ref(C);
    if (C == Cudd_ReadOne(m)) {                 /* always <= threshold here: low branch */
        Cudd_RecursiveDeref(m, C);
        return enc_tree_vote_cube(e, n->low, label, cube);
    }
    if (C == Cudd_ReadLogicZero(m)) {           /* always > threshold here: high branch */
        Cudd_RecursiveDeref(m, C);
        return enc_tree_vote_cube(e, n->high, label, cube);
    }
    DdNode *lo = enc_tree_vote_cube(e, n->low, label, cube);
    DdNode *hi = enc_tree_vote_cube(e, n->high, label, cube);
    DdNode *clo = Cudd_bddAnd(m, C, lo); Cudd_Ref(clo);
    DdNode *chi = Cudd_bddAnd(m, Cudd_Not(C), hi); Cudd_Ref(chi);
    DdNode *r = Cudd_bddOr(m, clo, chi); Cudd_Ref(r);
    Cudd_RecursiveDeref(m, lo); Cudd_RecursiveDeref(m, hi);
    Cudd_RecursiveDeref(m, clo); Cudd_RecursiveDeref(m, chi);
    Cudd_RecursiveDeref(m, C);
    return r;
}

void enc_cell_assignment(const Encoding *e, const int *cells, int *assign) {
    for (int i = 0; i < e->f->n_features; i++)
        for (int j = 0; j < e->bits[i]; j++)
            assign[e->base[i] + j] = (cells[i] >> j) & 1;
}
