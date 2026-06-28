#ifndef ENCODE_H
#define ENCODE_H

#include <stdio.h>   /* cudd.h uses FILE */
#include "cudd.h"
#include "forest.h"

/* Boolean encoding of the cell space over which every OBDD is built.
 *
 * Each feature f is given b_f = ceil(log2 cells(f)) cell bits; a cell value is
 * the integer the bits encode. Bits of a feature occupy a contiguous block of
 * CUDD variable indices (base[f] .. base[f]+bits[f]-1), bit j at base[f]+j. */
typedef struct {
    DdManager *m;
    const Forest *f;
    int n_vars;       /* total cell bits */
    int *bits;        /* bits[feature] = b_f */
    int *base;        /* base[feature] = first variable index */
    DdNode ***leq;    /* leq[feature][k] cache (cache-owned refs), or NULL */
} Encoding;

Encoding *encoding_new(DdManager *m, const Forest *f);
void encoding_free(Encoding *e);

/* OBDD over feature `feat`'s bits = { cell value <= k }. Cache-owned: use it,
 * do not deref it. */
DdNode *enc_leq(Encoding *e, int feat, int k);

/* OBDD of the cells on which tree `root` votes `label`. Refed; caller owns. */
DdNode *enc_tree_vote(Encoding *e, const FNode *root, int label);

/* Same vote, but built already reduced to the assignment `cube` (each comparator
 * is cofactored by the cube, and a comparator that becomes constant prunes its
 * branch), so the full unrestricted diagram is never built. This is the mandatory
 * reduce-before-compiling of the worker design. Refed; caller owns. */
DdNode *enc_tree_vote_cube(Encoding *e, const FNode *root, int label, DdNode *cube);

/* Fill assign[0..n_vars-1] with the cell bits of a cell vector (one cell index
 * per feature). */
void enc_cell_assignment(const Encoding *e, const int *cells, int *assign);

#endif /* ENCODE_H */
