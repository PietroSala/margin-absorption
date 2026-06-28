#ifndef MARGIN_H
#define MARGIN_H

#include "encode.h"

typedef struct {
    DdNode *win;   /* reduced WIN: pivot beats every successor */
    DdNode *tie;   /* reduced TIE: pivot tied for top among {pivot, successors} */
} MarginResult;

/* Build the *reduced* WIN and TIE over the cell bits for the pivot label, in the
 * priority scheme: the pivot versus its successors only (labels with a larger
 * index); predecessors are ignored. A signed margin counter m_r = votes(pivot) -
 * votes(r) is accumulated per successor by a two-copy relational product over the
 * trees; reduced WIN = all successor margins > 0, reduced TIE = all >= 0 with at
 * least one == 0. The absolute regions are obtained by the priority peeling
 * (exclude every predecessor's reduced WIN and TIE). Both refed; caller owns. */
MarginResult margin_build(Encoding *e, int pivot);

/* Build the reduced WIN/TIE for `pivot` restricted to the assignment cube (the
 * votes are cofactored to the cube first, so the accumulation runs over the free
 * cell bits only), under max-live `budget` (-1 = unlimited). Returns 1 on
 * success (sets *win,*tie refed, over the free bits), 0 if the budget aborted the
 * accumulation (then *win=*tie=NULL). */
int margin_reduced_restricted(Encoding *e, int pivot, DdNode *cube, long budget,
                              DdNode **win, DdNode **tie);

/* Budgeted tableau: build the full reduced WIN/TIE for `pivot` over the whole
 * cell space, splitting a free cell bit whenever the accumulation aborts under
 * `budget` (native Cudd_SetMaxLive) and OR-ing the leaves. Equals margin_build's
 * result; the budget only changes the decomposition. *leaves and *splits report
 * the tableau shape. Both diagrams refed; caller owns. */
MarginResult tableau_win(Encoding *e, int pivot, long budget, long *leaves, long *splits);

#endif /* MARGIN_H */
