/* ICTCS size experiment driver. Loads a forest, and for each priority pivot
 * builds the reduced WIN/TIE three ways on the SAME absorption accumulator:
 *   full   : collapse on,  drop on   (the method)
 *   nodrop : collapse on,  drop off  (isolates the drop discipline)
 *   noabs  : collapse off, drop off  (no absorption baseline)
 * reporting the peak intermediate diagram size (max DagSize of the accumulator
 * over the per-tree folds) for each, and asserting that WIN is identical across
 * the three (collapse-invariance + drop-soundness) as a built-in correctness check.
 *
 *   usage: bench <forest.yaml> [cap_nodes=2000000] [timeout_ms=120000]
 *   output: CSV lines  pivot,config,peak,final,ms,ok  then  VERIFY,equal,<0|1>
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "cudd.h"
#include "forest.h"
#include "encode.h"
#include "margin.h"
#include "absorb_bench.h"

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: bench <forest.yaml> [cap_nodes] [timeout_ms]\n"); return 2; }
    long cap = (argc > 2) ? atol(argv[2]) : 2000000;
    long tmo = (argc > 3) ? atol(argv[3]) : 120000;
    int reorder = (argc > 4) ? atoi(argv[4]) : 1;   /* dynamic sift reordering on/off */
    int cstart = (argc > 5) ? atoi(argv[5]) : 0;    /* first config index (1 = skip the slow `full`) */
    int maxp = (argc > 6) ? atoi(argv[6]) : 0;      /* limit pivots (1 = only pivot 0, the hardest); 0 = all */
    int cend = (argc > 7) ? atoi(argv[7]) : 3;      /* one past last config (cstart=1,cend=2 => nodrop only) */
    if (cend > 3) cend = 3;

    Forest *f = forest_load_file(argv[1]);
    if (!f) { fprintf(stderr, "forest load failed: %s\n", argv[1]); return 2; }

    DdManager *m = Cudd_Init(0, 0, CUDD_UNIQUE_SLOTS, CUDD_CACHE_SLOTS, 0);
    if (reorder) Cudd_AutodynEnable(m, CUDD_REORDER_SIFT);
    Encoding *e = encoding_new(m, f);

    int nl = f->n_labels, alleq = 1;
    int plim = (maxp > 0 && maxp < nl - 1) ? maxp : nl - 1;
    printf("pivot,config,peak,final,ms,ok\n");

    struct { const char *name; int collapse, drop; } cfg[3] = {
        { "full", 1, 1 }, { "nodrop", 1, 0 }, { "noabs", 0, 0 }
    };

    for (int p = 0; p < plim; p++) {
        DdNode *win_ref = NULL; int win_ref_ok = 0;
        for (int c = cstart; c < cend; c++) {
            long peak = 0, fsz = 0; int done = 0;
            double t0 = now_ms();
            MarginResult r = absorb_build_cfg(e, p, cfg[c].collapse, cfg[c].drop, cap, tmo, &peak, &fsz, &done);
            double ms = now_ms() - t0;
            printf("%d,%s,%ld,%ld,%.1f,%d\n", p, cfg[c].name, peak, fsz, ms, done);
            fflush(stdout);
            if (done && r.win) {
                if (!win_ref_ok) { win_ref = r.win; win_ref_ok = 1; Cudd_Ref(win_ref); }
                else if (r.win != win_ref) alleq = 0;
            }
            if (r.win) Cudd_RecursiveDeref(m, r.win);
            if (r.tie) Cudd_RecursiveDeref(m, r.tie);
        }
        if (win_ref_ok) Cudd_RecursiveDeref(m, win_ref);
    }

    printf("VERIFY,equal,%d\n", alleq);
    encoding_free(e);
    Cudd_Quit(m);
    forest_free(f);
    return 0;
}
