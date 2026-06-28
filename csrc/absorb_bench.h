#ifndef ABSORB_BENCH_H
#define ABSORB_BENCH_H

#include "encode.h"
#include "margin.h"   /* MarginResult */

/* Monolithic whole-space build of the reduced WIN/TIE for `pivot`, with two
 * ablation switches and a per-tree peak meter.
 *   collapse : 1 = absorption collapse on, 0 = off (no absorption baseline)
 *   drop     : 1 = drop discipline on (phases D,E,F), 0 = off
 *   cap      : Cudd_SetMaxLive node cap (-1 = off); an abort sets *done=0
 *   timeout_ms : per-build Cudd_SetTimeLimit (0 = off)
 *   *peak    : max Cudd_DagSize of the accumulator over the per-tree boundaries
 *   *final_sz: DagSize of the resulting WIN (0 if aborted)
 *   *done    : 1 if the build completed within cap/timeout, else 0
 * Returns the reduced WIN/TIE (refed; caller owns). WIN is identical across the
 * three configs, so the caller can assert pointer-equality as a correctness check. */
MarginResult absorb_build_cfg(Encoding *e, int pivot, int collapse, int drop,
                              long cap, long timeout_ms, long *peak, long *final_sz, int *done);

#endif /* ABSORB_BENCH_H */
