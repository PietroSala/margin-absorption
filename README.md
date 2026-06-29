# Margin Absorption: reproducibility code

Code for the experiments in *Compiling the Plurality Winner of a Random Forest into
OBDDs via Margin Absorption* (submitted to ICTCS 2026). The native `bench` builds the reduced
WIN/TIE regions of a random forest on the margin-absorption accumulator, with the
absorption **collapse** on and off, and reports the peak intermediate OBDD size and the
size of the compiled WIN. The Python harness fits a parsimonious forest on each PMLB
classification dataset and drives the sweep.

## What it measures

`bench` builds the reduced WIN/TIE three ways on the **same** accumulator:

| config   | collapse | drop | meaning |
|----------|:--------:|:----:|---------|
| `full`   | on       | on   | the method |
| `nodrop` | on       | off  | collapse only (isolates the drop discipline) |
| `noabs`  | off      | off  | no absorption (decided states copy their counters instead of freeing them) |

By the collapse-invariance and drop-soundness lemmas all three compute the **identical**
WIN, so `bench` asserts BDD pointer-equality across them (`VERIFY,equal,1`) as a built-in
correctness check, and reports the peak accumulator `DagSize` over the per-tree folds and
the final WIN `DagSize`.

## Layout

```
csrc/                the encoder (forest, encode, margin) + absorb_bench.c
                     (instrumented, collapse/drop switches) + bench.c
Makefile             builds ./bench
setup_deps.sh        downloads and builds CUDD 3.0.0 + libyaml 0.2.5
run_experiments.py   forest export + bench helpers (the seed and paths)
doe.py               per-dataset forest selection (Optuna depth/leaf, one-SE n_trees)
pmlb_sweep.py        the full PMLB sweep (the paper's main experiment)
make_table.py        Table 1 from results/pmlb_sweep.csv (with the final WIN via bench)
plot_feasibility.py  the feasibility figure
results/             pmlb_sweep.csv (the recorded sweep), finals.csv (final-WIN cache)
```

## Build

`bench` links CUDD 3.0.0 and libyaml 0.2.5 as static libraries. To fetch and build them:

```bash
./setup_deps.sh          # -> ./cudd-3.0.0, ./yaml-0.2.5
make                     # -> ./bench
```

or point the Makefile at existing builds:
`make CUDD=/path/to/cudd-3.0.0 YAML=/path/to/yaml-0.2.5`.

```
usage: bench <forest.yaml> [cap_nodes] [timeout_ms] [reorder] [cstart] [maxp] [cend]
output: CSV lines  pivot,config,peak,final,ms,ok  then  VERIFY,equal,<0|1>
```

## Reproduce

Python 3.10; `pip install -r requirements.txt`.

```bash
python pmlb_sweep.py         # full PMLB sweep            -> results/pmlb_sweep.csv
python make_table.py         # Table 1                    -> table.tex
python plot_feasibility.py   # feasibility figure         -> results/feasibility.pdf
```

A single seed (1234) makes the whole pipeline deterministic. Per dataset the harness
draws a stratified 80/20 split, tunes tree depth and minimum leaf size with Optuna (15
trials, TPE) over a 5-fold CV at 40 trees, fixes the tree count by the
one-standard-error rule over `{10,20,30,40,60,80,120,160,240}`, refits the parsimonious
forest, exports it, and runs `bench` for pivot 0 under a 32M-node budget. The sweep
records, per dataset, the collapse and no-absorption peaks, their ratio, the WIN-identity
check, and feasibility. See Section 6 of the paper for the protocol.

The committed `results/pmlb_sweep.csv` is the recorded run behind the paper's table and
figure; re-running overwrites it.

## Authors

Daniel Amadori, Emanuele Chini, Pietro Sala, Emma Maria Sole Tosato.
