#!/usr/bin/env python
"""ICTCS size experiment, self-contained.

For a graded list of PMLB classification datasets (simpler -> harder):
  1. fetch the dataset (cached under data/<name>/),
  2. 80/20 stratified split, tune a random forest on the 80% train with Optuna
     (cross-validated), refit the best on the 80% train,
  3. export it to data/<name>/forest.yaml (the worker serialization schema),
  4. run ./bench, which builds the reduced WIN/TIE three ways on the SAME
     absorption accumulator and reports the peak intermediate diagram size:
        full   = collapse on,  drop on   (the method)
        nodrop = collapse on,  drop off  (isolates the drop discipline)
        noabs  = collapse off, drop off  (no absorption baseline),
  5. aggregate (peak = max over priority pivots) and append a row to
     results/results.csv; also write results/table.tex.

This file does not import or modify the app/worker code; the forest exporter is
copied here so the experiment stands alone. Run from this directory:
    conda run -n gpu python run_experiments.py
"""
from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import yaml
from pmlb import fetch_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

optuna.logging.set_verbosity(optuna.logging.WARNING)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
BENCH = HERE / "bench"

# graded simpler -> harder (by classes x features x size)
import os

DATASETS = [
    # discrete / few-threshold features keep the monolithic build tractable so the
    # absorption ablation is a valid (both-complete) comparison; a couple of larger
    # ones are kept to show the regime the tableau targets.
    "iris", "balance_scale", "hayes_roth", "monk1", "monk2",
    "tic_tac_toe", "car_evaluation", "house_votes_84", "breast_w",
    "bupa", "wine_recognition", "ecoli",
]
if os.environ.get("EXP_DATASETS"):          # comma-separated override for smoke tests
    DATASETS = os.environ["EXP_DATASETS"].split(",")

TEST_SIZE = 0.20          # 80% train used for tuning + refit
N_TRIALS = 20
CV_FOLDS = 4
SEED = 1234
# bench Cudd_SetMaxLive cap and per-config time limit (env-overridable for a
# cautious push toward larger, still-completing forests).
CAP_NODES = int(os.environ.get("EXP_CAP", 4_000_000))
TIMEOUT_MS = int(os.environ.get("EXP_TIMEOUT_MS", 90_000))
APPEND = os.environ.get("EXP_APPEND") == "1"   # append to results.csv instead of truncating
# shallower forests keep the monolithic build in the regime where `full`
# completes, so the absorption ablation is a valid comparison.
_ne = os.environ.get("EXP_NEST", "20,50").split(",")
RF_N_ESTIMATORS = (int(_ne[0]), int(_ne[1]))
RF_MAX_DEPTH = (3, 6)
RF_MIN_LEAF = (2, 8)
CONFIGS = ["full", "nodrop", "noabs"]


# ---- standalone forest -> serialization YAML (copied from forest_export.py) ----

def _used_feature_thresholds(clf):
    thr: dict[int, set] = {}
    for est in clf.estimators_:
        t = est.tree_
        for node in range(t.node_count):
            f = int(t.feature[node])
            if f >= 0:
                thr.setdefault(f, set()).add(float(t.threshold[node]))
    used = sorted(thr)
    return used, {f: sorted(thr[f]) for f in used}


def _node_to_dict(t, node, sk_to_yaml, thr_index):
    f = int(t.feature[node])
    if f < 0:
        return {"label": int(np.argmax(t.value[node][0]))}
    return {
        "test": {"feature": sk_to_yaml[f], "threshold": thr_index[f][float(t.threshold[node])]},
        "low": _node_to_dict(t, int(t.children_left[node]), sk_to_yaml, thr_index),
        "high": _node_to_dict(t, int(t.children_right[node]), sk_to_yaml, thr_index),
    }


def forest_to_dict(clf, feature_names) -> dict:
    used, feat_thr = _used_feature_thresholds(clf)
    sk_to_yaml = {sk: i for i, sk in enumerate(used)}
    thr_index = {sk: {v: i for i, v in enumerate(feat_thr[sk])} for sk in used}
    out: dict = {"features": {str(feature_names[sk]): feat_thr[sk] for sk in used},
                 "labels": [str(c) for c in clf.classes_]}
    for ti, est in enumerate(clf.estimators_):
        out[f"t{ti}"] = _node_to_dict(est.tree_, 0, sk_to_yaml, thr_index)
    return out


# ---- tuning ----

def tune_forest(X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", *RF_N_ESTIMATORS),
            max_depth=trial.suggest_int("max_depth", *RF_MAX_DEPTH),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", *RF_MIN_LEAF),
        )
        clf = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
        cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
        return cross_val_score(clf, Xtr, ytr, cv=cv, scoring="accuracy").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    best = RandomForestClassifier(random_state=SEED, n_jobs=-1, **study.best_params)
    best.fit(Xtr, ytr)
    return best, float(best.score(Xte, yte)), study.best_params


# ---- bench ----

def run_bench(forest_path: Path):
    out = subprocess.run([str(BENCH), str(forest_path), str(CAP_NODES), str(TIMEOUT_MS)],
                         capture_output=True, text=True, timeout=60 * 30)
    rows, equal = [], None
    for line in out.stdout.splitlines():
        parts = line.split(",")
        if parts[0] == "VERIFY":
            equal = parts[2] == "1"
        elif len(parts) == 6 and parts[0] != "pivot":
            rows.append({"pivot": int(parts[0]), "config": parts[1], "peak": int(parts[2]),
                         "final": int(parts[3]), "ms": float(parts[4]), "ok": int(parts[5])})
    agg = {}
    for cfg in CONFIGS:
        r = [x for x in rows if x["config"] == cfg]
        if r:
            agg[cfg] = {"peak": max(x["peak"] for x in r), "final": max(x["final"] for x in r),
                        "ms": sum(x["ms"] for x in r), "ok": int(all(x["ok"] for x in r))}
        else:
            agg[cfg] = {"peak": 0, "final": 0, "ms": 0.0, "ok": 0}
    return agg, equal, out.stdout


def main():
    RESULTS.mkdir(exist_ok=True)
    csv_path = RESULTS / "results.csv"
    fields = ["dataset", "n_samples", "n_features_used", "n_cells", "n_trees", "n_labels",
              "test_acc", "verify_equal",
              "peak_full", "peak_nodrop", "peak_noabs", "ratio_noabs_full",
              "ok_full", "ok_nodrop", "ok_noabs", "ms_full", "ms_nodrop", "ms_noabs"]
    if not (APPEND and csv_path.exists()):
        with open(csv_path, "w", newline="") as fp:
            csv.DictWriter(fp, fields).writeheader()

    for name in DATASETS:
        t0 = time.time()
        try:
            print(f"[{name}] fetch + tune ...", flush=True)
            ds_dir = DATA / name
            ds_dir.mkdir(parents=True, exist_ok=True)
            df = None
            for attempt in range(4):                 # PMLB fetches from GitHub; retry transient failures
                try:
                    df = fetch_data(name, local_cache_dir=str(DATA))
                    break
                except Exception as fe:
                    print(f"[{name}] fetch attempt {attempt+1} failed: {fe}", flush=True)
                    time.sleep(3)
            if df is None:
                raise RuntimeError("fetch failed after retries")
            X = df.drop(columns=["target"]).values
            y = df["target"].values
            feat_names = list(df.drop(columns=["target"]).columns)

            clf, test_acc, best = tune_forest(X, y)
            fdict = forest_to_dict(clf, feat_names)
            forest_path = ds_dir / "forest.yaml"
            forest_path.write_text(yaml.safe_dump(fdict, sort_keys=False))

            n_cells = sum(len(v) + 1 for v in fdict["features"].values())
            n_feat_used = len(fdict["features"])
            n_trees = clf.n_estimators
            n_labels = len(clf.classes_)
            print(f"[{name}] trees={n_trees} feats_used={n_feat_used} cells={n_cells} "
                  f"labels={n_labels} test_acc={test_acc:.3f} best={best}", flush=True)

            agg, equal, raw = run_bench(forest_path)
            (RESULTS / f"{name}.bench.txt").write_text(raw)

            pf, pn = agg["full"]["peak"], agg["noabs"]["peak"]
            ratio = (pn / pf) if pf else 0.0
            row = {
                "dataset": name, "n_samples": len(y), "n_features_used": n_feat_used,
                "n_cells": n_cells, "n_trees": n_trees, "n_labels": n_labels,
                "test_acc": round(test_acc, 4), "verify_equal": int(bool(equal)),
                "peak_full": agg["full"]["peak"], "peak_nodrop": agg["nodrop"]["peak"],
                "peak_noabs": agg["noabs"]["peak"], "ratio_noabs_full": round(ratio, 2),
                "ok_full": agg["full"]["ok"], "ok_nodrop": agg["nodrop"]["ok"],
                "ok_noabs": agg["noabs"]["ok"],
                "ms_full": round(agg["full"]["ms"], 1), "ms_nodrop": round(agg["nodrop"]["ms"], 1),
                "ms_noabs": round(agg["noabs"]["ms"], 1),
            }
            with open(csv_path, "a", newline="") as fp:
                csv.DictWriter(fp, fields).writerow(row)
            print(f"[{name}] peak full={pf} nodrop={agg['nodrop']['peak']} noabs={pn} "
                  f"ratio={ratio:.1f}x equal={equal} ok_noabs={agg['noabs']['ok']} "
                  f"({time.time()-t0:.0f}s)\n", flush=True)
        except Exception as exc:
            print(f"[{name}] FAILED: {exc}\n", flush=True)

    write_latex(csv_path)


def write_latex(csv_path: Path):
    rows = list(csv.DictReader(open(csv_path)))
    lines = [
        r"% peak intermediate OBDD nodes, no absorption vs full (auto-generated)",
        r"\begin{tabular}{lrrrrrrr}", r"\toprule",
        r"dataset & $D$ & feat & cells & $|Y|$ & peak (full) & peak (no abs.) & ratio \\",
        r"\midrule",
    ]
    for r in rows:
        full_ok, noabs_ok = r["ok_full"] == "1", r["ok_noabs"] == "1"
        full = r["peak_full"] + ("" if full_ok else r"$^\dagger$")
        noabs = r["peak_noabs"] + ("" if noabs_ok else r"$^\dagger$")
        ratio = (r["ratio_noabs_full"] + r"$\times$") if (full_ok and noabs_ok) else r"\,---"
        ds = r["dataset"].replace("_", r"\_")
        lines.append(f"{ds} & {r['n_trees']} & {r['n_features_used']} & {r['n_cells']} & "
                     f"{r['n_labels']} & {full} & {noabs} & {ratio} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"% $^\dagger$ build did not complete within the node cap / time limit (peak reached so far);",
              r"% ratio shown only when both configurations complete."]
    (RESULTS / "table.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {RESULTS/'table.tex'} and {csv_path}")


if __name__ == "__main__":
    sys.exit(main())
