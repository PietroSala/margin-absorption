#!/usr/bin/env python
"""Design of experiments for the absorption size comparison.

Per dataset, on an 80/20 split:
  1. tune (max_depth, min_samples_leaf) once with Optuna on the train;
  2. over a grid of tree counts, measure k-fold CV accuracy (mean +- SE) on the
     train, and choose the SMALLEST tree count whose mean CV accuracy is within one
     standard error of the best (Breiman's one-standard-error rule), the parsimonious
     sufficient forest;
  3. refit that forest on the train, record the held-out test accuracy;
  4. export it and run ./bench with a very high node budget so BOTH the collapse and
     no-collapse builds complete, recording the true peak intermediate diagram.

results/doe.csv has one row per dataset with the three complexity drivers
(n_trees, n_features, n_splits=cells) and the collapse / no-collapse peaks and ratio.

    conda run -n gpu python doe.py
env: DOE_DS, DOE_N, EXP_CAP, EXP_TIMEOUT_MS. Does not touch the app/worker code.
"""
from __future__ import annotations

import csv
import os
import subprocess

import numpy as np
import optuna
import yaml
from pmlb import fetch_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

import run_experiments as R   # forest_to_dict, DATA, RESULTS, BENCH, SEED

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATASETS = os.environ.get(
    "DOE_DS",
    "monk2,tic_tac_toe,balance_scale,iris,car_evaluation,bupa,wine_recognition,"
    "kr_vs_kp,mushroom").split(",")
N_GRID = [int(x) for x in os.environ.get("DOE_N", "10,20,30,40,60,80,120,160,240").split(",")]
CAP = int(os.environ.get("EXP_CAP", "48000000"))        # very high: aim for both to complete
TMO = int(os.environ.get("EXP_TIMEOUT_MS", "600000"))   # generous, so size not time is the limit
FOLDS = 5
SEED = R.SEED


def bench(forest_path):
    out = subprocess.run([str(R.BENCH), str(forest_path), str(CAP), str(TMO), "1", "1"],
                         capture_output=True, text=True, timeout=60 * 90)
    rows, equal = [], None
    for line in out.stdout.splitlines():
        p = line.split(",")
        if p[0] == "VERIFY":
            equal = p[2] == "1"
        elif len(p) == 6 and p[0] != "pivot":
            rows.append({"config": p[1], "peak": int(p[2]), "ok": int(p[5])})

    def agg(cfg):
        r = [x for x in rows if x["config"] == cfg]
        return (max((x["peak"] for x in r), default=0),
                int(all(x["ok"] for x in r)) if r else 0)

    pC, okC = agg("nodrop")
    pN, okN = agg("noabs")
    return pC, okC, pN, okN, equal


def tune_depth_leaf(Xtr, ytr):
    def obj(t):
        clf = RandomForestClassifier(
            n_estimators=40,
            max_depth=t.suggest_int("max_depth", 3, 10),
            min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 8),
            random_state=SEED, n_jobs=-1)
        cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
        return cross_val_score(clf, Xtr, ytr, cv=cv, scoring="accuracy").mean()

    st = optuna.create_study(direction="maximize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=15, show_progress_bar=False)
    return st.best_params["max_depth"], st.best_params["min_samples_leaf"]


def choose_n_trees(Xtr, ytr, depth, leaf):
    """One-standard-error rule: smallest n_trees within 1 SE of the best CV accuracy."""
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    means, ses = [], []
    for D in N_GRID:
        clf = RandomForestClassifier(n_estimators=D, max_depth=depth,
                                     min_samples_leaf=leaf, random_state=SEED, n_jobs=-1)
        s = cross_val_score(clf, Xtr, ytr, cv=cv, scoring="accuracy")
        means.append(float(s.mean()))
        ses.append(float(s.std(ddof=1) / np.sqrt(FOLDS)))
    best = int(np.argmax(means))
    thresh = means[best] - ses[best]
    chosen = next(D for i, D in enumerate(N_GRID) if means[i] >= thresh)
    return chosen, means, ses, best


FIELDS = ["dataset", "n_features", "n_trees", "n_splits", "test_acc", "cv_acc",
          "peak_collapse", "peak_noabs", "ratio", "ok_collapse", "ok_noabs", "verify"]


def main():
    R.RESULTS.mkdir(exist_ok=True)
    out = R.RESULTS / "doe.csv"
    append = os.environ.get("DOE_APPEND") == "1"
    if not (append and out.exists()):
        with open(out, "w", newline="") as fp:
            csv.DictWriter(fp, FIELDS).writeheader()

    for ds in DATASETS:
        try:
            df = None
            for attempt in range(4):                 # PMLB fetches from GitHub; retry transients
                try:
                    df = fetch_data(ds, local_cache_dir=str(R.DATA))
                    break
                except Exception as fe:
                    print(f"[{ds}] fetch attempt {attempt+1} failed: {fe}", flush=True)
            if df is None:
                raise RuntimeError("fetch failed after retries")
            X = df.drop(columns=["target"]).values
            y = df["target"].values
            feat = list(df.drop(columns=["target"]).columns)
            nfeat = X.shape[1]
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                                  random_state=SEED, stratify=y)
            depth, leaf = tune_depth_leaf(Xtr, ytr)
            D, means, ses, best = choose_n_trees(Xtr, ytr, depth, leaf)
            print(f"### {ds} nfeat={nfeat} depth={depth} leaf={leaf}", flush=True)
            print("    CV: " + "  ".join(f"{n}:{m:.3f}+-{e:.3f}"
                  for n, m, e in zip(N_GRID, means, ses)), flush=True)
            print(f"    one-SE rule -> n_trees={D} (best was {N_GRID[best]} "
                  f"at {means[best]:.3f}+-{ses[best]:.3f})", flush=True)

            clf = RandomForestClassifier(n_estimators=D, max_depth=depth,
                                         min_samples_leaf=leaf, random_state=SEED,
                                         n_jobs=-1).fit(Xtr, ytr)
            test_acc = float(clf.score(Xte, yte))
            cv_acc = means[N_GRID.index(D)]
            fdict = R.forest_to_dict(clf, feat)
            d = R.DATA / f"doe_{ds}"
            d.mkdir(parents=True, exist_ok=True)
            fp = d / "forest.yaml"
            fp.write_text(yaml.safe_dump(fdict, sort_keys=False))
            ncells = sum(len(v) + 1 for v in fdict["features"].values())

            pC, okC, pN, okN, eq = bench(fp)
            ratio = round(pN / pC, 2) if (okC and okN and pC) else 0.0
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, FIELDS).writerow({
                    "dataset": ds, "n_features": nfeat, "n_trees": D, "n_splits": ncells,
                    "test_acc": round(test_acc, 4), "cv_acc": round(cv_acc, 4),
                    "peak_collapse": pC, "peak_noabs": pN, "ratio": ratio,
                    "ok_collapse": int(okC), "ok_noabs": int(okN), "verify": int(bool(eq))})
            print(f"    forest: trees={D} cells={ncells} test_acc={test_acc:.3f} | "
                  f"collapse={pC}({'ok' if okC else 'DNF'}) "
                  f"noabs={pN}({'ok' if okN else 'DNF'}) ratio={ratio} verify={eq}\n",
                  flush=True)
        except Exception as exc:
            print(f"[{ds}] FAILED: {exc}\n", flush=True)

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
