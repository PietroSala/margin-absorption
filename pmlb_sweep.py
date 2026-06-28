#!/usr/bin/env python
"""Absorption size comparison across ALL PMLB classification datasets, in ascending
order of the number of features, until the node budget stops the demanding ones.

Per dataset (one at a time), on an 80/20 split: pick the parsimonious sufficient
number of trees by the one-standard-error rule (doe.choose_n_trees), refit, and run
./bench on PIVOT 0 only, the pivot with the most successors and the largest state, so
the cost is independent of the class count and pivot 0's peak is a faithful proxy for
the peak over pivots, under a high node budget. One row per dataset records the three
complexity drivers (n_trees, n_features, n_splits) and the collapse / no-collapse
peaks. The sweep stops once the collapse build has failed on STREAK consecutive
datasets (the feasibility frontier; higher-feature datasets fail too).

    conda run -n gpu python pmlb_sweep.py
env: EXP_CAP, EXP_TIMEOUT_MS, SWEEP_STREAK, SWEEP_APPEND. Does not touch app/worker code.
"""
from __future__ import annotations

import csv
import os
import subprocess

import pandas as pd
import pmlb
import yaml
from pmlb import fetch_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import doe                      # tune_depth_leaf, choose_n_trees
import run_experiments as R     # forest_to_dict, DATA, RESULTS, BENCH, SEED

CAP = int(os.environ.get("EXP_CAP", "32000000"))
TMO = int(os.environ.get("EXP_TIMEOUT_MS", "90000"))
PROC_TMO = int(os.environ.get("SWEEP_PROC_TIMEOUT", "2400"))   # outer per-dataset wall-clock cap (s)
STREAK = int(os.environ.get("SWEEP_STREAK", "12"))   # stop after this many consecutive collapse failures
SEED = R.SEED


def sorted_clf_datasets():
    pkg = os.path.dirname(pmlb.__file__)
    df = pd.read_csv(pkg + "/all_summary_stats.tsv", sep="\t")
    clf = set(pmlb.classification_dataset_names)
    df = df[df["dataset"].isin(clf)].sort_values(["n_features", "dataset"])
    return list(df[["dataset", "n_features", "n_classes"]].itertuples(index=False, name=None))


def bench1(forest_path):
    """Pivot 0 only, collapse (nodrop) vs no-collapse (noabs), skipping `full`."""
    out = subprocess.run([str(R.BENCH), str(forest_path), str(CAP), str(TMO), "1", "1", "1"],
                         capture_output=True, text=True, timeout=PROC_TMO)
    rows, eq = [], None
    for line in out.stdout.splitlines():
        p = line.split(",")
        if p[0] == "VERIFY":
            eq = p[2] == "1"
        elif len(p) == 6 and p[0] != "pivot":
            rows.append({"config": p[1], "peak": int(p[2]), "ok": int(p[5])})

    def g(c):
        r = [x for x in rows if x["config"] == c]
        return (r[0]["peak"], r[0]["ok"]) if r else (0, 0)

    pC, okC = g("nodrop")
    pN, okN = g("noabs")
    return pC, okC, pN, okN, eq


FIELDS = ["dataset", "n_features", "n_classes", "n_trees", "n_splits", "test_acc",
          "peak_collapse", "peak_noabs", "ratio", "ok_collapse", "ok_noabs", "verify"]


def main():
    R.RESULTS.mkdir(exist_ok=True)
    out = R.RESULTS / "pmlb_sweep.csv"
    if not (os.environ.get("SWEEP_APPEND") == "1" and out.exists()):
        with open(out, "w", newline="") as fp:
            csv.DictWriter(fp, FIELDS).writeheader()

    dsets = sorted_clf_datasets()
    print(f"{len(dsets)} classification datasets, features "
          f"{dsets[0][1]}..{dsets[-1][1]}; budget {CAP} nodes, streak-stop {STREAK}", flush=True)

    streak = 0
    for ds, nfeat, nclass in dsets:
        try:
            df = None
            for _ in range(4):
                try:
                    df = fetch_data(ds, local_cache_dir=str(R.DATA))
                    break
                except Exception as fe:
                    print(f"[{ds}] fetch fail: {fe}", flush=True)
            if df is None:
                print(f"[{ds}] skip (fetch)", flush=True)
                continue
            X = df.drop(columns=["target"]).values
            y = df["target"].values
            feat = list(df.drop(columns=["target"]).columns)
            if len(set(y)) < 2:
                print(f"[{ds}] skip (degenerate)", flush=True)
                continue
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                                  random_state=SEED, stratify=y)
            depth, leaf = doe.tune_depth_leaf(Xtr, ytr)
            D, means, ses, best = doe.choose_n_trees(Xtr, ytr, depth, leaf)
            clf = RandomForestClassifier(n_estimators=D, max_depth=depth,
                                         min_samples_leaf=leaf, random_state=SEED,
                                         n_jobs=-1).fit(Xtr, ytr)
            acc = float(clf.score(Xte, yte))
            fdict = R.forest_to_dict(clf, feat)
            d = R.DATA / f"pmlb_{ds}"
            d.mkdir(parents=True, exist_ok=True)
            fp = d / "forest.yaml"
            fp.write_text(yaml.safe_dump(fdict, sort_keys=False))
            nsplits = sum(len(v) for v in fdict["features"].values())   # total distinct thresholds

            pC, okC, pN, okN, eq = bench1(fp)
            ratio = round(pN / pC, 2) if (okC and okN and pC) else 0.0
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, FIELDS).writerow({
                    "dataset": ds, "n_features": int(nfeat), "n_classes": int(nclass),
                    "n_trees": D, "n_splits": nsplits, "test_acc": round(acc, 4),
                    "peak_collapse": pC, "peak_noabs": pN, "ratio": ratio,
                    "ok_collapse": int(okC), "ok_noabs": int(okN), "verify": int(bool(eq))})
            print(f"  feat={int(nfeat):4} {ds:26} trees={D:3} splits={nsplits:5} "
                  f"collapse={pC}({'ok' if okC else 'DNF'}) noabs={pN}({'ok' if okN else 'DNF'}) "
                  f"ratio={ratio}", flush=True)

            streak = streak + 1 if not okC else 0
            if streak >= STREAK:
                print(f"\nstopping: collapse failed on {STREAK} consecutive datasets "
                      f"(frontier reached around {int(nfeat)} features)", flush=True)
                break
        except Exception as exc:
            print(f"[{ds}] FAILED: {exc}", flush=True)

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
