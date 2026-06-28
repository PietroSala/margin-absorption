#!/usr/bin/env python
"""2D feasibility scatter (results/feasibility.pdf): each PMLB classification dataset by
its split count (x, log) and feature count (y, log). Converging forests are circles shaded
blue (few trees) to yellow (many); non-converging forests are squares shaded yellow (few)
to red (many). Splits, features, and the tree-shaded colour carry all three size drivers;
labels are the fourth."""
import csv
from pathlib import Path

import plotly.graph_objects as go

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "results" / "pmlb_sweep.csv")))
conv = [r for r in rows if r["ok_collapse"] == "1"]
fail = [r for r in rows if r["ok_collapse"] == "0"]
tmin = min(int(r["n_trees"]) for r in rows)
tmax = max(int(r["n_trees"]) for r in rows)

BLUE_YELLOW = [[0.0, "#1565c0"], [1.0, "#fdd835"]]
YELLOW_RED = [[0.0, "#fdd835"], [1.0, "#c62828"]]


def trace(rs, name, symbol, scale, cbar_y, cbar_title):
    return go.Scatter(
        x=[int(r["n_splits"]) for r in rs],
        y=[int(r["n_features"]) for r in rs],
        mode="markers", name=name,
        marker=dict(size=11, symbol=symbol, color=[int(r["n_trees"]) for r in rs],
                    colorscale=scale, cmin=tmin, cmax=tmax, showscale=True,
                    line=dict(width=0.8, color="#333333"),
                    colorbar=dict(title=dict(text=cbar_title, side="top", font=dict(size=11)),
                                  x=1.01, y=cbar_y, len=0.46, thickness=12, tickfont=dict(size=10))),
        text=[r["dataset"] for r in rs],
        hovertemplate="%{text}<br>splits=%{x}<br>features=%{y}<extra></extra>")


fig = go.Figure([
    trace(conv, "converges  (circle)", "circle", BLUE_YELLOW, 0.77, "trees<br>converge"),
    trace(fail, "does not converge  (square)", "square", YELLOW_RED, 0.25, "trees<br>fail"),
])
fig.update_xaxes(type="log", title="number of splits")
fig.update_yaxes(type="log", title="number of features")
fig.update_layout(template="simple_white", width=640, height=440, font=dict(size=13),
                  legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.65)"),
                  margin=dict(l=60, r=95, t=20, b=50))
out = HERE / "results" / "feasibility.pdf"
fig.write_image(str(out))
print(f"wrote {out}  ({len(conv)} converge, {len(fail)} do not; trees {tmin}..{tmax})")
