"""Render the paper's combined F/G/K panel from three benchmark run directories."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"F": "#EBC333", "G": "#217F83", "K": "#8F0000"}


def plot(runs):
    tables = {}
    for run in runs:
        cfg = json.loads((run / "manifest.json").read_text())["config"]
        if cfg["mode"] != "archived":
            raise ValueError("The paper panel requires an archived KDE")
        table = pd.read_csv(run / "bins.csv", float_precision="round_trip")
        tables[cfg["sample"]] = table[(table.period_min == 1) & (table.period_max == 100)]
    if set(tables) != set(COLORS):
        raise ValueError("Provide one published run each for F, G and K")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for sample, color in COLORS.items():
        t = tables[sample]
        edges = np.r_[t.radius_min, t.radius_max.iloc[-1]]
        centers = (edges[:-1]+edges[1:])/2
        ax.errorbar(centers, t.occurrence, yerr=t.uncertainty, fmt=".", capsize=4,
                    alpha=.5, ecolor=color, mfc=color, mec=color)
        ax.step(edges, np.r_[t.occurrence, 0], where="post", color=color, label=sample,
                linewidth=3, alpha=.9)
    ax.set_xscale("log")
    ax.set_xlabel(r"Radius (R$_\oplus$)", fontsize=14)
    ax.set_ylabel("Number of Planets \nPer Star; P < 100 days", fontsize=14)
    ticks = [1., 1.3, 1.7, 2., 2.5, 3., 3.5, 4.]
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticks, fontsize=12)
    ax.set_xlim(1., 4.)
    ax.legend(fontsize=12)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.runs).savefig(args.output, dpi=160)
