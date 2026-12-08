"""Occurrence and radius marginalization on the public benchmark's log grid."""
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline


def axes(grid):
    return tuple(np.linspace(*np.log10(grid[key]), n)
                 for key, n in zip(("period", "radius"), grid["shape"]))


def read_summary(path, x, y):
    if path.suffix == ".npz":
        with np.load(path) as f:
            np.testing.assert_array_equal(x, f["log_period"])
            np.testing.assert_array_equal(y, f["log_radius"])
            grids = (f["mean"], f["std"])
    else:
        grids = np.load(path, mmap_mode="r")
        if grids.shape == (2, 1, len(x), len(y)):
            grids = grids[:, 0]
    if np.shape(grids) != (2, len(x), len(y)):
        raise ValueError(f"Unexpected KDE shape {np.shape(grids)}")
    return grids


def completeness(path, x, y, sample):
    with fits.open(path) as hdus:
        header = hdus[0].header
        p = np.linspace(header["MINPER"], header["MAXPER"], header["NPER"])
        r = np.linspace(header["MINRP"], header["MAXRP"], header["NRP"])
        spline = RectBivariateSpline(p, r, hdus[0].data[1].T)
    values = spline(10**x, 10**y)
    values[values < 0] = 0.
    return values


def bin_occurrence(mean, std, comp, x, y, bins):
    rows = []
    area = (x[1]-x[0]) * (y[1]-y[0])
    for plo, phi in zip(bins["period"], bins["period"][1:]):
        for rlo, rhi in zip(bins["radius"], bins["radius"][1:]):
            region = np.ix_((x >= np.log10(plo)) & (x <= np.log10(phi)),
                            (y >= np.log10(rlo)) & (y <= np.log10(rhi)))
            obs = mean[region]
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = (obs / comp[region]).sum() * area
                err = abs(std[region].sum() / obs.sum()) * rate
            rows.append((plo, phi, rlo, rhi, rate, err))
    return pd.DataFrame(rows, columns=["period_min", "period_max", "radius_min",
                                       "radius_max", "occurrence", "uncertainty"])


def radius_figure(table, sample):
    from matplotlib import pyplot as plt

    first = table[table.period_min == table.period_min.min()]
    edges = np.r_[first.radius_min, first.radius_max.iloc[-1]]
    centers = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(5.5, 5))
    color = {"FGK": "#000000", "F": "#EBC333", "G": "#217F83", "K": "#8F0000"}[sample]
    ax.step(edges, np.r_[first.occurrence, 0], where="post", color=color,
            label="This Work" if sample == "FGK" else sample, linewidth=3)
    ax.errorbar(centers, first.occurrence, yerr=first.uncertainty, fmt=".", capsize=4,
                alpha=0.5, ecolor=color, mfc=color)
    ax.set_xscale("log")
    ax.set_xlabel(r"Radius (R$_\oplus$)", fontsize=14)
    ax.set_ylabel(f"Number of Planets\nPer Star; P < {first.period_max.iloc[0]:g} days", fontsize=14)
    ticks = [v for v in (1, 1.3, 1.7, 2, 2.5, 3, 3.5, 4) if edges[0] <= v <= edges[-1]]
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(float(v)) for v in ticks])
    ax.set_xlim(edges[0], edges[-1])
    ax.legend()
    fig.tight_layout()
    return fig
