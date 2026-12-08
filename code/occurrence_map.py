"""Plot the period–radius occurrence map from the Figure 4 public notebook."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline

from project_paths import ANALYSIS_CONFIG
from radius_occurrence import axes, read_summary


def completeness_for_map(cube, log_period, log_radius, period_edges, contour_level):
    """Interpolate summed completeness and trace the low-completeness boundary."""
    with fits.open(cube) as hdus:
        header = hdus[0].header
        cube_period = np.linspace(header["MINPER"], header["MAXPER"], header["NPER"])
        cube_radius = np.linspace(header["MINRP"], header["MAXRP"], header["NRP"])
        summed_completeness = hdus[0].data[1].T.astype(float)

    interpolate = RectBivariateSpline(cube_period, cube_radius, summed_completeness)
    fine_completeness = interpolate(10**log_period, 10**log_radius)
    fine_completeness = np.clip(fine_completeness, 0, None)

    # The notebook uses the first path of the contour at a summed completeness of 50.
    fig, ax = plt.subplots()
    contour = ax.contour(cube_period, cube_radius, summed_completeness.T, levels=[contour_level])
    paths = contour.allsegs[0]
    plt.close(fig)

    boundary_radius = np.full(len(period_edges) - 1, np.nan)
    if paths:
        contour_period, contour_radius = paths[0].T
        for i, period_min in enumerate(period_edges[:-1]):
            vertices = contour_radius[contour_period <= period_min]
            if vertices.size:
                boundary_radius[i] = vertices[-1]
    return fine_completeness, boundary_radius


def bin_map(mean_kde, std_kde, completeness, log_period, log_radius, period_edges, radius_edges):
    """Integrate the corrected density in each bin, in planets per star."""
    occurrence = np.zeros((len(period_edges) - 1, len(radius_edges) - 1))
    uncertainty = np.zeros_like(occurrence)
    cell_area = (log_period[1] - log_period[0]) * (log_radius[1] - log_radius[0])

    with np.errstate(divide="ignore", invalid="ignore"):
        corrected_kde = mean_kde / completeness
        for i, (period_min, period_max) in enumerate(zip(period_edges[:-1], period_edges[1:])):
            in_period = (log_period >= np.log10(period_min)) & (log_period <= np.log10(period_max))
            for j, (radius_min, radius_max) in enumerate(zip(radius_edges[:-1], radius_edges[1:])):
                in_radius = (log_radius >= np.log10(radius_min)) & (log_radius <= np.log10(radius_max))
                bin_cells = np.ix_(in_period, in_radius)
                occurrence[i, j] = corrected_kde[bin_cells].sum() * cell_area
                fractional_error = std_kde[bin_cells].sum() / mean_kde[bin_cells].sum()
                uncertainty[i, j] = abs(fractional_error) * occurrence[i, j]
    return occurrence, uncertainty


def plot_map(period_edges, radius_edges, occurrence, uncertainty, upper_limit):
    planets_per_100 = 100 * occurrence
    error_per_100 = 100 * uncertainty
    color_values = np.where(upper_limit, np.nan, planets_per_100)
    period_centers = (period_edges[:-1] + period_edges[1:]) / 2
    radius_centers = (radius_edges[:-1] + radius_edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_facecolor("lightgray")
    image = ax.pcolormesh(np.log10(period_edges), np.log10(radius_edges), color_values.T,
                          cmap="magma", norm=LogNorm(vmin=1e-2, vmax=15),
                          shading="flat", edgecolor="white", linewidth=0.5)
    for i, period in enumerate(period_centers):
        for j, radius in enumerate(radius_centers):
            rate, error = planets_per_100[i, j], error_per_100[i, j]
            color = "black" if rate >= 4.5 or upper_limit[i, j] else "white"
            if upper_limit[i, j]:
                label = f"< {rate + error:.3f}"
            elif rate >= 10:
                label = f"{rate:.3f}\n± {error:.2f}"
            else:
                label = f"{rate:.4f}\n± {error:.3f}"
            ax.text(np.log10(period) - 0.03, np.log10(radius), label,
                    color=color, ha="center", va="center", fontsize=14)

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Number of planets per 100 stars", fontsize=18)
    ax.set_xlabel("Period (days)", fontsize=18)
    ax.set_ylabel(r"Radius (R$_\oplus$)", fontsize=18)
    ax.set_xticks(np.log10(period_edges))
    ax.set_xticklabels(np.round(period_edges, 2))
    ax.set_yticks(np.log10(radius_edges))
    ax.set_yticklabels(np.round(radius_edges, 2))
    ax.tick_params(axis="both", labelsize="large")
    ax.set_xlim(np.log10(period_edges[[0, -1]]))
    ax.set_ylim(np.log10(radius_edges[[0, -1]]))
    ax.minorticks_off()
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=("F", "G", "K", "FGK"), default="FGK")
    parser.add_argument("--config", type=Path,
                        default=ANALYSIS_CONFIG)
    parser.add_argument("--cube", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--kde", type=Path, help="Archived .npy or a generated kde.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    base = args.config.resolve().parent
    cube = args.cube or base / cfg["cube"][args.sample]
    catalog = args.catalog or base / cfg["catalog"].format(sample=args.sample)
    kde = args.kde or base / cfg["archive"].format(sample=args.sample)

    # The fine grid matches the KDE. The coarser edges reproduce the Figure 4 cells.
    log_period, log_radius = axes(cfg["grid"])
    period_edges = np.logspace(0, np.log10(400), 9)
    radius_edges = np.logspace(np.log10(0.5), np.log10(16), 10)
    fine_completeness, boundary_radius = completeness_for_map(
        cube, log_period, log_radius, period_edges, contour_level=50)

    planets = pd.read_csv(catalog)
    in_period = planets.koi_period.between(*cfg["candidate"]["period"])
    in_radius = planets.corrected_prad.between(*cfg["candidate"]["radius"])
    candidates = planets.loc[in_period & in_radius]
    n_detected, _, _ = np.histogram2d(candidates.koi_period, candidates.corrected_prad,
                                      bins=(period_edges, radius_edges))
    low_completeness = boundary_radius[:, None] > radius_edges[None, :-1]
    upper_limit = (n_detected == 0) | low_completeness

    mean_kde, std_kde = read_summary(kde, log_period, log_radius)
    occurrence, uncertainty = bin_map(mean_kde, std_kde, fine_completeness,
                                      log_period, log_radius, period_edges, radius_edges)
    figure = plot_map(period_edges, radius_edges, occurrence, uncertainty, upper_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
