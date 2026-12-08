"""Smoothed bootstrap in log10 period and log10 corrected radius."""
import numpy as np
import pandas as pd


class PlanetKernels:
    def __init__(self, planets, x, y, bandwidth):
        sx, sy = bandwidth
        if min(sx, sy) <= 0 or len(planets) == 0:
            raise ValueError("Positive bandwidths and at least one planet are required")
        p = np.log10(planets.koi_period.to_numpy())
        r = np.log10(np.clip(planets.corrected_prad, 0.5, 20).to_numpy())
        self.weights = planets.totalReliability.to_numpy()
        if not np.isfinite(self.weights).all():
            raise ValueError("Candidate reliabilities must be finite")
        self.kx = np.exp(-0.5 * ((x[:, None] - p) / sx)**2) / (np.sqrt(2*np.pi)*sx)
        self.ky = np.exp(-0.5 * ((y - r[:, None]) / sy)**2) / (np.sqrt(2*np.pi)*sy)

    def realization(self, draw, mode="corrected"):
        if mode == "corrected":
            weights = self.weights[draw]
        elif mode == "legacy":
            weights = self.weights
        else:
            raise ValueError(mode)
        counts = np.bincount(draw, weights=weights, minlength=len(weights))
        return (self.kx * counts) @ self.ky


def summarize(kernels, draws, mode):
    """Welford population mean and standard deviation, one draw at a time."""
    mean = 0.
    m2 = 0.
    for n, draw in enumerate(draws, 1):
        grid = kernels.realization(draw, mode)
        delta = grid - mean
        mean = mean + delta / n
        m2 = m2 + delta * (grid - mean)
    return mean, np.sqrt(np.maximum(0, m2 / n))


def make_planet_kde(catalog, log_period, log_radius, selection, bootstrap, mode):
    """Select candidates in days and Earth radii, then bootstrap on the log10 grid."""
    planets = pd.read_csv(catalog)
    period_mask = planets.koi_period.between(*selection["period"])
    radius_mask = planets.corrected_prad.between(*selection["radius"])
    candidates = planets.loc[period_mask & radius_mask]

    kernels = PlanetKernels(candidates, log_period, log_radius, bootstrap["bandwidth"])
    rng = np.random.default_rng(bootstrap["seed"])
    n_planets = len(candidates)
    draws = (rng.integers(n_planets, size=n_planets) for _ in range(bootstrap["draws"]))
    mean_kde, std_kde = summarize(kernels, draws, mode)
    return mean_kde, std_kde, n_planets
