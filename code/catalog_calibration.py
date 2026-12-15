"""Period–MES binomial calibrations and externally computed completeness products."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import ascii, fits

from build_catalogs import TEMPERATURE_BOUNDS
from project_paths import DATA, STELLAR_CATALOGS
from dr25Models import evaluateModel

FIELDS = {"effectiveness": "fpEffectiveness", "observed-fp": "obsFpRate"}


def archived_fit(stage, sample):
    if stage == "vetting":
        return json.loads((DATA / "catalog_vetting_fits.json").read_text())[sample]
    return json.loads((DATA / "catalog_reliability_fits.json").read_text())[sample][FIELDS[stage]]


def read_events(run):
    return ascii.read(DATA / f"kplr_dr25_{run}_tces.txt", format="ipac").to_pandas()


def drop_events(events, run):
    dropped = ascii.read(DATA / f"kplr_droplist_{run}.txt")
    return events[~events.TCE_ID.isin(dropped["TCE_ID"])]


def calibration_grid(events, success, stars, fit, cuts, width, mes_column):
    """Count trials and successes in the original right-closed period/MES bins."""
    p0, p1 = fit["periodRange"]
    p0 = cuts.get("period_min") if cuts.get("period_min") is not None else p0
    p1 = cuts.get("period_max") if cuts.get("period_max") is not None else p1
    r0 = cuts.get("radius_min") or 0.1
    r1 = cuts.get("radius_max") or 22
    selected = (events.KIC.isin(stars.kepid) & events.period.gt(p0) & events.period.lt(p1)
                    & events.Rp.gt(r0) & events.Rp.lt(r1))
    events = events.loc[selected]
    success = success.loc[selected]
    if p0 >= p1 or r0 >= r1:
        raise ValueError("Empty calibration domain")
    count = int((p1 - p0) / width)
    if [p0, p1] == fit["periodRange"]:
        edges = p0 + width * np.arange(count + 1)
    else:
        edges = np.append(np.arange(p0, p1, width), p1)
    m0, m1 = fit["mesRange"]
    mes_edges = np.arange(m0, m1 + 1)
    mes = events[mes_column]
    pi = np.searchsorted(edges, events.period, side="left") - 1
    mi = np.searchsorted(mes_edges, mes, side="left") - 1
    valid = (pi >= 0) & (pi < len(edges)-1) & (mi >= 0) & (mi < len(mes_edges)-1)
    shape = (len(edges)-1, len(mes_edges)-1)
    counts = np.zeros(shape, dtype=int)
    successes = np.zeros_like(counts)
    np.add.at(counts, (pi[valid], mi[valid]), 1)
    np.add.at(successes, (pi[valid], mi[valid]), success.to_numpy()[valid])
    period, signal = np.meshgrid(edges[:-1], mes_edges[:-1], indexing="ij")
    return pd.DataFrame(dict(period_days=period.ravel(), mes=signal.ravel(),
                             trials=counts.ravel(), successes=successes.ravel()))


def fit_grid(grid, fit, initial, bounds, steps, seed):
    """Fit the binomial likelihood with the notebook prior and 100 emcee walkers."""
    import emcee
    from scipy.optimize import minimize
    from scipy.special import xlogy, xlog1py
    from dr25Models import normalizeRange, rateModel

    if steps < 4 or not grid.trials.sum():
        raise ValueError("Fitting requires populated bins and at least four steps")
    x, y = normalizeRange(grid.period_days.to_numpy(), grid.mes.to_numpy(),
                          fit["periodRange"], fit["mesRange"])
    successes = grid.successes.to_numpy()
    failures = grid.trials.to_numpy() - successes
    lower, upper = np.array(bounds).T

    def log_probability(theta):
        if not ((theta > lower) & (theta < upper)).all():
            return -np.inf
        rate = rateModel(x, y, theta, fit["model"])
        if not ((rate >= 0) & (rate <= 1)).all():
            return -np.inf
        return np.sum(xlogy(successes, rate) + xlog1py(failures, -rate))

    optimum = minimize(lambda theta: -log_probability(theta), initial, method="Nelder-Mead")
    center = optimum.x if np.isfinite(log_probability(optimum.x)) else np.array(initial)
    rng = np.random.RandomState(seed)
    positions = []
    for _ in range(100000):
        point = center + 1e-3 * rng.randn(len(center))
        if np.isfinite(log_probability(point)):
            positions.append(point)
            if len(positions) == 100:
                break
    if len(positions) != 100:
        raise ValueError("Could not initialize walkers within the model prior")
    sampler = emcee.EnsembleSampler(100, len(center), log_probability)
    sampler.random_state = rng.get_state()
    sampler.run_mcmc(np.array(positions), steps)
    chain = sampler.get_chain(discard=min(500, steps // 2), flat=True)
    return np.median(chain, axis=0).tolist()


def estimate(events, success, stars, cuts, model, initial, bounds, period_min,
             mes_min, period_width, mes_column, steps, seed):
    fit = dict(model=model, periodRange=[period_min, 600.], mesRange=[mes_min, 30.])
    grid = calibration_grid(events, success, stars, fit, cuts, period_width, mes_column)
    for index, key in enumerate(("period_min", "period_max")):
        if cuts.get(key) is not None:
            fit["periodRange"][index] = cuts[key]
    fit["theta"] = fit_grid(grid, fit, initial, bounds, steps, seed)
    return fit, grid


def membership(stars):
    ids = np.sort(stars.kepid.to_numpy(dtype="<i8")).astype("<i8")
    return hashlib.sha256(ids.tobytes()).hexdigest()


def read_stars(output, sample):
    path = output / f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt"
    return pd.read_csv(path, usecols=["kepid", "radius", "radius_err1", "radius_err2", "teff"])


def run_calibration(stage, compute, stars, sample, output, cuts, archived, steps, seed):
    record = dict(sample=sample, stage=stage, stellar_ids_sha256=membership(stars))
    if archived:
        # The published medians apply to the original stellar selection.
        if membership(stars) != membership(read_stars(STELLAR_CATALOGS, sample)):
            raise ValueError(f"Archived {sample} fit requires the published stellar sample")
        record.update(fit=archived_fit(stage, sample), source="archived", cuts={})
    else:
        fit, grid = compute(stars, cuts, steps, seed)
        grid["fitted_probability"] = evaluateModel(grid.period_days, grid.mes, fit["theta"],
                                                   fit["periodRange"], fit["mesRange"], fit["model"])
        grid.to_csv(output / f"{sample}_{stage}.csv", index=False)
        record.update(fit=fit, source="refit", cuts=cuts, steps=steps, seed=seed)
    dest = output / f"{sample}_{stage}.json"
    dest.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{sample}: wrote {record['source']} {stage} fit to {dest}")


def add_stage_options(parser):
    parser.add_argument("--sample", choices=TEMPERATURE_BOUNDS, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/catalogs"),
                        help="Directory containing the selected stellar catalog")
    for key in ("period-min", "period-max", "radius-min", "radius-max"):
        parser.add_argument("--" + key, type=float)


def stage_cuts(args):
    cuts = {key: getattr(args, key) for key in ("period_min", "period_max", "radius_min", "radius_max")}
    for axis in ("period", "radius"):
        low, high = cuts[axis + "_min"], cuts[axis + "_max"]
        if any(v is not None and not (0 < v < np.inf) for v in (low, high)):
            raise ValueError(f"{axis} bounds must be positive and finite")
        if low is not None and high is not None and low >= high:
            raise ValueError(f"Invalid {axis} range")
    return cuts


def calibration_cli(stage, compute, description):
    parser = argparse.ArgumentParser(description=description)
    add_stage_options(parser)
    parser.add_argument("--use-archived", action="store_true", help="Use the paper's full-domain fit")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=25)
    args = parser.parse_args()
    stars = read_stars(args.output_dir, args.sample)
    run_calibration(stage, compute, stars, args.sample, args.output_dir, stage_cuts(args),
                    args.use_archived, args.steps, args.seed)


def inspect_cube(path, stars, cuts):
    """Report target membership and grid coverage from an external KeplerPORTs FITS."""
    with fits.open(path) as hdus:
        header = hdus[0].header
        ids = np.asarray(hdus[1].data.field(0))
        limits = {k: header[v] for k, v in (("period_min", "MINPER"), ("period_max", "MAXPER"),
                                            ("radius_min", "MINRP"), ("radius_max", "MAXRP"))}
    for key, limit in limits.items():
        requested = cuts.get(key)
        if requested is not None and (requested < limit if key.endswith("min") else requested > limit):
            raise ValueError(f"{key}={requested} outside cube range {limits}")
    return dict(path=str(path), cube_limits=limits, targets=len(ids),
                duplicate_ids=int(len(ids) - len(np.unique(ids))),
                stellar_only=int((~stars.kepid.isin(ids)).sum()),
                cube_only=len(np.setdiff1d(ids, stars.kepid)))
