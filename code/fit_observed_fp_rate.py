"""Fit the observed false-alarm rate for the selected stellar population.
   Based on a fully fitting of injected data as in Bryson et al. 2021.
   See https://github.com/stevepur/DR25-occurrence-public for full notebooks."""
from catalog_calibration import calibration_cli, drop_events, estimate, read_events


def fit_observed_rate(stars, cuts, steps, seed):
    # As in the observed-rate notebook, exclude the inversion droplist.
    events = drop_events(read_events("obs"), "inv")
    rejected = (events.Disp == "FP") | (events.Score < 0)
    visual_artifacts = {"004371172-01", "006195669-01", "009394762-01"}
    false_alarms = rejected & ((events.NTL != 0) | events.TCE_ID.isin(visual_artifacts))
    initial = [.63973335, 9.31402033, .9904571, -157.45546202]
    bounds = [(-1, 2), (1e-4, 100), (0, 1), (-180, 180)]
    return estimate(events, false_alarms, stars, cuts, "rotatedLogisticX0", initial, bounds,
                    period_min=1., mes_min=7., period_width=20., mes_column="MES",
                    steps=steps, seed=seed)


if __name__ == "__main__":
    calibration_cli("observed-fp", fit_observed_rate, __doc__)
