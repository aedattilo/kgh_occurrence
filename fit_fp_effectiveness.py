"""Fit false-positive effectiveness with inverted and scrambled detections.
   Based on a fully fitting of scrambled/inverted data as in Bryson et al. 2021.
   See https://github.com/stevepur/DR25-occurrence-public for full notebooks."""
import pandas as pd

from catalog_calibration import calibration_cli, drop_events, estimate, read_events


def fit_effectiveness(stars, cuts, steps, seed):
    inverted = drop_events(read_events("inv"), "inv")
    scrambled = [drop_events(read_events(run), run) for run in ("scr1", "scr2", "scr3")]
    # The paper gives inversion the same total weight as the three scrambling runs.
    events = pd.concat([inverted] * 3 + scrambled, ignore_index=True)
    rejected = (events.Disp == "FP") | (events.Score < 0)
    initial = [1.08956214, 46.0544673, .99603607, 91.26114059]
    bounds = [(-1, 2), (1e-4, 100), (0, 1), (-180, 180)]
    return estimate(events, rejected, stars, cuts, "rotatedLogisticX0", initial, bounds,
                    period_min=1., mes_min=7., period_width=20., mes_column="MES",
                    steps=steps, seed=seed)


if __name__ == "__main__":
    calibration_cli("effectiveness", fit_effectiveness, __doc__)
