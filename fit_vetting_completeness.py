"""Fit robovetter completeness among recovered on-target injected planets.
   Based on a fully fitting of injected data as in Bryson et al. 2021.
   See https://github.com/stevepur/DR25-occurrence-public for full notebooks."""
from build_catalogs import ROOT
from catalog_calibration import calibration_cli, estimate, read_events


def fit_vetting(stars, cuts, steps, seed):
    injections = read_events("inj1")
    recovered = (ROOT / "data/DR25-Injected-Recovered-OnTarget-Planet-TCEs-1-1-Prat.txt").read_text().split()
    events = injections[injections.TCE_ID.isin(recovered)]
    passed = (events.Disp == "PC") & (events.Score >= 0)
    initial = [1.01211435, .14979708, 5.4723763, 13.37211524, 5., 0., .98427409]
    bounds = [(-1, 2), (-1, 2), (1e-4, 1e4), (1e-4, 1e4), (.01, 10), (-180, 180), (0, 1)]
    return estimate(events, passed, stars, cuts, "logisticX0xRotatedLogisticY02", initial, bounds,
                    period_min=0., mes_min=0., period_width=10., mes_column="Expected_MES",
                    steps=steps, seed=seed)


if __name__ == "__main__":
    calibration_cli("vetting", fit_vetting, __doc__)
