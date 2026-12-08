"""Assemble KOI and candidate catalogs after calibrating the selected stellar sample."""
import argparse
import json

import numpy as np
import pandas as pd
from astropy.io import ascii

from project_paths import KOI_ARCHIVE, KOI_FPP
from catalog_calibration import FIELDS, add_stage_options, membership, read_stars, stage_cuts
from dr25Models import evaluateModel

def build_planets(stars, fits):
    """Return the KOI and candidate catalogs using the supplied sample-specific fits."""
    koi = pd.read_csv(KOI_ARCHIVE)
    koi = koi.merge(stars[["kepid", "radius", "radius_err1", "radius_err2", "teff"]],
                    on="kepid", validate="many_to_one")
    scale = 695700 / 6356.8  #  converts solar to earth radii
    koi["corrected_prad"] = koi.koi_ror * koi.radius * scale
    for suffix, sign in [("err1", 1), ("err2", -1)]:
        koi["corrected_prad_" + suffix] = sign * scale * np.hypot(
            koi["koi_ror_" + suffix] * koi.radius, koi.koi_ror * koi["radius_" + suffix])
    fpp = ascii.read(KOI_FPP).to_pandas()
    koi = koi.dropna(subset=["koi_prad", "corrected_prad"]).merge(
        fpp, on="kepoi_name", validate="one_to_one")
    for column in ("fpEffectiveness", "obsFpRate"):
        fit = fits[column]
        koi[column] = evaluateModel(koi.koi_period, koi.koi_max_mult_ev, fit["theta"],
                                    fit["periodRange"], fit["mesRange"], fit["model"])
    odds = koi.obsFpRate / (1 - koi.obsFpRate)
    koi["reliability"] = (1 - odds * (1 - koi.fpEffectiveness) / koi.fpEffectiveness).clip(lower=0)
    mismatch = (koi.koi_period - koi.fpp_koi_period).abs().gt(0.01)
    koi["fpp_prob_use"] = koi.fpp_prob.fillna(1).mask(mismatch, 1)
    koi["totalReliability"] = (1 - koi.fpp_prob_use) * koi.reliability
    return koi, koi.loc[koi.koi_pdisposition.eq("CANDIDATE")].copy()


def apply_cuts(catalog, period_min=None, period_max=None, radius_min=None, radius_max=None):
    """Select on orbital period (days) and corrected radius (Earth radii), inclusively."""
    selected = catalog
    for column, low, high in (("koi_period", period_min, period_max),
                              ("corrected_prad", radius_min, radius_max)):
        if low is not None:
            selected = selected[selected[column] >= low]
        if high is not None:
            selected = selected[selected[column] <= high]
    return selected


def load_fits(output, sample, stars, cuts):
    fits = {}
    for stage, field in FIELDS.items():
        path = output / f"{sample}_{stage}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the {stage} stage or import its archived fit first.")
        record = json.loads(path.read_text())
        if (record["sample"], record["stage"]) != (sample, stage):
            raise ValueError(f"Wrong sample or calibration in {path}")
        if "stellar_ids_sha256" in record and record["stellar_ids_sha256"] != membership(stars):
            raise ValueError(f"Stellar sample differs from {path}")
        if record["source"] == "refit" and record["cuts"] != cuts:
            raise ValueError(f"Calibration cuts differ from {path}")
        fits[field] = record["fit"]
    return fits


def write_planets(output, sample, stars, cuts):
    fits = load_fits(output, sample, stars, cuts)
    kois, candidates = build_planets(stars, fits)
    for label, catalog in (("KOIs_B20_B20", kois), ("PCs_B20", candidates)):
        path = output / f"dr25_{sample}_{label}_ruwe.csv"
        filtered = apply_cuts(catalog, **cuts)
        filtered.to_csv(path, index=False)
        print(f"{sample}: wrote {len(filtered)} rows to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_stage_options(parser)
    args = parser.parse_args()
    write_planets(args.output_dir, args.sample, read_stars(args.output_dir, args.sample), stage_cuts(args))
