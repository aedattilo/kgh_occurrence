"""Build the Berger/Gaia FGK stellar samples."""
import argparse
from pathlib import Path

import pandas as pd
from astropy.io import ascii


from project_paths import DATA, STELLAR_CATALOGS

TEMPERATURE_BOUNDS = {"F": (6000, 7300),
                      "G": (5300, 6000),
                      "K": (3900, 5300),
                      "FGK": (3900, 7300)
                    }
BERGER = {"logg": "logg",
          "Mstar": "mass",
          "Teff": "teff",
          "FeH": "feh",
          "Rstar": "radius",
          "rho": "dens",
          "Dist": "dist"
        }


def build_stars(raw_dir):
    """Apply the DR25 erratum, join the Berger tables and select the clean parent."""
    raw_dir = Path(raw_dir)
    def read_dr25(name):
        path = raw_dir / name
        if not path.exists():
            path = path.with_suffix(".txt.zip")
        return pd.read_csv(path, dtype={"st_quarters": str}, low_memory=False).set_index("kepid", verify_integrity=True)

    stars = read_dr25("dr25_stellar_archive.txt")
    supplement = read_dr25("dr25_stellar_supp_archive.txt")
    keys = stars.index.intersection(supplement.index)
    corrected = ["av", "av_err1", "av_err2", "prov_sec"]

    for field in BERGER.values():
        corrected.extend([field, field + "_err1", field + "_err2"])
    stars.loc[keys, corrected] = supplement.loc[keys, corrected]
    stars = stars.reset_index().rename(columns={
                    field + suffix: field + suffix + "_dr25"
                    for field in BERGER.values() for suffix in ("", "_err1", "_err2")
                })
    def read_berger(name):
        return ascii.read(raw_dir / name, format="cds").to_pandas()

    revised = read_berger("apj_table1_published.txt").drop(
        columns=["Teff", "e_Teff", "D", "E_D", "e_D", "R*", "E_R*", "e_R*", "AV"])
    properties = read_berger("apj_B20.txt").merge(
        read_berger("ajab8a33t1_mrt.txt"), on="KIC", validate="one_to_one")
    berger = revised.merge(properties, on="KIC", validate="one_to_one")
    names = dict(BERGER)
    for original, field in BERGER.items():
        names["E_" + original] = field + "_err1"
        names["e_" + original] = field + "_err2"
    stars = stars.merge(berger.rename(columns=names), left_on="kepid", right_on="KIC",
                        validate="one_to_one")
    noisy = pd.read_csv(DATA / "DR25_DEModel_NoisyTargetList.txt", header=9)
    keep = (stars.RUWE.le(1.2) & stars.Bin.isin([0, 2]) & stars.GOF.ge(0.99)
            & stars.Evol.eq(0) & ~stars.kepid.isin(noisy["# 1- Kepler ID"])
            & stars[[f"limbdark_coeff{i}" for i in range(1, 5)]].notna().all(axis=1)
            & stars.dutycycle.ge(0.6) & stars.dataspan.ge(1000) & stars.timeoutsumry.eq(1)
            & ((stars.dutycycle - stars.dutycycle_post) / stars.dutycycle).le(0.3))
    return stars.loc[keep].copy()


def select_sample(stars, sample):
    low, high = TEMPERATURE_BOUNDS[sample]
    return stars.loc[stars.teff.ge(low) & stars.teff.lt(high)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path, nargs="?", default=STELLAR_CATALOGS)
    parser.add_argument("output_dir", type=Path, nargs="?", default=Path("outputs/catalogs"))
    parser.add_argument("--sample", nargs="+", choices=TEMPERATURE_BOUNDS, default=list(TEMPERATURE_BOUNDS))
    args = parser.parse_args()
    parent = build_stars(args.raw_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for sample in args.sample:
        stars = select_sample(parent, sample)
        path = args.output_dir / f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt"
        stars.to_csv(path, index=False)
        print(f"{sample}: wrote {len(stars)} stars to {path}")


if __name__ == "__main__":
    main()
