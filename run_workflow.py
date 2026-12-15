"""Run individual DR25 catalog stages or the catalog workflow."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

from catalog_calibration import inspect_cube, run_calibration
from project_paths import CATALOG_CONFIG
from build_catalogs import TEMPERATURE_BOUNDS, build_stars, select_sample
from build_planet_catalog import write_planets
from fit_vetting_completeness import fit_vetting
from fit_fp_effectiveness import fit_effectiveness
from fit_observed_fp_rate import fit_observed_rate

CALIBRATIONS = {"vetting": fit_vetting, "effectiveness": fit_effectiveness, "observed-fp": fit_observed_rate}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["stars", *CALIBRATIONS, "completeness", "planets", "catalogs", "all"])
    parser.add_argument("--config", type=Path, default=CATALOG_CONFIG)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample", nargs="+", choices=TEMPERATURE_BOUNDS)
    for name in ("period-min", "period-max", "radius-min", "radius-max"):
        parser.add_argument("--" + name, type=float)
    parser.add_argument("--cube", help="External FITS path template accepting {sample}")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--use-archived", action="store_true", help="Import paper calibrations")
    source.add_argument("--refit", action="store_true", help="Fit from events (default)")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=25)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    samples = args.sample or config["samples"]
    if not samples or any(sample not in TEMPERATURE_BOUNDS for sample in samples):
        parser.error("Choose samples from F, G, K and FGK")
    output = args.output_dir or args.config.parent / config["output_dir"]
    raw = args.raw_dir or args.config.parent / config["raw_dir"]
    cuts = {}
    for axis in ("period", "radius"):
        low, high = axis + "_min", axis + "_max"
        for key in (low, high):
            value = getattr(args, key)
            cuts[key] = config.get(key) if value is None else value
            if cuts[key] is not None and not (0 < cuts[key] < float("inf")):
                parser.error(f"{key} must be positive and finite")
        if cuts[low] is not None and cuts[high] is not None and cuts[low] >= cuts[high]:
            parser.error(f"{low} exceeds {high}")
    output.mkdir(parents=True, exist_ok=True)
    parent = build_stars(raw) if args.stage in ("stars", "catalogs", "all") else None
    for sample in samples:
        path = output / f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt"
        if parent is not None:
            stars = select_sample(parent, sample)
            stars.to_csv(path, index=False)
            print(f"{sample}: wrote {len(stars)} stars to {path}")
        else:
            stars = pd.read_csv(path, usecols=["kepid", "radius", "radius_err1", "radius_err2", "teff"])
        for stage in ("vetting", "completeness", "effectiveness", "observed-fp"):
            if args.stage != stage and args.stage != "all" and not (args.stage == "catalogs" and stage in CALIBRATIONS):
                continue
            if stage == "completeness":
                template = args.cube or config["cube"]
                if isinstance(template, dict):
                    template = template[sample]
                cube = Path(template.format(sample=sample))
                if not args.cube:
                    cube = args.config.parent / cube
                report = inspect_cube(cube, stars, cuts)
                (output / f"{sample}_completeness.json").write_text(json.dumps(report, indent=2) + "\n")
                print(report)
            else:
                run_calibration(stage, CALIBRATIONS[stage], stars, sample, output, cuts,
                                args.use_archived, args.steps, args.seed)
        if args.stage in ("planets", "catalogs", "all"):
            write_planets(output, sample, stars, cuts)


if __name__ == "__main__":
    if sys.argv[1:2] == ["analysis"]:
        from occurrence_workflow import main as analysis_main
        analysis_main(sys.argv[2:])
    else:
        main()
