"""Run individual DR25 catalog stages or the catalog workflow."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

from catalog_calibration import inspect_cube, read_stars, run_calibration
from project_paths import CATALOG_CONFIG
from build_catalogs import TEMPERATURE_BOUNDS, build_stars, select_sample
from build_planet_catalog import write_planets
from fit_vetting_completeness import fit_vetting
from fit_fp_effectiveness import fit_effectiveness
from fit_observed_fp_rate import fit_observed_rate

CALIBRATIONS = {
    "vetting": fit_vetting,
    "effectiveness": fit_effectiveness,
    "observed-fp": fit_observed_rate,
}
WORKFLOWS = {
    "catalogs": ("stars", "vetting", "effectiveness", "observed-fp", "planets"),
    "all": ("stars", "vetting", "completeness", "effectiveness", "observed-fp", "planets"),
}


def cube_path(config, args, sample):
    """Resolve a configured cube relative to the config, or use the CLI path."""
    if args.cube:
        return Path(args.cube.format(sample=sample))

    template = config["cube"]
    if isinstance(template, dict):
        template = template[sample]
    return args.config.parent / template.format(sample=sample)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["stars", *CALIBRATIONS, "completeness", "planets", *WORKFLOWS])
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
    config_dir = args.config.parent
    samples = args.sample or config["samples"]
    stages = WORKFLOWS.get(args.stage, (args.stage,))
    output = args.output_dir or config_dir / config["output_dir"]

    cuts = {}
    for name in ("period_min", "period_max", "radius_min", "radius_max"):
        cli_value = getattr(args, name)
        cuts[name] = config.get(name) if cli_value is None else cli_value

    output.mkdir(parents=True, exist_ok=True)
    if "stars" in stages:
        raw = args.raw_dir or config_dir / config["raw_dir"]
        parent = build_stars(raw)

    for sample in samples:
        if "stars" not in stages:
            stars = read_stars(output, sample)

        for stage in stages:
            if stage == "stars":
                stars = select_sample(parent, sample)
                path = output / f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt"
                stars.to_csv(path, index=False)
                print(f"{sample}: wrote {len(stars)} stars to {path}")
            elif stage == "completeness":
                report = inspect_cube(cube_path(config, args, sample), stars, cuts)
                path = output / f"{sample}_completeness.json"
                path.write_text(json.dumps(report, indent=2) + "\n")
                print(report)
            elif stage == "planets":
                write_planets(output, sample, stars, cuts)
            else:
                run_calibration(stage, CALIBRATIONS[stage], stars, sample, output, cuts,
                                args.use_archived, args.steps, args.seed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["analysis"]:
        from occurrence_workflow import main as analysis_main
        analysis_main(sys.argv[2:])
    else:
        main()
