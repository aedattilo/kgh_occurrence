"""Run the published benchmark, bootstrap replays, and catalog-to-figure analysis."""
import argparse
import hashlib
import json
from pathlib import Path
from shlex import quote
from shutil import copyfile
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))

from project_paths import ANALYSIS_CONFIG, CATALOG_CONFIG, DATA, KOI_ARCHIVE, KOI_FPP, PROJECT, STELLAR_CATALOGS
from catalog_calibration import inspect_cube, membership
from planet_kde import make_planet_kde
from radius_occurrence import axes, bin_occurrence, completeness, radius_figure, read_summary


WORKFLOWS = {
    "handoff": ("catalogs", "handoff"),
    "kde": ("read stars", "kde"),
    "occurrence": ("read stars", "check cube", "occurrence", "figure"),
    "figure": ("figure",),
    "replay": ("read stars", "check cube", "kde", "occurrence", "figure"),
    "benchmark": ("occurrence", "figure"),
    "all": ("catalogs", "handoff", "read stars", "check cube", "kde", "occurrence", "figure"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_handoff(out, sample, grid, workers):
    star = out / f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt"
    fit_record = out / f"{sample}_vetting.json"
    fit = json.loads(fit_record.read_text())["fit"]
    vetting = out / f"{sample}_keplerports_vetting.pkl"
    pd.DataFrame([dict(Model=fit["model"], medianMCMCTheta=np.array(fit["theta"]),
                       periodRange=fit["periodRange"], mesRange=fit["mesRange"])]).to_pickle(vetting)
    write_json(out / "keplerports-handoff.json",
               dict(sample=sample, workers=workers, grid=grid, stellar_catalog=star.name,
                    stellar_sha256=digest(star), vetting_model=vetting.name,
                    vetting_sha256=digest(vetting), model=fit["model"]))

    npers, nrads = grid["shape"]
    min_period, max_period = grid["period"]
    min_radius, max_radius = grid["radius"]
    min_flux, max_flux = grid["insolation"]
    worker_command = (
        f'python "$DRIVER" "$WORKER_ID" {workers} '
        f'{min_period} {max_period} {npers} {min_radius} {max_radius} {nrads} '
        f'"$INPUT_DIR/{star.name}" "$PDM_DIR" "$INPUT_DIR/{vetting.name}" '
        f'{quote(fit["model"])} "$OUTPUT_PREFIX" --min-flux {min_flux} --max-flux {max_flux}'
    )
    (out / "keplerports-worker.sh").write_text('#!/bin/sh\nset -eu\n' + worker_command + '\n')
    merge_command = f'python "$(dirname "$DRIVER")/accumulate.py" "$OUTPUT_PREFIX" --workers {workers}'
    (out / "keplerports-accumulate.sh").write_text('#!/bin/sh\nset -eu\n' + merge_command + '\n')


def check_cube(cube, stars, grid):
    """Check that the completeness sum covers the KDE grid and the selected stars."""
    period_min, period_max = grid["period"]
    radius_min, radius_max = grid["radius"]
    report = inspect_cube(cube, stars, dict(period_min=period_min, period_max=period_max,
                                             radius_min=radius_min, radius_max=radius_max))
    if report["stellar_only"] or report["cube_only"] or report["duplicate_ids"]:
        raise ValueError(
            f"{cube} does not match the stellar catalog "
            f"({report['stellar_only']} catalog-only, {report['cube_only']} cube-only, "
            f"{report['duplicate_ids']} duplicate cube IDs). "
            "For skipped targets, fit and build the planet catalog for the contributing stars."
        )
    return report


def resolve_path(name, config, config_dir, sample, options):
    """CLI paths are relative to the working directory, config paths to the config."""
    override = getattr(options, name)
    if override:
        return Path(override.format(sample=sample)).resolve()
    value = config[name]
    if isinstance(value, dict):
        value = value[sample]
    return (config_dir / value.format(sample=sample)).resolve()


def build_catalogs(command, out, sample, settings, stellar_catalog=None):
    from run_workflow import main as catalog_main

    steps = ["vetting"]
    if stellar_catalog:
        copyfile(stellar_catalog, out / f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt")
    else:
        steps.insert(0, "stars")
    if command == "all":
        steps.extend(["effectiveness", "observed-fp", "planets"])

    for step in steps:
        args = [step, "--sample", sample, "--output-dir", str(out)]
        if step == "stars":
            args.extend(["--raw-dir", settings["raw_dir"]])
        if settings["calibration_source"] == "archived":
            args.append("--use-archived")
        catalog_main(args)


def read_kde_for_sample(kde_file, log_period, log_radius, stellar_hash):
    if kde_file.suffix == ".npz":
        with np.load(kde_file) as archive:
            if ("stellar_ids_sha256" in archive and
                    archive["stellar_ids_sha256"].item() != stellar_hash):
                raise ValueError(f"{kde_file} was built for a different stellar catalog")
    return read_summary(kde_file, log_period, log_radius)


def reporting_bins(config):
    # Out-of-grid bins would silently report only their overlap with the KDE grid.
    bins = config["bins"]
    for axis, edges in bins.items():
        low, high = config["grid"][axis]
        if len(edges) < 2 or min(edges) < low or max(edges) > high or np.any(np.diff(edges) <= 0):
            raise ValueError(f"Invalid reporting edges for {axis}")
    return bins


def run_one(command, cfg, base, sample, options):
    steps = WORKFLOWS[command]
    creates_catalogs = "catalogs" in steps
    mode = "archived" if command == "benchmark" else options.mode or cfg["bootstrap"].get("mode", "corrected")
    settings = dict(cfg, sample=sample, mode=mode)
    inputs = {}

    def path(name):
        return resolve_path(name, cfg, base, sample, options)

    if "occurrence" in steps:
        inputs["cube"] = path("cube")
    if command == "benchmark":
        inputs["archive"] = path("archive")
    elif command == "occurrence":
        inputs["kde_input"] = path("kde_input")
    elif command == "figure":
        inputs["bins_input"] = path("bins_input")
    elif "kde" in steps and not creates_catalogs:
        inputs["catalog"] = path("catalog")

    star_filename = f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt"
    if options.stellar_catalog:
        inputs["stellar_catalog"] = path("stellar_catalog")
    elif "read stars" in steps and not creates_catalogs:
        inputs["stellar_catalog"] = STELLAR_CATALOGS / star_filename

    if creates_catalogs:
        if "stellar_catalog" not in inputs:
            settings["raw_dir"] = str(path("raw_dir"))
        settings["calibration_source"] = "archived" if options.use_archived else "refit"
        settings["workers"] = cfg["workers"] if options.workers is None else options.workers
        if settings["workers"] < 1:
            raise ValueError("Expected a positive worker count")
        grid = dict(cfg["cube_grid"])
        if isinstance(grid["insolation"], dict):
            grid["insolation"] = grid["insolation"][sample]
        settings["cube_grid"] = grid
    settings.update({key: str(filename) for key, filename in inputs.items()})

    manifest = run_manifest(command, settings, inputs)
    run_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
    out = path("run_dir") / cfg["name"] / sample / f"{mode}-{run_id}"
    out.mkdir(parents=True, exist_ok=True)
    print(out, flush=True)

    if "kde" in steps or "occurrence" in steps:
        log_period, log_radius = axes(cfg["grid"])
    if "occurrence" in steps:
        bins = reporting_bins(cfg)

    bins_file = inputs.get("bins_input", out / "bins.csv")
    for step in steps:
        if step == "catalogs":
            build_catalogs(command, out, sample, settings, inputs.get("stellar_catalog"))
        elif step == "handoff":
            write_handoff(out, sample, settings["cube_grid"], settings["workers"])
        elif step == "read stars":
            star_file = out / star_filename if creates_catalogs else inputs["stellar_catalog"]
            stars = pd.read_csv(star_file, usecols=["kepid"])
            stellar_hash = membership(stars)
            manifest["stellar_ids_sha256"] = stellar_hash
        elif step == "check cube":
            report = check_cube(inputs["cube"], stars, cfg["grid"])
            write_json(out / f"{sample}_completeness.json", report)
        elif step == "kde":
            catalog = out / f"dr25_{sample}_PCs_B20_ruwe.csv" if creates_catalogs else inputs["catalog"]
            # The published CSVs kept the left-hand ID from the false-positive table join.
            ids = pd.read_csv(catalog, usecols=lambda name: name in ("kepid", "kepid_x"))
            candidate_ids = ids["kepid"] if "kepid" in ids else ids["kepid_x"]
            if not candidate_ids.isin(stars.kepid).all():
                raise ValueError(f"{catalog} contains candidates outside the selected stellar catalog")
            mean_kde, std_kde, n_planets = make_planet_kde(
                catalog, log_period, log_radius, cfg["candidate"], cfg["bootstrap"], mode)
            np.savez(out / "kde.npz", log_period=log_period, log_radius=log_radius,
                     mean=mean_kde, std=std_kde, stellar_ids_sha256=stellar_hash)
            manifest["candidates"] = n_planets
        elif step == "occurrence":
            if command == "benchmark":
                mean_kde, std_kde = read_summary(inputs["archive"], log_period, log_radius)
            elif command == "occurrence":
                mean_kde, std_kde = read_kde_for_sample(
                    inputs["kde_input"], log_period, log_radius, stellar_hash)
            summed_completeness = completeness(inputs["cube"], log_period, log_radius, sample)
            table = bin_occurrence(mean_kde, std_kde, summed_completeness, log_period, log_radius, bins)
            table.to_csv(bins_file, index=False)
        elif step == "figure":
            from matplotlib import pyplot as plt

            figure = radius_figure(pd.read_csv(bins_file), sample)
            figure.savefig(out / "radius-valley.png", dpi=160)
            plt.close(figure)

    manifest["outputs_sha256"] = {p.name: digest(p) for p in sorted(out.iterdir())
                                  if p.is_file() and p.name != "manifest.json"}
    write_json(out / "manifest.json", manifest)
    return out


def run_manifest(stage, settings, inputs):
    """Record the configuration and identify the inputs used for this run."""
    checksums = {str(p): digest(p) for p in inputs.values()}
    sample = settings["sample"]
    if stage == "benchmark" and "paper_inputs_sha256" in settings:
        for key, expected in settings["paper_inputs_sha256"][sample].items():
            if checksums[str(inputs[key])] != expected:
                raise ValueError(f"{sample} {key} checksum differs from the paper configuration")

    sources = {name: digest(PROJECT / name) for name in
               ("code/project_paths.py", "run_workflow.py", "occurrence_workflow.py", "code/planet_kde.py", "code/radius_occurrence.py",
                "code/build_catalogs.py", "code/build_planet_catalog.py", "code/catalog_calibration.py", "code/dr25Models.py",
                "code/fit_vetting_completeness.py", "code/fit_fp_effectiveness.py", "code/fit_observed_fp_rate.py")}
    if stage in ("all", "handoff"):
        files = []
        if "raw_dir" in settings and "stellar_catalog" not in inputs:
            raw = Path(settings["raw_dir"])
            files.append(DATA / "DR25_DEModel_NoisyTargetList.txt")
            for name in ("dr25_stellar_archive.txt", "dr25_stellar_supp_archive.txt",
                         "apj_table1_published.txt", "apj_B20.txt", "ajab8a33t1_mrt.txt"):
                path = raw / name
                files.append(path if path.exists() else path.with_suffix(".txt.zip"))
        if settings["calibration_source"] == "archived":
            files.extend([DATA / "catalog_vetting_fits.json",
                          STELLAR_CATALOGS / f"dr25_stellar_supp_gaia_clean_B20_ruwe_{sample}.txt"])
            if stage == "all":
                files.append(DATA / "catalog_reliability_fits.json")
        else:
            files.extend([DATA / "kplr_dr25_inj1_tces.txt",
                          DATA / "DR25-Injected-Recovered-OnTarget-Planet-TCEs-1-1-Prat.txt"])
            if stage == "all":
                for run in ("inv", "scr1", "scr2", "scr3"):
                    files.extend([DATA / f"kplr_dr25_{run}_tces.txt", DATA / f"kplr_droplist_{run}.txt"])
                files.append(DATA / "kplr_dr25_obs_tces.txt")
        if stage == "all":
            files.extend([KOI_FPP, KOI_ARCHIVE])
        checksums.update({str(p): digest(p) for p in files})
        sources["workflow.json"] = digest(CATALOG_CONFIG)
        sources["completenessContours/accumulate.py"] = digest(PROJECT / "completenessContours/accumulate.py")
        for name in ("compute_num_completeness_mproc_insol_s.py", "compute_num_completeness_w_ve_insol_s.py"):
            sources[name] = digest(PROJECT / "completenessContours" / name)
    revision = subprocess.check_output(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], text=True).strip()
    return dict(config=settings, inputs_sha256=checksums, code_sha256=sources, revision=revision)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=WORKFLOWS)
    parser.add_argument("--config", type=Path, default=ANALYSIS_CONFIG)
    parser.add_argument("--sample", nargs="+", choices=["F", "G", "K", "FGK"])
    parser.add_argument("--use-archived", action="store_true", help="Import paper calibrations in all or handoff")
    parser.add_argument("--mode", choices=["legacy", "corrected"])
    parser.add_argument("--workers", type=int, help="Worker count for a completeness handoff")
    for opt in ("cube", "archive", "catalog", "raw-dir", "run-dir", "kde-input", "stellar-catalog", "bins-input"):
        parser.add_argument("--" + opt)
    args = parser.parse_args(argv)
    if args.stellar_catalog and args.stage in ("benchmark", "figure"):
        parser.error("--stellar-catalog applies to the rebuild stages")
    for stage, option in (("occurrence", "kde_input"), ("figure", "bins_input")):
        value = getattr(args, option)
        flag = "--" + option.replace("_", "-")
        if args.stage == stage and not value:
            parser.error(f"{stage} requires {flag}")
        if args.stage != stage and value:
            parser.error(f"{flag} applies to the {stage} stage")
    cfg = json.loads(args.config.read_text())
    if args.stage in ("handoff", "all") and (
            "workers" not in cfg or "insolation" not in cfg["cube_grid"]):
        defaults = json.loads(ANALYSIS_CONFIG.read_text())
        cfg.setdefault("workers", defaults["workers"])
        cfg["cube_grid"].setdefault("insolation", defaults["cube_grid"]["insolation"])
    for sample in args.sample or cfg["samples"]:
        run_one(args.stage, cfg, args.config.resolve().parent, sample, args)


if __name__ == "__main__":
    main()
