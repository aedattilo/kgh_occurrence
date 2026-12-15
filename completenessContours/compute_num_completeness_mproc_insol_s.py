import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
import compute_num_completeness_w_ve_insol_s as kp

def read_stellar_table(filename):
    kic = pd.read_csv(filename)
    print("length of kic IDs: " + str(len(kic.kepid)))
    print("length of unique kic IDs: " + str(len(np.unique(kic.kepid))))
    all_datas = []
    all_keys = []
    for i in range(len(kic.kepid)):
        cur = kp.kepler_single_comp_data()
        cur.id = kic.kepid[i]
        cur.rstar = kic.radius[i]
        cur.logg = kic.logg[i]
        cur.teff = kic.teff[i]
        cur.dataspan = kic.dataspan[i]
        cur.dutycycle = kic.dutycycle[i]
        cur.limbcoeffs = np.array([kic.limbdark_coeff1[i], kic.limbdark_coeff2[i], kic.limbdark_coeff3[i], kic.limbdark_coeff4[i]])
        cur.cdppSlopeLong = kic.cdppslplong[i]
        cur.cdppSlopeShort = kic.cdppslpshrt[i]
        all_datas.append(cur)
        all_keys.append(cur.id)
    # Now zip it all together into dictionary with kic as key
    stellar_dict = dict(zip(all_keys, all_datas))
    print("length of stellar_dict: " + str(len(stellar_dict)))
    return stellar_dict, kic.kepid, kic

def nas_multi_grid_dr25(worker_id, n_workers, min_period, max_period,
                        n_period, min_rp, max_rp, n_rp, stellar_database,
                        planet_metric_path, ve_data_file, ve_model_name,
                        output_prefix, extrap_value=None, *, min_flux=0.1, max_flux=1000.):
    if not 0 <= worker_id < n_workers:
        raise ValueError("Worker ID must be between 0 and n_workers - 1")
    if not 0 < min_flux < max_flux < np.inf:
        raise ValueError("Insolation bounds must be positive, finite and increasing")

    period_days = np.linspace(min_period, max_period, n_period)
    radius_earth = np.linspace(min_rp, max_rp, n_rp)
    stars_by_id, kiclist, stars = read_stellar_table(stellar_database)
    worker_targets = np.sort(kiclist)[worker_id::n_workers]

    n_teff_bins = 10
    teff_min, teff_max = stars.teff.min(), stars.teff.max()
    teff_counts = np.zeros(n_teff_bins, dtype=int)
    teff_sums = np.zeros(n_teff_bins)
    # Period–radius detection and total, then insolation–radius total and Teff planes.
    summed_completeness = np.zeros((3 + n_teff_bins, n_rp, n_period))
    contributed = []
    skipped = []
    detection_model = None
    metrics = Path(planet_metric_path)

    for target in worker_targets:
        stem = f"kplr{target:09d}_dr25"
        missing = [kind for kind in ("window", "onesigdepth")
                   if not (metrics / f"{stem}_{kind}.fits").is_file()]
        if missing:
            skipped.append((target, "missing " + ", ".join(missing)))
            continue

        star = stars_by_id[target]
        star.period_want = period_days
        star.rp_want = radius_earth
        star.ecc = 0.0
        star.planet_detection_metric_path = planet_metric_path
        star.ve_fit_filename = ve_data_file
        star.ve_model_name = ve_model_name
        star.extrap_value = extrap_value
        star.minFlux = min_flux
        star.maxFlux = max_flux

        probdet, probtot, detection_model, probtot_insol = kp.kepler_single_comp_dr25(
            star, DEMod=detection_model)
        if not all(np.isfinite(plane).all() for plane in (probdet, probtot, probtot_insol)):
            skipped.append((target, "nonfinite completeness"))
            continue

        summed_completeness[0] += probdet
        summed_completeness[1] += probtot
        summed_completeness[2] += probtot_insol
        # Preserve the historical uniform Teff bins and include the hottest star.
        teff_bin = 0
        if teff_max > teff_min:
            position = n_teff_bins * (star.teff - teff_min) / (teff_max - teff_min)
            teff_bin = min(int(position), n_teff_bins - 1)
        summed_completeness[3 + teff_bin] += probtot_insol
        teff_counts[teff_bin] += 1
        teff_sums[teff_bin] += star.teff
        contributed.append(target)

    cube = fits.PrimaryHDU(summed_completeness)
    header = cube.header
    header.update(dict(MINPER=min_period, MAXPER=max_period, NPER=n_period,
                       MINRP=min_rp, MAXRP=max_rp, NRP=n_rp,
                       MINFLX=min_flux, MAXFLX=max_flux,
                       MINTEFF=teff_min, MAXTEFF=teff_max, NTEFF=n_teff_bins,
                       STELDATA=str(stellar_database), DEFILE=str(ve_data_file), DEMODEL=ve_model_name,
                       WORKERID=worker_id, NWORKERS=n_workers, EXTRAP=extrap_value,
                       STARHASH=sha256(Path(stellar_database).read_bytes()).hexdigest()))
    if ve_data_file != "none":
        header["VETHASH"] = sha256(Path(ve_data_file).read_bytes()).hexdigest()
    else:
        header["VETHASH"] = "none"
    for i, count in enumerate(teff_counts):
        header[f"NSTEFF{i}"] = int(count)
        header[f"MEANT{i}"] = teff_sums[i] / count if count else None

    targets = fits.BinTableHDU.from_columns([
        fits.Column(name="kiclist", format="J", array=contributed)
    ], name="TARGETS")
    rejected = fits.BinTableHDU.from_columns([
        fits.Column(name="kiclist", format="J", array=[target for target, _ in skipped]),
        fits.Column(name="reason", format="40A", array=[reason for _, reason in skipped])
    ], name="SKIPPED")
    output = f"{output_prefix}__{worker_id:04d}.fits.gz"
    fits.HDUList([cube, targets, rejected]).writeto(output, overwrite=False)
    print(f"Wrote {output}: {len(contributed)} contributing, {len(skipped)} skipped")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker_id", type=int,
                        help="Unique worker ID number")
    parser.add_argument("n_workers", type=int,
                        help="Total number of workers")
    parser.add_argument("min_period", type=float,
                        help="Orbital period lower limit")
    parser.add_argument("max_period", type=float,
                        help="Orbital period upper limit")
    parser.add_argument("n_period", type=int,
                        help="Number of steps in grid over orbital period")
    parser.add_argument("min_rp", type=float,
                        help="Planet radius lower limit")
    parser.add_argument("max_rp", type=float,
                        help="Planet radius upper limit")
    parser.add_argument("n_rp", type=int,
                        help="Number of steps in grid over planet radius")
    parser.add_argument("stellar_database", type=str,
                        help="name of stellar table filename")
    parser.add_argument("planet_metric_path", type=str,
                        help="Path to the planet detection metric files")
    parser.add_argument("ve_data_file", type=str,
                        help="filename of the vetting efficiency data file")
    parser.add_argument("ve_model_name", type=str,
                        help="name of the vetting efficiency model")
    parser.add_argument("output_prefix", type=str,
                        help="Prefix for output files")
    parser.add_argument("extrap_value", type=float, nargs='?', default=None,
                        help="extrapolation value for insolation computation")
    parser.add_argument("--min-flux", type=float, default=0.1, help="Minimum insolation in Earth units")
    parser.add_argument("--max-flux", type=float, default=1000., help="Maximum insolation in Earth units")
    args = parser.parse_args()
    outputresult = nas_multi_grid_dr25(args.worker_id, args.n_workers,
                                        args.min_period, args.max_period, args.n_period,
                                        args.min_rp, args.max_rp, args.n_rp,
                                        args.stellar_database,
                                        args.planet_metric_path,
                                        args.ve_data_file,
                                        args.ve_model_name,
                                        args.output_prefix,
                                        args.extrap_value, min_flux=args.min_flux, max_flux=args.max_flux)
