"""Sum the numbered FITS cubes from a complete KeplerPORTs worker run."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits


GRID_AND_INPUTS = (
    "MINPER", "MAXPER", "NPER", "MINRP", "MAXRP", "NRP",
    "MINFLX", "MAXFLX", "MINTEFF", "MAXTEFF", "NTEFF",
    "STARHASH", "VETHASH", "DEMODEL", "EXTRAP",
)


def accumulate(prefix, n_workers):
    prefix = Path(prefix)
    if n_workers < 1:
        raise ValueError("Expected a positive worker count")
    worker_files = [prefix.with_name(f"{prefix.name}__{i:04d}.fits.gz") for i in range(n_workers)]
    missing = [str(i) for i, filename in enumerate(worker_files) if not filename.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing worker IDs for {prefix}: {', '.join(missing)}")

    target_lists = []
    skipped_lists = []
    for worker_number, filename in enumerate(worker_files):
        with fits.open(filename) as worker:
            header = worker[0].header
            if header["WORKERID"] != worker_number or header["NWORKERS"] != n_workers:
                raise ValueError(f"{filename} belongs to a different worker assignment")
            if worker_number == 0:
                merged_header = header.copy(strip=True)
                summed_completeness = worker[0].data.copy()
                teff_counts = np.zeros(header["NTEFF"], dtype=int)
                teff_sums = np.zeros(header["NTEFF"])
            else:
                mismatched = [key for key in GRID_AND_INPUTS if header[key] != merged_header[key]]
                if mismatched or worker[0].data.shape != summed_completeness.shape:
                    raise ValueError(f"{filename} has an incompatible cube or inputs: {mismatched}")
                summed_completeness += worker[0].data

            target_lists.append(np.array(worker[1].data["kiclist"], dtype=np.int32))
            skipped_lists.append(worker["SKIPPED"].data.copy())
            for i in range(len(teff_counts)):
                count = header[f"NSTEFF{i}"]
                teff_counts[i] += count
                if count:
                    teff_sums[i] += count * header[f"MEANT{i}"]

    kic_ids = np.concatenate(target_lists)
    skipped_ids = np.concatenate([rows["kiclist"] for rows in skipped_lists])
    all_ids = np.concatenate([kic_ids, skipped_ids])
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Duplicate Kepler IDs in worker target lists")
    del merged_header["WORKERID"]
    for i, count in enumerate(teff_counts):
        merged_header[f"NSTEFF{i}"] = int(count)
        merged_header[f"MEANT{i}"] = teff_sums[i] / count if count else None

    cube = fits.PrimaryHDU(summed_completeness, header=merged_header)
    targets = fits.BinTableHDU.from_columns([
        fits.Column(name="kiclist", format="J", array=kic_ids)
    ], name="TARGETS")
    skipped = fits.BinTableHDU.from_columns([
        fits.Column(name="kiclist", format="J", array=skipped_ids),
        fits.Column(name="reason", format="40A",
                    array=np.concatenate([rows["reason"] for rows in skipped_lists]))
    ], name="SKIPPED")
    output = prefix.with_name(f"{prefix.name}__.fits.gz")
    fits.HDUList([cube, targets, skipped]).writeto(output, overwrite=False)
    print(f"Wrote {output} from {n_workers} workers: {len(kic_ids)} contributing, {len(skipped_ids)} skipped")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="The same OUTPUT_PREFIX used to run the workers")
    parser.add_argument("--workers", type=int, required=True, help="Expected number of workers")
    args = parser.parse_args()
    accumulate(args.prefix, args.workers)


if __name__ == "__main__":
    main()
