"""Sum the numbered FITS cubes from a KeplerPORTs worker run."""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits


def accumulate(worker_files, output):
    target_lists = []
    for worker_number, filename in enumerate(worker_files):
        with fits.open(filename) as worker:
            if worker_number == 0:
                header = worker[0].header.copy(strip=True)
                summed_completeness = worker[0].data.copy()
            else:
                summed_completeness += worker[0].data
            target_lists.append(np.array(worker[1].data["kiclist"], dtype=np.int32))

    cube = fits.PrimaryHDU(summed_completeness, header=header)
    kiclist = fits.Column(name="kiclist", format="J", array=np.concatenate(target_lists))
    targets = fits.BinTableHDU.from_columns([kiclist])
    fits.HDUList([cube, targets]).writeto(output, overwrite=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="The same OUTPUT_PREFIX used to run the workers")
    args = parser.parse_args()

    prefix = args.prefix
    worker_files = sorted(prefix.parent.glob(f"{prefix.name}__[0-9][0-9][0-9][0-9].fits.gz"))
    if not worker_files:
        parser.error(f"No worker FITS cubes found for prefix {prefix}")
    output = prefix.with_name(f"{prefix.name}__.fits.gz")
    accumulate(worker_files, output)
    print(f"Wrote {output} from {len(worker_files)} worker files")


if __name__ == "__main__":
    main()
