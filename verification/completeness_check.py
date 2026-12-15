"""Exercise completeness bookkeeping with small, deterministic worker outputs."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from astropy.io import fits
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "completenessContours")]
from accumulate import accumulate
from compute_num_completeness_mproc_insol_s import nas_multi_grid_dr25
from occurrence_workflow import check_cube


class CompletenessTest(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.stars = self.directory / "stars.csv"
        catalog = pd.DataFrame(dict(kepid=[1, 2, 3, 4, 5], teff=[4500, 4520, 5300, 5500, 4560],
                                    radius=1., logg=4.4, dataspan=1400, dutycycle=0.9,
                                    cdppslplong=0., cdppslpshrt=0.,
                                    **{f"limbdark_coeff{i}": 0.1 for i in range(1, 5)}))
        catalog.to_csv(self.stars, index=False)
        for target in (1, 2, 3, 4, 5):
            (self.directory / f"kplr{target:09d}_dr25_window.fits").touch()
            if target != 4:
                (self.directory / f"kplr{target:09d}_dr25_onesigdepth.fits").touch()

    def worker(self, prefix, number, workers, max_period=10):
        def target_planes(star, DEMod):
            plane = np.full((4, 5), np.nan if star.id == 3 else star.id)
            return plane, 2 * plane, None, 3 * plane

        with patch("compute_num_completeness_mproc_insol_s.kp.kepler_single_comp_dr25", target_planes):
            nas_multi_grid_dr25(number, workers, 1, max_period, 5, 0.5, 5., 4,
                                self.stars, self.directory, "none", "test", prefix)

    def test_worker_partition_and_membership(self):
        single = self.directory / "single"
        split = self.directory / "split"
        self.worker(single, 0, 1)
        for i in range(2):
            self.worker(split, i, 2)
        with fits.open(accumulate(single, 1)) as a, fits.open(accumulate(split, 2)) as b:
            np.testing.assert_array_equal(a[0].data, b[0].data)
            np.testing.assert_array_equal(b[0].data[:4, 0, 0], [8, 16, 24, 24])
            self.assertEqual(list(b[1].data["kiclist"]), [1, 5, 2])
            self.assertEqual(list(b["SKIPPED"].data["kiclist"]), [3, 4])
            self.assertEqual(b[0].header["NSTEFF0"], 3)
            self.assertAlmostEqual(b[0].header["MEANT0"], (4500 + 4520 + 4560) / 3)
            self.assertEqual(b[0].header["NSTEFF1"], 0)
            self.assertIsNone(b[0].header["MEANT1"])
        grid = dict(period=[1, 10], radius=[0.5, 5])
        cube = split.with_name(f"{split.name}__.fits.gz")
        self.assertEqual(check_cube(cube, pd.DataFrame(dict(kepid=[1, 2, 5])), grid)["targets"], 3)
        with self.assertRaisesRegex(ValueError, "catalog-only"):
            check_cube(cube, pd.read_csv(self.stars), grid)
        with self.assertRaisesRegex(ValueError, "outside cube range"):
            check_cube(cube, pd.DataFrame(dict(kepid=[1, 2, 5])), dict(period=[1, 11], radius=[0.5, 5]))
        with self.assertRaisesRegex(OSError, "already exists"):
            accumulate(split, 2)

    def test_missing_incompatible_and_duplicate_workers(self):
        prefix = self.directory / "invalid"
        self.worker(prefix, 0, 2)
        with self.assertRaisesRegex(FileNotFoundError, "Missing worker IDs.*1"):
            accumulate(prefix, 2)
        self.worker(prefix, 1, 2, max_period=11)
        with self.assertRaisesRegex(ValueError, "MAXPER"):
            accumulate(prefix, 2)

        duplicate = self.directory / "duplicate"
        for i in range(2):
            self.worker(duplicate, i, 2)
        worker_path = self.directory / "duplicate__0001.fits.gz"
        with fits.open(worker_path) as worker:
            worker[1].data["kiclist"][0] = 1
            temporary_fits = self.directory / "duplicate-test.fits.gz"
            worker.writeto(temporary_fits)
        temporary_fits.replace(worker_path)
        with self.assertRaisesRegex(ValueError, "Duplicate Kepler IDs"):
            accumulate(duplicate, 2)


if __name__ == "__main__":
    main()
