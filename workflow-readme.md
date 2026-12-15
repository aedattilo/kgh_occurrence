## Compute occurrence yourself

Run the commands below. Use the same stellar selection for the planet catalog and completeness cube. The published candidate and KDE domain spans 1–500 days and 0.4–22 Earth radii. The radius-valley plot shows the 1–100 day interval over 1–4 Earth radii. To change only the displayed or reported interval, edit the reporting bins and keep the wider candidate domain.

### 1. Build the stellar and planet catalogs

```sh
python run_workflow.py catalogs --sample FGK --output-dir outputs/fgk
```

This builds the stellar sample, fits vetting completeness, false-positive effectiveness and the observed false-positive rate, then writes the KOI and candidate catalogs with total reliability. Fresh fits require `emcee` and use 10,000 steps and seed 25 by default. Add `--use-archived` to use the released fit parameters for the original stellar membership.

| Directory | Catalog inputs |
| --- | --- |
| `stellarCatalogs/` | `dr25_stellar_archive.txt` and `dr25_stellar_supp_archive.txt` (also accepted as single-file `.txt.zip` archives), `apj_table1_published.txt`, `apj_B20.txt`, and `ajab8a33t1_mrt.txt` |
| `data/` | The DR25 noisy-target list, recovered-injection list, event tables and droplists, astrophysical false-positive probabilities, and archived fit JSON files |
| `koiCatalogs/` | `dr25_kois_archive.txt` |

Edit [workflow.json](workflow.json) to set the stellar samples, catalog output directory, paths to completeness cubes, and catalog cuts. Command-line options override the file. Config paths are relative to that config file. Command-line paths are relative to the working directory.

To run one stage at a time, replace `catalogs` with `stars`, `vetting`, `effectiveness`, `observed-fp`, or `planets` and use the same output directory. The `completeness` stage reads an existing cube and reports its grid bounds and stellar membership. `run_workflow.py all` builds the catalogs and includes that report.

### 2. Generate a completeness cube with KeplerPORTs

You can use an existing cube for the same stellar selection. To generate a new one, prepare the stellar sample, vetting-model pickle, and worker command.

```sh
python run_workflow.py analysis handoff --sample FGK --workers 8
```

The handoff prints a directory containing the stellar catalog, vetting pickle, worker and accumulator commands, and `keplerports-handoff.json`. The JSON records the grid, sample, worker count, and input hashes. Set the insolation bounds in `cube_grid.insolation` in [the analysis config](configs/radius_valley.json). On the cluster, set `DRIVER` to the absolute path to `completenessContours/compute_num_completeness_mproc_insol_s.py`, `INPUT_DIR` to the handoff directory, and `PDM_DIR` to the DR25 window-function and one-sigma-depth FITS files. The worker uses the three detection-efficiency tables in `completenessContours/` and needs `h5py`. Use SciPy earlier than 1.14 for the current worker code, which uses `interp2d`.

Set a common `OUTPUT_PREFIX`. Run `sh "$INPUT_DIR/keplerports-worker.sh"` once per worker, with `WORKER_ID` from zero through one less than the handoff worker count. After the workers finish, run the generated accumulator command.

```sh
sh "$INPUT_DIR/keplerports-accumulate.sh"
# Equivalent with the explicit worker count:
python completenessContours/accumulate.py /path/to/fgk_completeness --workers 8
```

This writes `/path/to/fgk_completeness__.fits.gz`. You can inspect the cube against the catalog from step 1 before computing occurrence. The merged FITS `SKIPPED` table lists targets that had missing inputs or nonfinite results.

```sh
python run_workflow.py completeness --sample FGK --output-dir outputs/fgk \
  --cube /path/to/fgk_completeness__.fits.gz
```

### 3. Build the KDE and compute occurrence

Use the candidate catalog from step 1 and the matching completeness cube. The `replay` command builds the KDE, integrates occurrence in the configured bins, and saves the radius-valley figure.

```sh
python run_workflow.py analysis replay --sample FGK \
  --catalog outputs/fgk/dr25_FGK_PCs_B20_ruwe.csv \
  --stellar-catalog outputs/fgk/dr25_stellar_supp_gaia_clean_B20_ruwe_FGK.txt \
  --cube /path/to/fgk_completeness__.fits.gz
```

For a newly built cube, the runner checks that the KDE grid fits inside the cube and that the stellar catalog and contributing FITS targets match. If workers excluded targets, use the FITS target list to select the contributing stars, rerun the fits and planet catalog on that selection, and regenerate the cube with the corresponding vetting fit. Use `analysis handoff --stellar-catalog` to start from the filtered stellar table. Pass the same stellar catalog to `replay` or `occurrence`.

The default uses corrected bootstrap weights. Use `--mode legacy` to replay the original weighting. The run directory contains `kde.npz`, `bins.csv`, `radius-valley.png`, and a manifest with settings and hashes. Edit [configs/radius_valley.json](configs/radius_valley.json), or pass a copy with `--config`, to change candidate cuts, the KDE grid, bandwidths, seed, or bins.

To integrate an existing KDE with different reporting bins, use `analysis occurrence` with `--kde-input /path/to/kde.npz`, the matching `--cube`, `--stellar-catalog`, and a config with the updated bins. Keep the fine grid in the config the same as the grid stored in the KDE.

To redraw an existing occurrence table, use `python run_workflow.py analysis figure --sample FGK --bins-input /path/to/bins.csv`.

For the two-dimensional figure, pass all three matched products to the map script. It shows planets per 100 stars and displays empty or low-completeness cells as upper limits, following the original notebook.

```sh
python code/occurrence_map.py --sample FGK \
  --catalog outputs/fgk/dr25_FGK_PCs_B20_ruwe.csv \
  --cube /path/to/fgk_completeness__.fits.gz \
  --kde /path/to/run/kde.npz --output outputs/fgk-occurrence-map.pdf
```

If the completeness cube is already available, `python run_workflow.py analysis all --sample FGK --cube /path/to/fgk_completeness__.fits.gz` runs the catalog, KDE, occurrence, and radius-valley figure stages together. The external worker and accumulator run separately.