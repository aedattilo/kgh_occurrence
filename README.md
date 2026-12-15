# kgh_occurrence

This repository contains the code for Dattilo, Batalha, & Bryson (2023), [A Unified Treatment of Kepler Occurrence to Trace Planet Evolution. I. Methodology](https://doi.org/10.3847/1538-3881/acebc8).
The paper's supplementary data are archived on [Zenodo](https://doi.org/10.5281/zenodo.25249408).

## Recreate the plots with archived occurrence products

Start with the original public notebooks. They use the archived planet kernel density estimates (KDEs) and completeness cubes.

| Notebook | Inputs |
| --- | --- |
| [Period–radius occurrence map](examples/2d_grid-public.ipynb) | FGK KDE, completeness cube, and planet-candidate catalog |
| [Radius valley by stellar type](examples/benchmark_radiusValley-PUBLIC.ipynb) | F, G, K, and FGK KDEs and completeness cubes |

Place the inputs in these directories at the checkout root. Keep the filenames
and file extensions shown below.

| Directory | Files |
| --- | --- |
| `kde/` | `out0827_{SAMPLE}_sboot_1000__avg.npy`, where `SAMPLE` is `F`, `G`, `K`, or `FGK` |
| `completenessContours/` | `out0819_F_insol.fits.gz`, `out0819_G_insol.fits.gz`, `out0819_FGK_insol.fits.gz`, and `out0913_K_insol.fits.gz` |
| `koiCatalogs/` | `dr25_FGK_PCs_B20_ruwe.csv` for Figure 4 |

The [Zenodo release](https://zenodo.org/records/25249408) supplies the KDEs, completeness cubes, and candidate catalogs.

To make the same plots from the command line, return to the checkout root and run

```sh
python run_workflow.py analysis benchmark --sample F G K FGK
python code/occurrence_map.py --output outputs/fgk-occurrence-map.pdf
```

## How the workflow fits together

```text
Kepler DR25 + Berger stellar tables
  |
  v
Selected stellar catalog (F, G, K, or FGK)
  |
  +--> Vetting fit --> KeplerPORTs workers --> accumulate.py --> FITS cube
  |
  +--> False-positive fits --> Planet catalog + reliability --> Observed KDE

Observed KDE + matched FITS cube --> Binned occurrence --> Radius valley
Observed KDE + matched FITS cube + candidate catalog -----> 2D occurrence map
```

[run_workflow.py](run_workflow.py) runs the catalog stages and dispatches the analysis commands. Use `catalogs` to build the stellar and planet catalogs, `analysis handoff` to prepare the external KeplerPORTs job, and `analysis replay` to build a KDE and calculate occurrence with a matching cube. The [map script](code/occurrence_map.py) draws the 2D map from those products.

## Citation

If you use this code, please cite the paper. If you use the archived data, please also cite the Zenodo dataset.

- Dattilo, A., Batalha, N. M., & Bryson, S. (2023). *A Unified Treatment of Kepler
  Occurrence to Trace Planet Evolution. I. Methodology*. The Astronomical
  Journal, 166(3), 122. [Paper DOI](https://doi.org/10.3847/1538-3881/acebc8)
- Dattilo, A. (2026). *A Unified Treatment of Kepler Occurrence to Trace Planet
  Evolution: Supplemental Data*. Zenodo.
  [Dataset DOI](https://doi.org/10.5281/zenodo.25249408)
