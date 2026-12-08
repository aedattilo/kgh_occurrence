"""Standard locations in a checkout with the Zenodo inputs unpacked alongside the code."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
STELLAR_CATALOGS = PROJECT / "stellarCatalogs"
KOI_ARCHIVE = PROJECT / "koiCatalogs/dr25_kois_archive.txt"
KOI_FPP = DATA / "q1_q17_dr25_koifpp.txt"
CATALOG_CONFIG = PROJECT / "workflow.json"
ANALYSIS_CONFIG = PROJECT / "configs/radius_valley.json"
