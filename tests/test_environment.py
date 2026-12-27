"""
test_environment.py
--------------------
STEP 1 environment verification test for Groundwater_Quantum_Project.

Run with:
    pytest tests/test_environment.py -v

or directly:
    python tests/test_environment.py

This test does NOT touch any real data. It only verifies that:
1. The Python interpreter meets the minimum version.
2. All required third-party packages import successfully.
3. The configuration file loads and resolves paths correctly.
4. The expected directory structure exists.
"""

import sys
import importlib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "yaml",          # pyyaml
    "sklearn",       # scikit-learn
    "joblib",
    "tensorflow",
    "rasterio",
    "geopandas",
    "shapely",
    "fiona",
    "pyproj",
    "rioxarray",
    "matplotlib",
    "seaborn",
    "jinja2",
    "flask",
]

EXPECTED_DIRS = [
    "data/raw", "data/external", "data/processed", "data/groundwater", "data/synthetic_test",
    "gis/boundaries", "gis/rasters", "gis/vectors", "gis/derived", "gis/outputs",
    "src/config", "src/data", "src/download", "src/validation", "src/gis",
    "src/features", "src/preprocessing", "src/models", "src/optimization",
    "src/evaluation", "src/mapping", "src/visualization", "src/reporting", "src/utilities",
    "notebooks",
    "models/random_forest", "models/dnn", "models/cnn", "models/quantum_inspired",
    "results/data", "results/metrics", "results/predictions", "results/validation",
    "results/optimization", "results/maps", "results/statistics",
    "figures/gis", "figures/models", "figures/validation", "figures/maps", "figures/optimization",
    "reports", "presentation", "tests", "logs", "config",
]


def test_python_version():
    assert sys.version_info >= (3, 9), (
        f"Python 3.9+ required, found {sys.version_info.major}.{sys.version_info.minor}"
    )


@pytest.mark.parametrize("package_name", REQUIRED_PACKAGES)
def test_package_import(package_name):
    try:
        importlib.import_module(package_name)
    except ImportError as exc:
        pytest.fail(f"Required package '{package_name}' failed to import: {exc}")


def test_config_loads():
    from src.config.config_loader import load_config, get_path

    cfg = load_config()
    assert cfg["project"]["name"] == "Groundwater_Quantum_Project"
    assert cfg["study_area"]["name"] == "Anantapur District"

    raw_path = get_path(cfg, "data", "raw")
    assert raw_path.exists(), f"Configured raw data path does not exist: {raw_path}"


@pytest.mark.parametrize("rel_dir", EXPECTED_DIRS)
def test_directory_exists(rel_dir):
    full_path = PROJECT_ROOT / rel_dir
    assert full_path.is_dir(), f"Expected directory missing: {full_path}"


if __name__ == "__main__":
    # Allow running this file directly without pytest for a quick check.
    raise SystemExit(pytest.main([__file__, "-v"]))
