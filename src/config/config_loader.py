"""
config_loader.py
-----------------
Central configuration loader for the Groundwater_Quantum_Project.

Every other script MUST import and use this module to obtain paths and
settings rather than hard-coding them. This keeps the whole project
portable between machines (e.g. moving from this sandbox to a personal
Windows/VS Code setup).

Usage:
    from src.config.config_loader import load_config, get_path

    cfg = load_config()
    raw_dir = get_path(cfg, "data", "raw")
"""

from pathlib import Path
import yaml

# This file lives at <project_root>/src/config/config_loader.py
# so project_root is two levels up.
_THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Load the master YAML configuration file."""
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {config_path}. "
            "Make sure you are running from within the project, "
            "and that config/config.yaml exists."
        )
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_path(cfg: dict, category: str, key: str) -> Path:
    """
    Resolve a configured relative path to an absolute Path object.

    Example:
        get_path(cfg, "data", "raw") -> PROJECT_ROOT / "data" / "raw"
    """
    try:
        rel = cfg["paths"][category][key]
    except KeyError as exc:
        raise KeyError(
            f"Path category='{category}' key='{key}' not found in config.yaml"
        ) from exc
    return (PROJECT_ROOT / rel).resolve()


def get_simple_path(cfg: dict, key: str) -> Path:
    """Resolve a top-level (non-nested) path entry, e.g. 'reports', 'logs'."""
    rel = cfg["paths"][key]
    return (PROJECT_ROOT / rel).resolve()


if __name__ == "__main__":
    # Quick manual check when run directly.
    cfg = load_config()
    print("Project root :", PROJECT_ROOT)
    print("Project name :", cfg["project"]["name"])
    print("Study area   :", cfg["study_area"]["name"], ",", cfg["study_area"]["state"])
    print("Raw data dir :", get_path(cfg, "data", "raw"))
    print("Reports dir  :", get_simple_path(cfg, "reports"))
