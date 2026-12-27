"""Create readable JSON summaries and SVG diagrams for saved joblib artifacts."""

from __future__ import annotations

import html
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = ROOT / "models"
SEARCH_ROOTS = (MODEL_ROOT, ROOT / "archive")
SKIP_PARTS = {".venv", "venv", "__pycache__", ".pytest_cache"}

FEATURE_NAMES = [
    "elevation_m",
    "slope_deg",
    "profile_curvature",
    "twi",
    "drainage_density_km_per_km2",
    "dist_to_drainage_m",
    "dist_to_waterbody_m",
    "aspect_sin",
    "aspect_cos",
]


def json_value(value: Any) -> Any:
    """Convert estimator metadata to JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return [json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def simple_parameters(estimator: Any) -> dict[str, Any]:
    if not hasattr(estimator, "get_params"):
        return {}
    params = estimator.get_params(deep=False)
    useful = (
        "n_estimators",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "criterion",
        "class_weight",
        "random_state",
        "n_jobs",
        "learning_rate",
        "with_mean",
        "with_std",
    )
    return {name: json_value(params[name]) for name in useful if name in params}


def summarize_component(name: str, component: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "name": name,
        "type": f"{type(component).__module__}.{type(component).__name__}",
    }
    parameters = simple_parameters(component)
    if parameters:
        summary["parameters"] = parameters

    if hasattr(component, "steps"):
        summary["steps"] = [
            summarize_component(step_name, step)
            for step_name, step in component.steps
        ]

    if hasattr(component, "transformers_"):
        summary["transformers"] = [
            {
                "name": transformer_name,
                "type": f"{type(transformer).__module__}.{type(transformer).__name__}",
                "columns": json_value(columns),
                "steps": [
                    summarize_component(step_name, step)
                    for step_name, step in getattr(transformer, "steps", [])
                ],
            }
            for transformer_name, transformer, columns in component.transformers_
            if transformer != "drop"
        ]

    if hasattr(component, "feature_names_in_"):
        summary["feature_names"] = json_value(component.feature_names_in_)
    elif hasattr(component, "n_features_in_"):
        summary["input_feature_count"] = int(component.n_features_in_)

    return summary


def summarize_artifact(path: Path, artifact: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "artifact": path.name,
        "relative_path": path.relative_to(ROOT).as_posix(),
        "type": f"{type(artifact).__module__}.{type(artifact).__name__}",
        "purpose": "Saved preprocessing or machine-learning artifact.",
    }

    if type(artifact).__name__ == "PatchScaler":
        fitted_features = getattr(artifact, "med", None)
        if fitted_features is None or getattr(artifact, "iqr", None) is None:
            raise ValueError(f"{path} is missing fitted PatchScaler statistics")
        names = FEATURE_NAMES
        if len(fitted_features) != len(names):
            names = [f"feature_{index + 1}" for index in range(len(fitted_features))]
        summary["purpose"] = "Robust feature scaler fitted using medians and interquartile ranges."
        summary["transform"] = {
            "formula": "(value - median) / IQR",
            "clip_range": [-10, 10],
            "non_finite_values": 0,
            "output_dtype": "float32",
        }
        summary["fitted_statistics"] = [
            {
                "feature": feature,
                "median": json_value(median),
                "iqr": json_value(iqr),
            }
            for feature, median, iqr in zip(
                names, artifact.med, artifact.iqr, strict=True
            )
        ]
    elif hasattr(artifact, "steps"):
        summary["purpose"] = "Saved scikit-learn preprocessing/model pipeline."
        summary["pipeline"] = [
            summarize_component(name, step) for name, step in artifact.steps
        ]
        if hasattr(artifact, "n_features_in_"):
            summary["input_feature_count"] = int(artifact.n_features_in_)
        if hasattr(artifact, "feature_names_in_"):
            summary["feature_names"] = json_value(artifact.feature_names_in_)
    elif hasattr(artifact, "get_params"):
        class_name = type(artifact).__name__
        summary["purpose"] = {
            "RandomForestClassifier": "Random-forest classifier for groundwater potential.",
            "RandomForestRegressor": "Random-forest regressor for groundwater depth.",
        }.get(class_name, "Saved scikit-learn estimator.")
        summary["parameters"] = simple_parameters(artifact)
        if hasattr(artifact, "n_features_in_"):
            summary["input_feature_count"] = int(artifact.n_features_in_)
        if hasattr(artifact, "classes_"):
            summary["classes"] = json_value(artifact.classes_)
        if hasattr(artifact, "feature_importances_"):
            summary["feature_importance_values_available"] = len(
                artifact.feature_importances_
            )
    else:
        summary["attributes"] = sorted(
            key for key in getattr(artifact, "__dict__", {}) if not key.startswith("_")
        )

    return summary


def display_lines(summary: dict[str, Any]) -> list[str]:
    lines = [summary["type"], summary["purpose"]]
    if "input_feature_count" in summary:
        lines.append(f'Input feature count: {summary["input_feature_count"]}')
    if "parameters" in summary:
        lines.extend(
            f"{name}: {json.dumps(value, ensure_ascii=False)}"
            for name, value in summary["parameters"].items()
        )

    for step in summary.get("pipeline", []):
        lines.append(f'Pipeline step: {step["name"]} ({step["type"].split(".")[-1]})')
        for transformer in step.get("transformers", []):
            columns = transformer.get("columns", [])
            lines.append(
                f'  {transformer["name"]}: {transformer["type"].split(".")[-1]}'
                f" on {len(columns)} input columns"
                if isinstance(columns, list)
                else f'  {transformer["name"]}: {transformer["type"].split(".")[-1]}'
            )
            for nested in transformer.get("steps", []):
                lines.append(
                    f'    {nested["name"]}: {nested["type"].split(".")[-1]}'
                )

    for stat in summary.get("fitted_statistics", []):
        lines.append(
            f'{stat["feature"]}: median {stat["median"]}, IQR {stat["iqr"]}'
        )
    return lines


def wrap_text(text: str, max_length: int = 106) -> list[str]:
    words = text.split()
    wrapped: list[str] = []
    current = ""
    for word in words:
        if current and len(current) + len(word) + 1 > max_length:
            wrapped.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        wrapped.append(current)
    return wrapped or [""]


def make_svg(summary: dict[str, Any]) -> str:
    content_lines: list[str] = []
    for line in display_lines(summary):
        content_lines.extend(wrap_text(line))
    height = max(340, 180 + 27 * len(content_lines))
    title = html.escape(Path(summary["artifact"]).name)
    text_nodes = "\n".join(
        f'<text x="54" y="{158 + index * 27}" class="line">{html.escape(line)}</text>'
        for index, line in enumerate(content_lines)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">
<title id="title">{title} readable diagram</title>
<desc id="desc">{html.escape(summary["purpose"])}</desc>
<defs><linearGradient id="bg" x2="1" y2="1"><stop stop-color="#0b1220"/><stop offset="1" stop-color="#142238"/></linearGradient></defs>
<style>text{{font-family:Segoe UI,Arial,sans-serif;fill:#e2e8f0}}.muted{{fill:#94a3b8}}.line{{font-size:15px}}.panel{{fill:#131f32;stroke:#3b526d;stroke-width:2}}</style>
<rect width="1120" height="{height}" rx="24" fill="url(#bg)"/>
<text x="54" y="58" font-size="27" font-weight="700">{title}</text>
<text x="54" y="91" class="muted" font-size="14">Readable view of a saved binary artifact · original file is unchanged</text>
<rect x="38" y="116" width="1044" height="{height - 145}" rx="16" class="panel"/>
{text_nodes}
</svg>
"""


def sidecar_paths(path: Path) -> tuple[Path, Path]:
    return (
        path.with_name(f"{path.stem}_readable.json"),
        path.with_name(f"{path.stem}_architecture.svg"),
    )


def main() -> int:
    artifacts = sorted(
        (
            path
            for search_root in SEARCH_ROOTS
            if search_root.exists()
            for path in search_root.rglob("*.joblib")
            if not any(part in SKIP_PARTS for part in path.relative_to(ROOT).parts)
        ),
        key=lambda path: path.relative_to(ROOT).as_posix().casefold(),
    )
    if not artifacts:
        raise FileNotFoundError(f"No .joblib artifacts found under {SEARCH_ROOTS}")

    sys.path.insert(0, str(ROOT / "src" / "models"))
    failures: list[str] = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "default", category=Warning, module=r"sklearn\..*"
        )
        for path in artifacts:
            try:
                # Artifacts are project-local outputs; do not load joblib files from untrusted sources.
                artifact = joblib.load(path)
                summary = summarize_artifact(path, artifact)
                json_path, svg_path = sidecar_paths(path)
                json_path.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                svg_path.write_text(make_svg(summary), encoding="utf-8")
                print(f"Created readable previews for {path.relative_to(ROOT)}")
            except (
                AttributeError,
                EOFError,
                ImportError,
                KeyError,
                OSError,
                pickle.UnpicklingError,
                TypeError,
                ValueError,
            ) as error:
                message = f"Could not preview {path.relative_to(ROOT)}: {error}"
                failures.append(message)
                print(message, file=sys.stderr)

    print(f"Processed {len(artifacts) - len(failures)} of {len(artifacts)} joblib artifacts.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
