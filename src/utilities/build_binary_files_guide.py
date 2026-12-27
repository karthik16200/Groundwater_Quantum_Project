"""Build a browser-readable inventory and preview page for project binary assets."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import fiona
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from fiona.errors import FionaError
from rasterio.enums import Resampling
from rasterio.errors import RasterioError

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "BINARY_FILES_GUIDE.html"
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache"}
RASTER_EXTENSIONS = {".tif", ".tiff"}
VECTOR_EXTENSIONS = {".gpkg", ".shp"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MODEL_EXTENSIONS = {".keras", ".h5", ".joblib", ".pkl"}
JSON_EXTENSION = ".json"
OTHER_BINARY_EXTENSIONS = {".exe", ".shx", ".dbf"}
ASSET_EXTENSIONS = (
    RASTER_EXTENSIONS
    | VECTOR_EXTENSIONS
    | IMAGE_EXTENSIONS
    | MODEL_EXTENSIONS
    | OTHER_BINARY_EXTENSIONS
    | {JSON_EXTENSION}
)


def relative_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def file_link(path: Path, label: str | None = None) -> str:
    rel = html.escape(relative_path(path), quote=True)
    text = html.escape(label if label is not None else relative_path(path))
    return f'<a href="{rel}">{text}</a>'


def format_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{size} B"
        value /= 1024
    return f"{value:.1f} GB"


def raster_preview(path: Path) -> tuple[str, str]:
    with rasterio.open(path) as dataset:
        height = min(dataset.height, 360)
        width = min(dataset.width, 480)
        if dataset.count >= 3:
            bands = dataset.read(
                indexes=(1, 2, 3),
                out_shape=(3, height, width),
                resampling=Resampling.average,
                masked=True,
            )
            channels = []
            for band in bands:
                values = np.ma.asarray(band, dtype=np.float32).filled(np.nan)
                valid = values[np.isfinite(values)]
                if valid.size:
                    low, high = np.percentile(valid, (2, 98))
                    values = (values - low) / (high - low) if high > low else values * 0
                channels.append(np.clip(np.nan_to_num(values), 0, 1))
            image = np.stack(channels, axis=-1)
            cmap = None
        else:
            band = dataset.read(
                1,
                out_shape=(height, width),
                resampling=Resampling.average,
                masked=True,
            )
            image = np.ma.asarray(band, dtype=np.float32).filled(np.nan)
            cmap = "terrain"
        bounds = dataset.bounds
        details = (
            f"{dataset.width:,} × {dataset.height:,} pixels; {dataset.count} band(s); "
            f"{', '.join(dataset.dtypes)}; CRS {dataset.crs or 'not set'}; "
            f"NoData {dataset.nodata}; bounds "
            f"({bounds.left:.2f}, {bounds.bottom:.2f}, "
            f"{bounds.right:.2f}, {bounds.top:.2f})"
        )

    figure, axis = plt.subplots(figsize=(6.4, 3.8), dpi=90)
    if cmap is None:
        axis.imshow(image)
    else:
        shown = axis.imshow(image, cmap=cmap)
        figure.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(path.name, fontsize=9)
    axis.set_axis_off()
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight", facecolor="#111827")
    plt.close(figure)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return details, f'<img class="preview" src="data:image/png;base64,{encoded}" alt="Map preview of {html.escape(path.name, quote=True)}">'


def vector_details(path: Path) -> str:
    layer_names = fiona.listlayers(path)
    layer_summaries = []
    for layer_name in layer_names:
        with fiona.open(path, layer=layer_name) as collection:
            schema = collection.schema or {}
            property_schema = schema.get("properties") or {}
            properties = ", ".join(
                f"{name} ({field_type})"
                for name, field_type in property_schema.items()
            )
            layer_summaries.append(
                f"<li><strong>{html.escape(layer_name)}</strong>: "
                f"{len(collection):,} feature(s); geometry "
                f"{html.escape(str(schema.get('geometry') or 'unknown'))}; "
                f"CRS {html.escape(str(collection.crs or 'not set'))}; "
                f"fields: {html.escape(properties or 'none')}</li>"
            )
    return "<ul>" + "".join(layer_summaries) + "</ul>"


def additional_preview(path: Path) -> tuple[str, str]:
    if path.suffix.lower() in RASTER_EXTENSIONS:
        details, image = raster_preview(path)
        return html.escape(details), image

    if path.suffix.lower() in VECTOR_EXTENSIONS:
        return vector_details(path), ""

    if path.suffix.lower() in {".dbf", ".shx"}:
        shapefile = path.with_suffix(".shp")
        if shapefile.is_file():
            return (
                "Shapefile component; keep this file beside its matching .shp, .shx, "
                "and .dbf files. Layer details: " + vector_details(shapefile),
                "",
            )
        return "Shapefile component; keep it together with its matching shapefile files.", ""

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        source = html.escape(relative_path(path), quote=True)
        return "Image file; open the preview or the original image.", (
            f'<img class="preview" src="{source}" alt="Preview of '
            f'{html.escape(path.name, quote=True)}">'
        )

    if path.suffix.lower() == JSON_EXTENSION:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        formatted = json.dumps(value, ensure_ascii=False, indent=2)
        truncated = len(formatted) > 20000
        if truncated:
            formatted = (
                formatted[:20000]
                + "\n… preview truncated; open the original JSON for the complete file."
            )
        preview = (
            "<details><summary>Show formatted JSON"
            + (" (first 20,000 characters)" if truncated else "")
            + "</summary><pre class=\"json-preview\">"
            + html.escape(formatted)
            + "</pre></details>"
        )
        return "Valid UTF-8 JSON metadata; formatted preview:", preview

    if path.suffix.lower() in MODEL_EXTENSIONS:
        readable = path.with_name(f"{path.stem}_readable.json")
        if readable.is_file():
            diagram = path.with_name(f"{path.stem}_architecture.svg")
            links = [file_link(readable, "Open readable metadata")]
            if diagram.is_file():
                links.append(file_link(diagram, "Open visual diagram"))
            return (
                "Binary model or preprocessing artifact. " + " · ".join(links) + ".",
                "",
            )
        diagram = path.with_name(f"{path.stem}_architecture.svg")
        if diagram.is_file():
            return (
                f"Binary model or preprocessing artifact. {file_link(diagram, 'Open architecture diagram')}.",
                "",
            )
        summary = ROOT / "models" / "MODEL_ARTIFACTS_READABLE.html"
        if summary.is_file():
            return (
                f"Binary model or preprocessing artifact. {file_link(summary, 'Open model summary')}.",
                "",
            )
        return "Binary model or preprocessing artifact; do not open as text.", ""

    if path.suffix.lower() == ".exe":
        return "Executable binary; not a text or data preview. Run only if you trust its source.", ""
    return "Binary project data; use the project-specific viewer rather than a text editor.", ""


def build_card(path: Path) -> str:
    relative = html.escape(relative_path(path))
    details, preview = additional_preview(path)
    return (
        '<article class="card">'
        f"<h3>{relative}</h3>"
        f'<p class="meta">{format_size(path.stat().st_size)} · {file_link(path, "Open original file")}</p>'
        f"<div class=\"details\">{details}</div>"
        f"{preview}"
        "</article>"
    )


def main() -> None:
    assets = sorted(
        (
            path
            for path in ROOT.rglob("*")
            if path.is_file()
            and path.suffix.lower() in ASSET_EXTENSIONS
            and not any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts)
            and path != OUTPUT
        ),
        key=lambda path: relative_path(path).casefold(),
    )

    errors: list[str] = []
    cards: list[str] = []
    for path in assets:
        try:
            cards.append(build_card(path))
        except (OSError, ValueError, FionaError, RasterioError) as error:
            errors.append(
                f"<li>{html.escape(relative_path(path))}: "
                f"{html.escape(str(error))}</li>"
            )

    error_section = ""
    if errors:
        error_section = (
            '<section class="errors"><h2>Files that could not be previewed</h2><ul>'
            + "".join(errors)
            + "</ul></section>"
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Groundwater Project Binary File Guide</title>
<style>
:root {{ color-scheme: dark; font-family: "Segoe UI", Arial, sans-serif; background: #0b1220; color: #e5edf7; }}
body {{ margin: 0; }}
main {{ max-width: 1240px; margin: auto; padding: 36px 22px 70px; }}
h1 {{ margin-bottom: 8px; }}
h2 {{ margin: 35px 0 14px; }}
.intro, .meta {{ color: #9aacc3; }}
.notice {{ margin: 20px 0; padding: 15px; border: 1px solid #356178; border-radius: 12px; background: #102b3a; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 15px; }}
.card {{ min-width: 0; padding: 16px; border: 1px solid #30425d; border-radius: 14px; background: #131f32; }}
.card h3 {{ overflow-wrap: anywhere; font: 14px Consolas, "Courier New", monospace; color: #73d1e4; }}
.meta {{ font-size: 13px; overflow-wrap: anywhere; }}
a {{ color: #8adcf0; }}
.details {{ font-size: 14px; overflow-wrap: anywhere; }}
.details ul {{ padding-left: 20px; }}
.json-preview {{ max-height: 420px; overflow: auto; padding: 12px; border-radius: 8px; background: #0b1220; color: #c4e6f3; font: 12px/1.5 Consolas, "Courier New", monospace; white-space: pre-wrap; overflow-wrap: anywhere; }}
summary {{ cursor: pointer; color: #8adcf0; }}
.preview {{ display: block; max-width: 100%; max-height: 340px; margin: 12px auto 0; border-radius: 8px; background: #111827; }}
.errors {{ margin-top: 30px; padding: 15px; border: 1px solid #8f4444; border-radius: 12px; background: #341d24; }}
code {{ color: #c4e6f3; }}
</style>
</head>
<body><main>
<h1>Groundwater Project · Binary File Guide</h1>
<p class="intro">Readable previews and file details for project assets that VS Code cannot render as source text. JSON metadata is also formatted for quick inspection. Generated by <code>src/utilities/build_binary_files_guide.py</code>. The original files are not modified.</p>
<div class="notice"><strong>Important:</strong> the warning means a file is binary, not that it is corrupted. Use the map preview for GeoTIFFs, a GIS viewer such as QGIS for spatial data, and the linked architecture/summary for models. Valid JSON files have expandable formatted previews here. Never replace a binary original with a text preview.</div>
<p class="meta">Indexed {len(assets)} project assets. Virtual environments, caches, and dependency-package files are excluded.</p>
<div class="grid">{''.join(cards)}</div>
{error_section}
</main></body></html>
"""
    OUTPUT.write_text(document, encoding="utf-8")
    print(f"Wrote {OUTPUT} with {len(cards)} previews from {len(assets)} project assets.")
    if errors:
        print(f"{len(errors)} asset(s) need attention; see the error section in the generated guide.")


if __name__ == "__main__":
    main()
