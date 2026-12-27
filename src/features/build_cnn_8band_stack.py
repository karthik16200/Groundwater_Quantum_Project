"""
build_cnn_8band_stack.py  (Step 16 correction / Step 17 input)
------------------------------------------------------------
Builds the LEAKAGE-SAFE, exactly-8-band raster stack for the
groundwater-potential CNN:

    1 elevation_m   2 slope_deg   3 aspect_deg   4 profile_curvature
    5 twi           6 drainage_density_km_per_km2
    7 dist_to_drainage_m          8 dist_to_waterbody_m

`well_density_per_km2` is deliberately NOT included: it is computed from
the same Survey-of-India well points that define the PERENNIAL/DRY
target, so it would leak label-generating information. The existing
9-band stack (with well density) is kept, unmodified, for the separate
CGWB depth experiment.

Reads the individual verified rasters directly (NOT the 9-band stack),
so the stack cannot inherit a well-density band by accident.

Run: python3 src/features/build_cnn_8band_stack.py
"""
import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif"
BANDS = [
    ("elevation_m", "gis/derived/Anantapur_DEM_90m_UTM43N.tif"),
    ("slope_deg", "gis/derived/Anantapur_Slope_degrees_UTM43N.tif"),
    ("aspect_deg", "gis/derived/Anantapur_Aspect_degrees_UTM43N.tif"),
    ("profile_curvature", "gis/derived/Anantapur_ProfileCurvature_UTM43N.tif"),
    ("twi", "gis/derived/Anantapur_TWI_UTM43N.tif"),
    ("drainage_density_km_per_km2", "gis/derived/Anantapur_DrainageDensity_UTM43N.tif"),
    ("dist_to_drainage_m", "gis/derived/Anantapur_DistanceToDrainage_UTM43N.tif"),
    ("dist_to_waterbody_m", "gis/derived/Anantapur_DistanceToWaterbody_UTM43N.tif"),
]
NODATA = -9999.0


def main() -> None:
    spec = json.loads((ROOT / "gis/derived/common_grid_spec.json").read_text())
    with rasterio.open(ROOT / BANDS[0][1]) as ref:
        profile = ref.profile.copy()
    profile.update(count=len(BANDS), dtype="float32", nodata=NODATA, compress="deflate",
                   tiled=True, blockxsize=256, blockysize=256)
    profile.pop("interleave", None)
    arrays = []
    for name, rel in BANDS:
        with rasterio.open(ROOT / rel) as src:
            assert str(src.crs) == spec["crs"] and src.width == spec["width"] and src.height == spec["height"]
            assert abs(src.res[0] - spec["resolution_m"]) < 1e-9
            a = src.read(1).astype("float32")
            if src.nodata is not None:
                a[a == src.nodata] = NODATA
            a[~np.isfinite(a)] = NODATA
            arrays.append(a)
    # common valid mask: a pixel is valid only if valid in ALL 8 bands (CNN patches need co-valid data)
    valid = np.all([a != NODATA for a in arrays], axis=0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(OUT, "w", **profile) as dst:
        for i, ((name, _), a) in enumerate(zip(BANDS, arrays), start=1):
            b = a.copy(); b[~valid] = NODATA
            dst.write(b, i)
            dst.set_band_description(i, name)
        dst.update_tags(title="Anantapur groundwater-potential CNN input, 8 bands, leakage-safe (no well density)",
                        band_order=",".join(n for n, _ in BANDS))
    print(f"wrote {OUT} ({int(valid.sum())} co-valid pixels)")


if __name__ == "__main__":
    main()
