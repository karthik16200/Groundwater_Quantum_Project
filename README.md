# Groundwater_Quantum_Project
Groundwater potential mapping using quantum-inspired deep learning.

**Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential**  
Anantapur District, Andhra Pradesh, India

This project asks whether a quantum-inspired evolutionary algorithm (QIEA) improves CNN selection for mapping groundwater potential. It compares Random Forest, a dense neural network (DNN), a CNN and a QIEA-tuned CNN using terrain and hydrology layers. The [optimizer](src/optimization/qiea.py) runs on a classical CPU.

![Anantapur groundwater potential map showing relative ranking in five classes](outputs/figures/Anantapur_Groundwater_Potential_Final.png)

The map ranks locations using the DNN score `1 − P(DRY)` on a 90 m grid. Each colour covers roughly one fifth of the mapped area. The model learned from recorded well status. It cannot establish water depth, aquifer yield or whether a particular drilling site will supply water.

## Research findings

Of 6,076 labelled wells, 6,051 were perennial and only 25 were dry. All 25 dry wells lie in one geographic cluster. The [spatial evaluation](src/validation/spatial_cv.py) holds out whole 5 km blocks and removes training points within 2 km of a test point. Even with this buffer, the results describe performance around the observed cluster. Transfer to new regions remains unverified.

| Model | Average precision for dry wells | Dry wells detected at a 0.5 threshold |
| --- | ---: | ---: |
| Random Forest | 0.093 | 1 of 25 |
| DNN | 0.112 | 7 of 25 |
| CNN | 0.106 | 14 of 25 |
| QIEA-tuned CNN | 0.076 | 15 of 25 |
| Random-search CNN control | 0.115 | 14 of 25 |

These are [pooled predictions from five held-out folds](outputs/metrics/step17_model_comparison.csv). The DNN had the highest average precision among the four model families eligible for map selection. The random-search control scored slightly higher. [Repeated experiments](STEP28_QIEA_EXPERIMENT_REPORT.md) did not establish a consistent advantage for QIEA. The project analyses [measured groundwater depth](STEP30_TEMPORAL_GROUNDWATER_REPORT.md) separately.

## Run locally

Use a Python 3.11 virtual environment. In Windows PowerShell, run the following commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --help
python -m pytest -q tests/test_step17_pipeline.py -k qiea
python app.py
```

On the first launch, choose a local login ID and password at the prompts. Open [the dashboard](http://127.0.0.1:5000). The app stores accounts locally in `instance/accounts.sqlite3`. The dashboard uses online basemap tiles and JavaScript libraries.

The two QIEA tests above work without the research datasets. The repository includes the map previews, district outlines, selected well and waterbody layers, model summaries, charts and experiment reports. The complete pipeline and some dashboard tools require additional local files.

| Feature | Additional files to restore in the project directory |
| --- | --- |
| Map point sampling | `gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif` and the Final, Classes and Uncertainty GeoTIFFs under `gis/outputs/` |
| Historical station readings | `data/groundwater/AndhraPradesh_4Districts_CGWB_LatestMeasurements.geojson` |
| Well and river layers outside Anantapur | `kadapa.geojson`, `kurnool.geojson` and `chittoor.geojson` under `gis/vectors/hydro_layers/` |
| Training, evaluation and QGIS | Original data, derived GIS layers, model files and prediction tables listed in the [workspace inventory](PROJECT_FILE_INDEX.csv) and [configuration](config/config.yaml) |

Only Anantapur has model predictions. The district selector uses 2011 Census boundaries. The [data inventory](data/DATA_INVENTORY.csv) records provenance and reuse conditions. It credits the [DataMeet community](https://github.com/datameet/maps) for the district boundaries ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), adapted here as GeoJSON selections. Mapped wells and waterbodies come from Survey of India and India-WRIS via [Indian Water Features](https://github.com/ramSeraph/indian_water_features). Terrain layers derive from CGIAR-CSI SRTM 90 m elevation data. The CGWB source repository gives no explicit redistribution licence, so the station observations are omitted.

## Explore the project

- [33-step research guide](project_steps/README.md) and [technical report](REVIEW3_COMPLETE_TECHNICAL_REPORT.md)
- [Feature engineering](src/features/), [models](src/models/), [experiments](src/analysis/) and [validation](src/validation/)
- [Map metadata](gis/outputs/Anantapur_Groundwater_Potential_Metadata.json), [model comparison](reports/STEP17_MODEL_COMPARISON.md) and [remaining limitations](REVIEW3_REMAINING_ISSUES.md)

The reports and file inventories describe the full research workspace, including local assets omitted from Git. Once those files are restored, run `python main.py --mode test` to check the full workspace. Use `python main.py --step validate` before starting a new pipeline run with `python main.py`.
