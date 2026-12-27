"""
app.py - Interactive Web Application & Geospatial Dashboard
Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential
Study Area: Anantapur District, Andhra Pradesh, India
"""

import os
import json
import math
import getpass
import re
import sqlite3
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from flask import Flask, jsonify, redirect, request, send_from_directory, render_template_string, session, url_for
import rasterio
from pyproj import Transformer
from shapely.geometry import shape
from werkzeug.security import check_password_hash, generate_password_hash
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("APP_SESSION_SECRET") or os.urandom(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)

# Preload transformer
TRANS = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True)

# Cache raster readers
STACK_PATH = ROOT / "gis/derived/Anantapur_GroundwaterPotential_CNN_8Band_UTM43N.tif"
POT_PATH = ROOT / "gis/outputs/Anantapur_Groundwater_Potential_Final.tif"
CLS_PATH = ROOT / "gis/outputs/Anantapur_Groundwater_Potential_Classes.tif"
UNC_PATH = ROOT / "gis/outputs/Anantapur_Groundwater_Potential_Uncertainty.tif"
WELLS_PATH = ROOT / "outputs/maps/wells_sample.json"
WATERBODIES_PATH = ROOT / "outputs/maps/waterbodies.geojson"
ACCOUNT_DB_PATH = ROOT / "instance/accounts.sqlite3"
DISTRICTS_PATH = ROOT / "gis/boundaries/AndhraPradesh_4Districts_2011Census.geojson"
GROUNDWATER_OBSERVATIONS_PATH = ROOT / "data/groundwater/AndhraPradesh_4Districts_CGWB_LatestMeasurements.geojson"
DISTRICT_HYDRO_LAYERS_DIR = ROOT / "gis/vectors/hydro_layers"

CLASS_NAMES = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}
CLASS_COLORS = {
    1: "#d7191c",
    2: "#fdae61",
    3: "#ffffbf",
    4: "#a6d96a",
    5: "#1a9641"
}


LOGIN_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Sign in | Groundwater Potential Mapping</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 1rem;
      background: #070b14; color: #f8fafc; font-family: Inter, Arial, sans-serif; }
    .login-card { width: min(100%, 410px); padding: 2rem; border: 1px solid rgba(255,255,255,.1);
      border-radius: 16px; background: #0f172a; box-shadow: 0 16px 48px rgba(0,0,0,.4); }
    h1 { margin: 0 0 .4rem; font-size: 1.4rem; }
    p { color: #94a3b8; font-size: .9rem; line-height: 1.5; }
    label { display: block; margin-top: 1rem; font-size: .85rem; }
    input { width: 100%; margin-top: .35rem; padding: .75rem; border: 1px solid #334155;
      border-radius: 8px; background: #070b14; color: #f8fafc; font: inherit; }
    button { width: 100%; margin-top: 1.25rem; padding: .75rem; border: 0; border-radius: 8px;
      background: #06b6d4; color: #070b14; font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .5; cursor: not-allowed; }
    .message { margin-top: 1rem; padding: .75rem; border-radius: 8px; background: rgba(244,63,94,.12);
      color: #fda4af; font-size: .85rem; line-height: 1.45; }
  </style>
</head>
<body>
  <main class="login-card">
    <h1>Groundwater Explorer</h1>
    <p>Sign in to open the Anantapur groundwater mapping dashboard.</p>
    {% if error %}<div class="message" role="alert">{{ error }}</div>{% endif %}
    <form method="post" action="{{ url_for('login') }}">
      <label for="login-id">Email address or existing login ID</label>
      <input id="login-id" name="email" autocomplete="username" inputmode="email" required>
      <label for="login-password">Password</label>
      <input id="login-password" name="password" type="password" autocomplete="current-password" required>
      <button type="submit">Sign in</button>
    </form>
    <p style="margin-top:1rem;">New here? <a href="{{ url_for('register') }}" style="color:#06b6d4;">Create an account</a></p>
  </main>
</body>
</html>"""


REGISTER_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Create account | Groundwater Potential Mapping</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 1rem;
      background: #070b14; color: #f8fafc; font-family: Inter, Arial, sans-serif; }
    .login-card { width: min(100%, 410px); padding: 2rem; border: 1px solid rgba(255,255,255,.1);
      border-radius: 16px; background: #0f172a; box-shadow: 0 16px 48px rgba(0,0,0,.4); }
    h1 { margin: 0 0 .4rem; font-size: 1.4rem; }
    p { color: #94a3b8; font-size: .9rem; line-height: 1.5; }
    label { display: block; margin-top: 1rem; font-size: .85rem; }
    input { width: 100%; margin-top: .35rem; padding: .75rem; border: 1px solid #334155;
      border-radius: 8px; background: #070b14; color: #f8fafc; font: inherit; }
    button { width: 100%; margin-top: 1.25rem; padding: .75rem; border: 0; border-radius: 8px;
      background: #06b6d4; color: #070b14; font-weight: 700; cursor: pointer; }
    .message { margin-top: 1rem; padding: .75rem; border-radius: 8px; background: rgba(244,63,94,.12);
      color: #fda4af; font-size: .85rem; line-height: 1.45; }
    a { color: #06b6d4; }
  </style>
</head>
<body>
  <main class="login-card">
    <h1>Create an account</h1>
    <p>Use your email address and a password of at least 12 characters.</p>
    {% if error %}<div class="message" role="alert">{{ error }}</div>{% endif %}
    <form method="post" action="{{ url_for('register') }}">
      <label for="login-id">Email address</label>
      <input id="login-id" name="email" type="email" autocomplete="email" maxlength="254" required>
      <label for="login-password">Password</label>
      <input id="login-password" name="password" type="password" autocomplete="new-password" minlength="12" required>
      <label for="confirm-password">Confirm password</label>
      <input id="confirm-password" name="confirm_password" type="password" autocomplete="new-password" minlength="12" required>
      <button type="submit">Create account</button>
    </form>
    <p style="margin-top:1rem;"><a href="{{ url_for('login') }}">Back to sign in</a></p>
  </main>
</body>
</html>"""


@contextmanager
def account_connection():
    connection = sqlite3.connect(ACCOUNT_DB_PATH)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def ensure_account_store():
    ACCOUNT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with account_connection() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS accounts (
                login_id TEXT PRIMARY KEY COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        account_count = connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
        initial_login = os.environ.get("APP_LOGIN_ID", "").strip()
        initial_password = os.environ.get("APP_LOGIN_PASSWORD", "")
        if account_count == 0 and initial_login and initial_password:
            connection.execute(
                "INSERT INTO accounts (login_id, password_hash) VALUES (?, ?)",
                (initial_login.lower(), generate_password_hash(initial_password)),
            )


def account_count():
    ensure_account_store()
    with account_connection() as connection:
        return connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]


@app.route("/login", methods=["GET", "POST"])
def login():
    ensure_account_store()

    if request.method == "POST":
        submitted_id = request.form.get("email", request.form.get("login_id", "")).strip().lower()
        submitted_password = request.form.get("password", "")
        with account_connection() as connection:
            account = connection.execute(
                "SELECT password_hash FROM accounts WHERE login_id = ?",
                (submitted_id,),
            ).fetchone()
        if account and check_password_hash(account[0], submitted_password):
            session.clear()
            session["authenticated"] = True
            session["login_id"] = submitted_id
            session.permanent = True
            return redirect(url_for("index"))

        return render_template_string(
            LOGIN_TEMPLATE,
            error="The login ID or password is incorrect.",
        ), 401

    return render_template_string(LOGIN_TEMPLATE, error=None)


@app.route("/register", methods=["GET", "POST"])
def register():
    ensure_account_store()

    if request.method == "POST":
        submitted_id = request.form.get("email", request.form.get("login_id", "")).strip()
        submitted_password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if (
            len(submitted_id) > 254
            or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", submitted_id)
        ):
            error = "Enter a valid email address (maximum 254 characters)."
            return render_template_string(REGISTER_TEMPLATE, error=error), 400
        if len(submitted_password) < 12:
            return render_template_string(
                REGISTER_TEMPLATE,
                error="Password must be at least 12 characters long.",
            ), 400
        if submitted_password != confirm_password:
            return render_template_string(
                REGISTER_TEMPLATE,
                error="The passwords do not match.",
            ), 400

        normalized_id = submitted_id.lower()
        try:
            with account_connection() as connection:
                connection.execute(
                    "INSERT INTO accounts (login_id, password_hash) VALUES (?, ?)",
                    (normalized_id, generate_password_hash(submitted_password)),
                )
        except sqlite3.IntegrityError:
            return render_template_string(
                REGISTER_TEMPLATE,
                error="That login ID is already registered. Choose another.",
            ), 409

        session.clear()
        session["authenticated"] = True
        session["login_id"] = normalized_id
        session.permanent = True
        return redirect(url_for("index"))

    return render_template_string(REGISTER_TEMPLATE, error=None)


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.before_request
def require_login():
    if request.endpoint not in {"login", "register", "static"} and not session.get("authenticated"):
        return redirect(url_for("login"))


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/summary")
def get_summary():
    return jsonify({
        "project_title": "Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential",
        "study_area": "Anantapur District, Andhra Pradesh, India",
        "district_area_km2": 19130,
        "spatial_resolution_m": 90,
        "grid_shape": [1909, 2064],
        "crs": "EPSG:32643 (UTM Zone 43N)",
        "total_labelled_wells": 6076,
        "dry_wells": 25,
        "perennial_wells": 6051,
        "cgwb_stations": 201,
        "selected_model": "DNN (Multi-Layer Perceptron)",
        "selection_rule": "Highest pooled out-of-fold PR-AUC among {RF, DNN, CNN, QI-CNN}",
        "classes": [
            {"id": 1, "name": "Very Low", "color": "#d7191c", "share": "20.0%"},
            {"id": 2, "name": "Low", "color": "#fdae61", "share": "20.0%"},
            {"id": 3, "name": "Moderate", "color": "#ffffbf", "share": "20.0%"},
            {"id": 4, "name": "High", "color": "#a6d96a", "share": "20.0%"},
            {"id": 5, "name": "Very High", "color": "#1a9641", "share": "20.0%"}
        ]
    })


@app.route("/api/boundary")
def get_boundary():
    bpath = ROOT / "gis/boundaries/Anantapur_District_Boundary.geojson"
    if bpath.exists():
        with open(bpath, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Boundary file not found"}), 404


@app.route("/api/districts")
def get_districts():
    if DISTRICTS_PATH.exists():
        with open(DISTRICTS_PATH, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Four-district boundary file not found"}), 404


@app.route("/api/groundwater-observations")
def get_groundwater_observations():
    if GROUNDWATER_OBSERVATIONS_PATH.exists():
        with open(GROUNDWATER_OBSERVATIONS_PATH, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "CGWB groundwater observation file not found"}), 404


@app.route("/api/hydro-layers/<district_id>")
def get_district_hydro_layers(district_id):
    if district_id not in {"kadapa", "kurnool", "chittoor"}:
        return jsonify({"error": "Mapped well and river layers are unavailable for this district."}), 404

    hydro_path = DISTRICT_HYDRO_LAYERS_DIR / f"{district_id}.geojson"
    if hydro_path.exists():
        with open(hydro_path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": f"Mapped well and river layers not found for {district_id}."}), 404


@app.route("/api/wells")
def get_wells():
    if WELLS_PATH.exists():
        with open(WELLS_PATH, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify([])


@app.route("/api/waterbodies")
def get_waterbodies():
    if WATERBODIES_PATH.exists():
        with open(WATERBODIES_PATH, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"type": "FeatureCollection", "features": []})


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    )
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, haversine)))


@app.route("/api/nearby")
def get_nearby_water():
    try:
        latitude = float(request.args.get("lat"))
        longitude = float(request.args.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"error": "Valid lat and lon parameters are required."}), 400

    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return jsonify({"error": "Coordinates are outside valid latitude/longitude ranges."}), 400

    try:
        with open(WELLS_PATH, "r", encoding="utf-8") as f:
            wells_data = json.load(f)
        with open(WATERBODIES_PATH, "r", encoding="utf-8") as f:
            waterbodies_data = json.load(f)
    except (OSError, json.JSONDecodeError):
        app.logger.exception("Unable to load well or waterbody data for nearby search")
        return jsonify({"error": "Nearby water data could not be loaded."}), 500

    nearby_wells = []
    for well in wells_data:
        if well.get("actual_dry") != 0:
            continue
        well_lat = float(well["latitude"])
        well_lon = float(well["longitude"])
        nearby_wells.append({
            "name": f"Perennial well {well['sample_id']}",
            "latitude": well_lat,
            "longitude": well_lon,
            "distance_km": distance_km(latitude, longitude, well_lat, well_lon),
            "type": "Perennial well",
        })

    nearby_waterbodies = []
    for index, feature in enumerate(waterbodies_data.get("features", []), start=1):
        point = shape(feature["geometry"]).representative_point()
        body_lat, body_lon = point.y, point.x
        properties = feature.get("properties") or {}
        nearby_waterbodies.append({
            "name": properties.get("wbname") or f"Waterbody {index}",
            "latitude": body_lat,
            "longitude": body_lon,
            "distance_km": distance_km(latitude, longitude, body_lat, body_lon),
            "type": "Waterbody",
        })

    nearby_wells.sort(key=lambda item: item["distance_km"])
    nearby_waterbodies.sort(key=lambda item: item["distance_km"])
    return jsonify({
        "wells": nearby_wells[:5],
        "waterbodies": nearby_waterbodies[:5],
    })


@app.route("/api/sample")
def sample_location():
    try:
        lat = float(request.args.get("lat"))
        lon = float(request.args.get("lon"))
    except (TypeError, ValueError):
        return jsonify({"error": "Valid lat and lon parameters required"}), 400

    try:
        x, y = TRANS.transform(lon, lat)
        with rasterio.open(STACK_PATH) as src_stack, \
             rasterio.open(POT_PATH) as src_pot, \
             rasterio.open(CLS_PATH) as src_cls, \
             rasterio.open(UNC_PATH) as src_unc:

            row, col = src_pot.index(x, y)
            H, W = src_pot.shape

            if row < 0 or row >= H or col < 0 or col >= W:
                return jsonify({"inside_district": False, "message": "Coordinates outside district grid bounds"})

            pot_val = float(src_pot.read(1)[row, col])
            if pot_val == src_pot.nodata or np.isnan(pot_val):
                return jsonify({"inside_district": False, "message": "Location outside Anantapur district boundary"})

            cls_val = int(src_cls.read(1)[row, col])
            unc_val = float(src_unc.read(1)[row, col])
            covariates_raw = src_stack.read()[:, row, col]

            covariates = {
                "elevation_m": round(float(covariates_raw[0]), 1),
                "slope_deg": round(float(covariates_raw[1]), 2),
                "aspect_deg": round(float(covariates_raw[2]), 1),
                "profile_curvature": round(float(covariates_raw[3]), 4),
                "twi": round(float(covariates_raw[4]), 2),
                "drainage_density_km_km2": round(float(covariates_raw[5]), 3),
                "dist_to_drainage_m": round(float(covariates_raw[6]), 1),
                "dist_to_waterbody_m": round(float(covariates_raw[7]), 1),
            }

            return jsonify({
                "inside_district": True,
                "lat": lat,
                "lon": lon,
                "utm_easting": round(x, 1),
                "utm_northing": round(y, 1),
                "potential_score": round(pot_val, 4),
                "class_id": cls_val,
                "class_name": CLASS_NAMES.get(cls_val, "Unknown"),
                "class_color": CLASS_COLORS.get(cls_val, "#888888"),
                "uncertainty_sd": round(unc_val, 4),
                "covariates": covariates
            })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/metrics")
def get_metrics():
    comp_path = ROOT / "outputs/metrics/step17_model_comparison.csv"
    if comp_path.exists():
        df = pd.read_csv(comp_path)
        return jsonify(df.to_dict(orient="records"))
    return jsonify([])


@app.route("/api/explainability")
def get_explainability():
    shap_path = ROOT / "outputs/metrics/step21_shap_mean_abs_rf.csv"
    cnn_path = ROOT / "outputs/metrics/step21_cnn_channel_importance.csv"
    res = {}
    if shap_path.exists():
        s_df = pd.read_csv(shap_path, names=["feature", "mean_abs_shap"], header=0)
        res["shap_importance"] = s_df.to_dict(orient="records")
    if cnn_path.exists():
        c_df = pd.read_csv(cnn_path)
        res["cnn_importance"] = c_df.to_dict(orient="records")
    return jsonify(res)


@app.route("/api/qiea")
def get_qiea_info():
    qpath = ROOT / "models/quantum_inspired/qi_cnn_selected_config.json"
    if qpath.exists():
        with open(qpath, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({})


@app.route("/overlays/<path:filename>")
def serve_overlay(filename):
    return send_from_directory(ROOT / "outputs/maps", filename)


@app.route("/figures/<path:filename>")
def serve_figures(filename):
    return send_from_directory(ROOT / "outputs/figures", filename)


@app.route("/gis_download/<path:filename>")
def download_gis(filename):
    folder = ROOT / "gis" if "qgs" in filename else (ROOT / "gis/outputs")
    return send_from_directory(folder, filename, as_attachment=True)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Quantum-Inspired Deep Learning - Groundwater Potential Mapping</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    :root {
      --bg-dark: #070b14;
      --bg-card: rgba(15, 23, 42, 0.75);
      --bg-card-hover: rgba(30, 41, 59, 0.85);
      --border-color: rgba(255, 255, 255, 0.08);
      --border-focus: #06b6d4;
      --primary: #06b6d4;
      --primary-glow: rgba(6, 182, 212, 0.3);
      --accent: #8b5cf6;
      --accent-glow: rgba(139, 92, 246, 0.3);
      --emerald: #10b981;
      --rose: #f43f5e;
      --amber: #f59e0b;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --font-heading: 'Outfit', sans-serif;
      --font-body: 'Inter', sans-serif;
      --font-mono: 'Fira Code', monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background-color: var(--bg-dark);
      color: var(--text-main);
      font-family: var(--font-body);
      min-height: 100vh;
      overflow-x: hidden;
      background-image: 
        radial-gradient(circle at 15% 10%, rgba(6, 182, 212, 0.08) 0%, transparent 40%),
        radial-gradient(circle at 85% 90%, rgba(139, 92, 246, 0.08) 0%, transparent 40%);
    }

    /* Header */
    header {
      padding: 1.25rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border-color);
      backdrop-filter: blur(12px);
      position: sticky;
      top: 0;
      z-index: 1000;
      background: rgba(7, 11, 20, 0.8);
    }
    .brand-title {
      font-family: var(--font-heading);
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }
    .quantum-badge {
      background: linear-gradient(135deg, #06b6d4, #8b5cf6);
      color: white;
      font-size: 0.7rem;
      padding: 0.25rem 0.6rem;
      border-radius: 9999px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      box-shadow: 0 0 15px var(--primary-glow);
    }
    .study-area-pill {
      font-size: 0.82rem;
      color: var(--text-muted);
      border: 1px solid var(--border-color);
      padding: 0.35rem 0.85rem;
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.02);
    }

    /* Nav Tabs */
    .nav-tabs {
      display: flex;
      gap: 0.5rem;
      background: rgba(15, 23, 42, 0.6);
      padding: 0.3rem;
      border-radius: 10px;
      border: 1px solid var(--border-color);
    }
    .nav-btn {
      background: transparent;
      border: none;
      color: var(--text-muted);
      padding: 0.5rem 1rem;
      font-size: 0.88rem;
      font-weight: 500;
      cursor: pointer;
      border-radius: 7px;
      transition: all 0.2s ease;
      font-family: var(--font-body);
    }
    .nav-btn:hover { color: var(--text-main); }
    .nav-btn.active {
      background: rgba(6, 182, 212, 0.15);
      color: var(--primary);
      box-shadow: 0 0 12px var(--primary-glow);
    }

    /* Layout */
    .container {
      max-width: 1540px;
      margin: 0 auto;
      padding: 1.5rem 2rem;
    }
    .tab-content { display: none; }
    .tab-content.active { display: block; animation: fadeIn 0.3s ease; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }

    /* Map Layout */
    .map-grid {
      display: grid;
      grid-template-columns: 1fr 380px;
      gap: 1.5rem;
      height: calc(100vh - 130px);
      min-height: 650px;
    }
    .map-card {
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      overflow: hidden;
      position: relative;
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    #map { width: 100%; height: 100%; z-index: 10; }

    /* Floating Map Controls */
    .map-controls-overlay {
      position: absolute;
      top: 1rem;
      right: 1rem;
      z-index: 100;
      background: rgba(15, 23, 42, 0.85);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border-color);
      border-radius: 12px;
      padding: 1rem;
      width: 250px;
      box-shadow: 0 10px 25px rgba(0,0,0,0.5);
    }
    .control-title {
      font-size: 0.82rem;
      font-weight: 600;
      text-transform: uppercase;
      color: var(--text-muted);
      margin-bottom: 0.6rem;
      letter-spacing: 0.05em;
    }
    .control-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 0.5rem;
      font-size: 0.85rem;
    }
    .control-item input[type="radio"], .control-item input[type="checkbox"] {
      cursor: pointer;
      accent-color: var(--primary);
    }
    .district-select {
      width: 100%;
      margin: 0.1rem 0 0.65rem;
      padding: 0.55rem;
      border: 1px solid var(--border-color);
      border-radius: 7px;
      background: #0f172a;
      color: var(--text-main);
      font: inherit;
    }
    .district-status {
      color: var(--amber);
      font-size: 0.72rem;
      line-height: 1.4;
      margin-bottom: 0.65rem;
    }

    /* Inspector Sidebar */
    .inspector-panel {
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      padding: 1.25rem;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
    }
    .panel-header {
      border-bottom: 1px solid var(--border-color);
      padding-bottom: 0.75rem;
    }
    .panel-header h3 {
      font-family: var(--font-heading);
      font-size: 1.15rem;
      font-weight: 600;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }
    .panel-header p {
      font-size: 0.8rem;
      color: var(--text-muted);
      margin-top: 0.2rem;
    }

    /* Stat Cards */
    .kpi-row {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 0.75rem;
    }
    .kpi-card {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border-color);
      border-radius: 10px;
      padding: 0.75rem;
    }
    .kpi-label { font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase; }
    .kpi-value { font-size: 1.25rem; font-weight: 700; margin-top: 0.2rem; font-family: var(--font-heading); }
    .kpi-badge { font-size: 0.75rem; padding: 0.15rem 0.4rem; border-radius: 4px; display: inline-block; margin-top: 0.25rem; }

    /* Legend Box */
    .legend-box {
      background: rgba(255, 255, 255, 0.02);
      border: 1px solid var(--border-color);
      border-radius: 10px;
      padding: 0.75rem;
    }
    .legend-row {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      font-size: 0.82rem;
      margin-bottom: 0.35rem;
    }
    .legend-color {
      width: 14px;
      height: 14px;
      border-radius: 3px;
      box-shadow: 0 0 6px rgba(0,0,0,0.5);
    }

    /* Live Sampler Card */
    .sampler-result {
      background: rgba(6, 182, 212, 0.05);
      border: 1px solid var(--primary-glow);
      border-radius: 12px;
      padding: 1rem;
    }
    .covariate-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.5rem;
      margin-top: 0.75rem;
      font-size: 0.78rem;
    }
    .covariate-item {
      background: rgba(0, 0, 0, 0.3);
      padding: 0.4rem 0.6rem;
      border-radius: 6px;
      border: 1px solid rgba(255, 255, 255, 0.03);
    }
    .covariate-item span { color: var(--text-muted); display: block; font-size: 0.7rem; }
    .covariate-item strong { color: var(--text-main); font-family: var(--font-mono); }

    /* Quantum Lab View */
    .grid-2col {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1.5rem;
      margin-bottom: 1.5rem;
    }
    .card {
      background: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 16px;
      padding: 1.5rem;
      box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .card-title {
      font-family: var(--font-heading);
      font-size: 1.2rem;
      font-weight: 600;
      margin-bottom: 1rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    /* Q-Bit Visualization */
    .qbit-container {
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 0.75rem;
      margin: 1rem 0;
    }
    .qbit-cell {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid var(--border-color);
      border-radius: 10px;
      padding: 0.75rem 0.5rem;
      text-align: center;
      transition: all 0.2s ease;
    }
    .qbit-cell:hover {
      border-color: var(--primary);
      transform: translateY(-2px);
    }
    .qbit-gauge {
      width: 48px;
      height: 48px;
      border-radius: 50%;
      margin: 0 auto 0.5rem;
      background: conic-gradient(var(--primary) var(--pct), rgba(255,255,255,0.1) 0);
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .qbit-gauge-inner {
      width: 38px;
      height: 38px;
      border-radius: 50%;
      background: var(--bg-dark);
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 0.7rem;
      font-family: var(--font-mono);
      font-weight: 600;
    }
    .qbit-label { font-size: 0.75rem; color: var(--text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

    /* Table Styles */
    .metric-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
      margin-top: 0.5rem;
    }
    .metric-table th, .metric-table td {
      padding: 0.7rem 0.9rem;
      text-align: left;
      border-bottom: 1px solid var(--border-color);
    }
    .metric-table th {
      color: var(--text-muted);
      font-weight: 600;
      text-transform: uppercase;
      font-size: 0.75rem;
      letter-spacing: 0.03em;
    }
    .metric-table tr:hover { background: rgba(255, 255, 255, 0.02); }
    .badge-winner {
      background: rgba(16, 185, 129, 0.15);
      color: var(--emerald);
      padding: 0.2rem 0.5rem;
      border-radius: 4px;
      font-weight: 600;
    }

    /* Buttons */
    .btn {
      background: var(--primary);
      color: #070b14;
      font-weight: 600;
      border: none;
      padding: 0.6rem 1.2rem;
      border-radius: 8px;
      cursor: pointer;
      font-family: var(--font-body);
      transition: all 0.2s ease;
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      text-decoration: none;
      font-size: 0.88rem;
    }
    .btn:hover {
      box-shadow: 0 0 15px var(--primary-glow);
      transform: translateY(-1px);
    }
    .btn-secondary {
      background: rgba(255, 255, 255, 0.05);
      color: var(--text-main);
      border: 1px solid var(--border-color);
    }
    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.1);
      box-shadow: none;
    }
    .logout-form { margin: 0; }
    .logout-btn {
      padding: 0.5rem 0.75rem;
      border: 1px solid var(--border-color);
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.04);
      color: var(--text-main);
      cursor: pointer;
      font: inherit;
      font-size: 0.82rem;
    }
    .route-results { display: grid; gap: 0.55rem; margin-top: 0.75rem; }
    .route-result {
      padding: 0.75rem;
      border: 1px solid var(--border-color);
      border-radius: 9px;
      background: rgba(255, 255, 255, 0.025);
      font-size: 0.8rem;
    }
    .route-result strong { display: block; margin-bottom: 0.25rem; }
    .route-result a { display: inline-block; margin-top: 0.45rem; color: var(--primary); }
    .route-note { color: var(--text-muted); font-size: 0.75rem; line-height: 1.45; }
    .route-status { color: var(--text-muted); font-size: 0.82rem; line-height: 1.45; }

    /* Callout Alert */
    .callout {
      background: rgba(139, 92, 246, 0.08);
      border-left: 4px solid var(--accent);
      padding: 1rem;
      border-radius: 0 10px 10px 0;
      margin-top: 1rem;
      font-size: 0.85rem;
      line-height: 1.5;
    }
    .callout strong { color: var(--accent); }
  </style>
</head>
<body>

  <header>
    <div class="brand-title">
      <span class="quantum-badge">Quantum-Inspired</span>
      Groundwater Potential Mapping
    </div>
    <div class="nav-tabs">
      <button class="nav-btn active" id="tab-map-btn" onclick="switchTab('map')">Geospatial Explorer</button>
      <button class="nav-btn" id="tab-lab-btn" onclick="switchTab('lab')">Quantum-Inspired Lab</button>
      <button class="nav-btn" id="tab-bench-btn" onclick="switchTab('bench')">Model Benchmarks</button>
      <button class="nav-btn" id="tab-xai-btn" onclick="switchTab('xai')">Explainability (XAI)</button>
      <button class="nav-btn" id="tab-gis-btn" onclick="switchTab('gis')">GIS Deliverables</button>
    </div>
    <div class="study-area-pill">
      District: <span id="active-district-label">Anantapur</span>
    </div>
    <form class="logout-form" method="post" action="{{ url_for('logout') }}">
      <button class="logout-btn" type="submit">Sign out</button>
    </form>
  </header>

  <main class="container">

    <!-- 1. MAP TAB -->
    <div id="tab-map" class="tab-content active">
      <div class="map-grid">
        <div class="map-card">
          <div id="map"></div>
          <div class="map-controls-overlay">
            <div class="control-title">Study District</div>
            <select id="district-select" class="district-select" onchange="selectDistrict(this.value)">
              <option value="anantapur">Anantapur</option>
              <option value="kadapa">Kadapa (Y.S.R.)</option>
              <option value="kurnool">Kurnool</option>
              <option value="chittoor">Chittoor</option>
            </select>
            <div id="district-status" class="district-status">
              2011 Census boundaries. Groundwater-potential model results are available only for Anantapur.
            </div>
            <div class="control-title">Groundwater Monitoring</div>
            <label class="control-item">
              <span>CGWB measured water levels</span>
              <input type="checkbox" id="toggle-groundwater-observations" checked onchange="toggleGroundwaterObservations()">
            </label>
            <div id="groundwater-observation-status" class="district-status" role="status">
              Loading historical station measurements...
            </div>
            <div style="font-size:0.75rem; color:var(--text-muted); margin-top:0.4rem;">
              Latest available station readings from 1996–2017; these are historical measurements, not live levels or potential predictions.
            </div>
            <div id="anantapur-layer-controls">
              <div class="control-title">Anantapur Model Layer</div>
              <label class="control-item">
                <span>Potential Zones (5 Classes)</span>
                <input type="radio" name="layer" value="classes" checked onchange="setOverlay('classes')">
              </label>
              <label class="control-item">
                <span>Continuous Index (0-1)</span>
                <input type="radio" name="layer" value="continuous" onchange="setOverlay('continuous')">
              </label>
              <label class="control-item">
                <span>Prediction Uncertainty</span>
                <input type="radio" name="layer" value="uncertainty" onchange="setOverlay('uncertainty')">
              </label>
            </div>
            <hr style="border:0; border-top:1px solid var(--border-color); margin: 0.6rem 0;">
            <div class="control-title">District Boundaries</div>
            <label class="control-item">
              <span>Show all four boundaries</span>
              <input type="checkbox" id="toggle-boundary" checked onchange="toggleBoundary()">
            </label>
            <div id="anantapur-hydro-controls">
              <div class="control-title">Anantapur Hydro Layers</div>
              <label class="control-item">
                <span>Rivers & Streams (DEM Network)</span>
                <input type="checkbox" id="toggle-rivers" checked onchange="toggleRivers()">
              </label>
              <label class="control-item">
                <span>Waterbodies & Lakes (WRIS)</span>
                <input type="checkbox" id="toggle-waterbodies" checked onchange="toggleWaterbodies()">
              </label>
              <label class="control-item">
                <span>Field Wells (6,076)</span>
                <input type="checkbox" id="toggle-wells" checked onchange="toggleWells()">
              </label>
            </div>
            <div id="other-district-hydro-controls" style="display:none;">
              <div class="control-title">Wells & Rivers</div>
              <label class="control-item">
                <span>SOI mapped wells & tube wells</span>
                <input type="checkbox" id="toggle-district-wells" checked onchange="toggleDistrictWells()">
              </label>
              <label class="control-item">
                <span>Rivers & major streams (HydroRIVERS)</span>
                <input type="checkbox" id="toggle-district-rivers" checked onchange="toggleDistrictRivers()">
              </label>
              <div id="district-hydro-status" class="district-status" role="status">
                Well and river layers are available for this district.
              </div>
              <div style="font-size:0.75rem; color:var(--text-muted); margin-top:0.4rem;">
                Well symbols are mapped locations, not current well status. HydroRIVERS omits smaller streams; river flow is not verified.
              </div>
            </div>
            <div id="anantapur-sample-note" style="font-size:0.75rem; color:var(--text-muted); margin-top:0.6rem;">
              Click anywhere on the district to sample live terrain covariates & model score.
            </div>
          </div>
        </div>

        <!-- Right Side Inspector -->
        <div class="inspector-panel">
          <div id="anantapur-inspector">
          <div class="panel-header">
            <h3>Live Point Sampler</h3>
            <p>Click on the map or view sampled coordinates</p>
          </div>

          <div id="sample-output" class="sampler-result">
            <div style="font-size:0.75rem; color:var(--text-muted); display:flex; justify-content:space-between;">
              <span id="sample-coords">Lat: 14.6800, Lon: 77.6000</span>
              <span style="color:var(--primary); font-weight:600;">Active Pixel</span>
            </div>
            <div style="display:flex; align-items:baseline; justify-content:space-between; margin-top:0.5rem;">
              <div>
                <div style="font-size:0.75rem; color:var(--text-muted);">Potential Index</div>
                <div id="sample-potential" style="font-size:1.6rem; font-weight:700; color:var(--primary); font-family:var(--font-heading);">0.9985</div>
              </div>
              <div style="text-align:right;">
                <div style="font-size:0.75rem; color:var(--text-muted);">Assigned Zone</div>
                <div id="sample-zone" style="font-size:1.05rem; font-weight:600; color:#a6d96a;">High Potential</div>
              </div>
            </div>
            <div style="margin-top:0.4rem; font-size:0.78rem; color:var(--text-muted);">
              3-Seed Ensemble SD (Uncertainty): <strong id="sample-unc" style="color:var(--text-main);">0.0019</strong>
            </div>

            <div class="covariate-grid" id="sample-covariates">
              <div class="covariate-item"><span>Elevation</span><strong id="cov-elev">349.0 m</strong></div>
              <div class="covariate-item"><span>Slope</span><strong id="cov-slope">0.50 deg</strong></div>
              <div class="covariate-item"><span>Topographic Wetness (TWI)</span><strong id="cov-twi">11.03</strong></div>
              <div class="covariate-item"><span>Dist to Waterbody</span><strong id="cov-dtw">1183.8 m</strong></div>
              <div class="covariate-item"><span>Drainage Density</span><strong id="cov-dd">0.65 km/km²</strong></div>
              <div class="covariate-item"><span>Dist to Drainage</span><strong id="cov-dtd">484.7 m</strong></div>
            </div>
          </div>

          <section class="sampler-result">
            <div class="panel-header">
              <h3>Find Nearby Water</h3>
              <p>Search the nearest mapped perennial wells and waterbodies from your current location.</p>
            </div>
            <button class="btn" id="nearby-button" type="button" onclick="findNearbyWater()">Use My Location</button>
            <div id="nearby-status" class="route-status" role="status" aria-live="polite" style="margin-top:0.65rem;">
              Your browser will ask permission to use your location.
            </div>
            <div id="nearby-results" class="route-results"></div>
            <p class="route-note" style="margin-top:0.75rem;">
              Distances are straight-line estimates. Well locations are from project data; current water availability and public access are not verified. Directions open Google Maps only when selected.
            </p>
          </section>

          <div class="legend-box">
            <div class="control-title">Classification Legend (Equal-Area Quintiles)</div>
            <div class="legend-row"><div class="legend-color" style="background:#1a9641;"></div><span>Very High Potential (20.0% district area)</span></div>
            <div class="legend-row"><div class="legend-color" style="background:#a6d96a;"></div><span>High Potential (20.0% district area)</span></div>
            <div class="legend-row"><div class="legend-color" style="background:#ffffbf;"></div><span>Moderate Potential (20.0% district area)</span></div>
            <div class="legend-row"><div class="legend-color" style="background:#fdae61;"></div><span>Low Potential (20.0% district area)</span></div>
            <div class="legend-row"><div class="legend-color" style="background:#d7191c;"></div><span>Very Low Potential (20.0% district area)</span></div>
            <div style="border-top:1px solid var(--border-color); margin:0.4rem 0;"></div>
            <div class="legend-row"><div class="legend-color" style="background:#00b4d8; height:4px; border-radius:2px;"></div><span>Rivers & Drainage Channels (DEM)</span></div>
            <div class="legend-row"><div class="legend-color" style="background:#0077b6; opacity:0.85;"></div><span>Lakes & Reservoirs (WRIS)</span></div>
          </div>

          <div class="kpi-row">
            <div class="kpi-card">
              <div class="kpi-label">Model Deployed</div>
              <div class="kpi-value" style="font-size:1.05rem;">DNN MLP</div>
              <span class="kpi-badge" style="background:rgba(6, 182, 212, 0.15); color:var(--primary);">Highest PR-AUC</span>
            </div>
            <div class="kpi-card">
              <div class="kpi-label">Field Wells</div>
              <div class="kpi-value">6,076</div>
              <span class="kpi-badge" style="background:rgba(244, 63, 94, 0.15); color:var(--rose);">25 Dry (0.4%)</span>
            </div>
          </div>
          </div>
          <div id="boundary-only-inspector" style="display:none;">
            <div class="panel-header">
              <h3 id="boundary-only-title">District Boundary and Hydrography</h3>
              <p>Mapped wells, rivers, and historical groundwater measurements</p>
            </div>
            <div class="callout">
              <strong>Mapped features and observations, not predictions.</strong> Well and river layers use public map datasets; CGWB markers show historical measurements from 1996–2017. None of these layers verifies current well operation or river flow, and no groundwater-potential scores are shown for this district.
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 2. QUANTUM LAB TAB -->
    <div id="tab-lab" class="tab-content">
      <div class="grid-2col">
        <div class="card">
          <div class="card-title">
            <span>Simulated Q-Bit Register (15-Bit Chromosome)</span>
            <span class="quantum-badge">QIEA Engine</span>
          </div>
          <p style="font-size:0.85rem; color:var(--text-muted); margin-bottom:1rem;">
            Following Han & Kim (2002), candidate CNN configurations are encoded as simulated Q-bits $[\cos\theta_i, \sin\theta_i]^T$. Probability of observing bit 1 is $P = \sin^2\theta$.
          </p>
          <div class="qbit-container" id="qbit-grid">
            <!-- Populated via JS -->
          </div>
          <div style="display:flex; justify-content:space-between; align-items:center; margin-top:1.2rem;">
            <button class="btn" onclick="stepQIEA()">Simulate Rotation Gate Draw</button>
            <span id="qiea-step-status" style="font-size:0.8rem; color:var(--text-muted);">Initial superposition ($\theta = \pi/4$)</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>Quantum-Inspired vs Random Search Convergence</span>
            <span style="font-size:0.75rem; color:var(--text-muted);">5 Spatial Folds Benchmark</span>
          </div>
          <img src="/figures/step17_qiea_vs_random_convergence.png" alt="QIEA Convergence" style="width:100%; border-radius:10px; border:1px solid var(--border-color);">
          <div class="callout">
            <strong>Honest Scientific Finding:</strong> QIEA beat budget-matched random search on the inner CV search objective in <strong>5 out of 5 spatial folds</strong>. However, due to extreme spatial clustering of the 25 dry wells, outer test PR-AUC was 0.076.
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>QIEA Optimal Architecture Selection (Fold by Fold)</span>
        </div>
        <table class="metric-table">
          <thead>
            <tr>
              <th>Fold</th>
              <th>Evals</th>
              <th>QIEA Inner Fitness</th>
              <th>Random Inner Fitness</th>
              <th>Patch Size</th>
              <th>Filters (C1/C2)</th>
              <th>Learning Rate</th>
              <th>Layers Selected</th>
            </tr>
          </thead>
          <tbody id="qiea-table-body">
            <tr><td>Fold 0</td><td>42</td><td class="badge-winner">0.373</td><td>0.292</td><td>5x5</td><td>16 / 16</td><td>0.003</td><td>Elevation, Curvature, Drainage Density, Dist Waterbody</td></tr>
            <tr><td>Fold 1</td><td>42</td><td class="badge-winner">0.159</td><td>0.134</td><td>11x11</td><td>16 / 32</td><td>0.001</td><td>Slope, Aspect, Curvature, Drainage Density, Drainage & Waterbody Dist</td></tr>
            <tr><td>Fold 2</td><td>42</td><td class="badge-winner">0.121</td><td>0.049</td><td>11x11</td><td>16 / 32</td><td>0.001</td><td>Drainage Density, Dist Drainage, Dist Waterbody</td></tr>
            <tr><td>Fold 3</td><td>42</td><td class="badge-winner">0.568</td><td>0.538</td><td>5x5</td><td>16 / 16</td><td>0.003</td><td>Elevation, Aspect, Curvature, TWI, Dist Drainage, Dist Waterbody</td></tr>
            <tr><td>Fold 4</td><td>42</td><td class="badge-winner">0.296</td><td>0.155</td><td>5x5</td><td>8 / 32</td><td>0.001</td><td>Elevation, Aspect, Curvature, Dist Waterbody</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- 3. BENCHMARK TAB -->
    <div id="tab-bench" class="tab-content">
      <div class="grid-2col">
        <div class="card">
          <div class="card-title"><span>5-Fold Spatial CV Model Comparison</span></div>
          <table class="metric-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>ROC-AUC</th>
                <th>PR-AUC (Dry)</th>
                <th>Balanced Acc</th>
                <th>Macro-F1</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Deep Neural Network (MLP)</strong></td>
                <td>0.792</td>
                <td style="color:var(--emerald); font-weight:700;">0.112</td>
                <td>0.632</td>
                <td>0.551</td>
                <td><span class="badge-winner">Deployed Map Model</span></td>
              </tr>
              <tr>
                <td>Baseline Spatial CNN</td>
                <td>0.889</td>
                <td>0.106</td>
                <td>0.773</td>
                <td>0.608</td>
                <td>Candidate</td>
              </tr>
              <tr>
                <td>Random Forest Baseline</td>
                <td>0.876</td>
                <td>0.093</td>
                <td>0.520</td>
                <td>0.533</td>
                <td>Candidate</td>
              </tr>
              <tr>
                <td>Quantum-Inspired CNN (QIEA)</td>
                <td>0.847</td>
                <td>0.076</td>
                <td>0.786</td>
                <td>0.565</td>
                <td>Candidate</td>
              </tr>
              <tr style="opacity:0.65;">
                <td>Diagnostic: Location-Only (x,y)</td>
                <td>1.000</td>
                <td>0.977</td>
                <td>0.920</td>
                <td>0.956</td>
                <td>Spatial Autocorrelation Diagnostic</td>
              </tr>
            </tbody>
          </table>
          <p style="font-size:0.75rem; color:var(--text-muted); margin-top:0.75rem;">
            Prevalence PR-AUC baseline is 0.0041 (25 dry / 6076 wells). All candidate models exceed random baseline by >18x.
          </p>
        </div>

        <div class="card">
          <div class="card-title"><span>Confusion Matrices Across Spatial Folds</span></div>
          <img src="/figures/step20_confusion_matrices_all_models.png" alt="Confusion Matrices" style="width:100%; border-radius:10px; border:1px solid var(--border-color);">
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>CGWB Real Measured Depth Benchmark (Negative R² Investigation)</span></div>
        <p style="font-size:0.85rem; color:var(--text-muted); line-height:1.6;">
          Real Central Ground Water Board (CGWB) depth-to-water measurements across 201 monitoring stations (5,755 quarterly observations from 1996 to 2017) were evaluated with Random Forest and Ridge regression.
          <strong>Empirical Result: Test R² = -0.091 to -0.539</strong>. This is an honest, valuable scientific finding: terrain covariates alone (slope, DEM, curvature) cannot predict subsurface aquifer depths without lithology, geology, and rainfall data.
        </p>
      </div>
    </div>

    <!-- 4. EXPLAINABILITY TAB -->
    <div id="tab-xai" class="tab-content">
      <div class="grid-2col">
        <div class="card">
          <div class="card-title"><span>SHAP Feature Importance (TreeExplainer)</span></div>
          <img src="/figures/step21_shap_summary_rf.png" alt="SHAP Summary Plot" style="width:100%; border-radius:10px; border:1px solid var(--border-color);">
          <div style="margin-top:1rem;">
            <div style="font-size:0.82rem; font-weight:600; margin-bottom:0.5rem;">Mean |SHAP Value| by Feature:</div>
            <div style="font-size:0.8rem; color:var(--text-muted); line-height:1.6;" id="shap-bars">
              <!-- Populated via JS -->
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>CNN Occlusion Sensitivity vs Input Gradient Saliency</span></div>
          <img src="/figures/step21_cnn_importance.png" alt="CNN Importance" style="width:100%; border-radius:10px; border:1px solid var(--border-color);">
          <div class="callout">
            <strong>Architecture Disagreement Reported:</strong> Random Forest / SHAP identifies <code>dist_to_waterbody_m</code> and <code>elevation_m</code> as dominant drivers, while the spatial CNN attributes highest importance to <code>Topographic Wetness Index (TWI)</code>.
          </div>
        </div>
      </div>
    </div>

    <!-- 5. GIS DELIVERABLES TAB -->
    <div id="tab-gis" class="tab-content">
      <div class="card">
        <div class="card-title"><span>GIS Outputs & QGIS Integration</span></div>
        <p style="font-size:0.88rem; color:var(--text-muted); margin-bottom:1.5rem; line-height:1.6;">
          All spatial outputs are verified on <strong>EPSG:32643 (UTM Zone 43N)</strong> at <strong>90 m grid resolution</strong> and genuinely clipped to the Anantapur District boundary. They can be opened in QGIS, ArcGIS, or any GIS tool.
        </p>

        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:1rem;">
          <div class="kpi-card" style="padding:1.25rem;">
            <div style="font-weight:600; font-size:0.95rem; margin-bottom:0.4rem;">QGIS Master Project File</div>
            <p style="font-size:0.8rem; color:var(--text-muted); margin-bottom:1rem;">Pre-styled project with 17 layers, boundaries, classifications, and well points.</p>
            <a href="/gis_download/Anantapur_Groundwater_Potential.qgs" class="btn" download>Download .QGS File</a>
          </div>

          <div class="kpi-card" style="padding:1.25rem;">
            <div style="font-weight:600; font-size:0.95rem; margin-bottom:0.4rem;">Final Potential GeoTIFF</div>
            <p style="font-size:0.8rem; color:var(--text-muted); margin-bottom:1rem;">Continuous index raster (2,347,844 valid pixels, float32, NoData -9999).</p>
            <a href="/gis_download/Anantapur_Groundwater_Potential_Final.tif" class="btn btn-secondary" download>Download Continuous GeoTIFF</a>
          </div>

          <div class="kpi-card" style="padding:1.25rem;">
            <div style="font-weight:600; font-size:0.95rem; margin-bottom:0.4rem;">Classified Zones (GeoPackage)</div>
            <p style="font-size:0.8rem; color:var(--text-muted); margin-bottom:1rem;">Vectorized 5 equal-area potential zone polygons (~3,803 km² each).</p>
            <a href="/gis_download/Anantapur_Groundwater_Potential_Classes.gpkg" class="btn btn-secondary" download>Download GeoPackage</a>
          </div>

          <div class="kpi-card" style="padding:1.25rem;">
            <div style="font-weight:600; font-size:0.95rem; margin-bottom:0.4rem;">Prediction Uncertainty GeoTIFF</div>
            <p style="font-size:0.8rem; color:var(--text-muted); margin-bottom:1rem;">Genuine 3-seed neural network ensemble standard deviation (0 to 0.462).</p>
            <a href="/gis_download/Anantapur_Groundwater_Potential_Uncertainty.tif" class="btn btn-secondary" download>Download Uncertainty GeoTIFF</a>
          </div>
        </div>
      </div>
    </div>

  </main>

  <script>
    // Tab switching
    function switchTab(name) {
      document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      document.getElementById('tab-' + name + '-btn').classList.add('active');
      if (name === 'map' && window.map) {
        setTimeout(() => window.map.invalidateSize(), 100);
      }
    }

    // Leaflet Map Initialization
    let map, districtsLayer, wellsLayer, overlayLayer, riversLayer, waterbodiesLayer, nearbyLayer;
    let groundwaterObservationsData = null, groundwaterObservationsLayer = null;
    let districtWellsLayer = null, districtRiversLayer = null;
    let activeDistrict = 'anantapur';
    const districtLabels = {
      anantapur: 'Anantapur',
      kadapa: 'Kadapa (Y.S.R.)',
      kurnool: 'Kurnool',
      chittoor: 'Chittoor'
    };
    const districtCenter = [14.68, 77.60];
    const imageBounds = [[13.670594, 76.750445], [15.241383, 78.490521]];

    function districtBoundaryStyle(feature) {
      const selected = feature.properties.district_id === activeDistrict;
      return {
        color: selected ? '#06b6d4' : '#64748b',
        weight: selected ? 3 : 1.5,
        opacity: selected ? 1 : 0.75,
        fillColor: selected ? '#06b6d4' : '#64748b',
        fillOpacity: selected ? 0.12 : 0.025
      };
    }

    function selectDistrict(districtId) {
      const label = districtLabels[districtId];
      if (!label) return;

      activeDistrict = districtId;
      const isAnantapur = districtId === 'anantapur';
      document.getElementById('district-select').value = districtId;
      document.getElementById('active-district-label').textContent = label;
      document.getElementById('district-status').textContent = isAnantapur
        ? '2011 Census boundary. Groundwater-potential layers are available for Anantapur.'
        : `Historical CGWB station observations are shown for ${label}; groundwater-potential model data are unavailable.`;
      document.getElementById('anantapur-layer-controls').style.display = isAnantapur ? '' : 'none';
      document.getElementById('anantapur-hydro-controls').style.display = isAnantapur ? '' : 'none';
      document.getElementById('other-district-hydro-controls').style.display = isAnantapur ? 'none' : '';
      document.getElementById('anantapur-sample-note').style.display = isAnantapur ? '' : 'none';
      document.getElementById('anantapur-inspector').style.display = isAnantapur ? '' : 'none';
      document.getElementById('boundary-only-inspector').style.display = isAnantapur ? 'none' : '';
      document.getElementById('boundary-only-title').textContent = `${label} Boundary`;
      updateGroundwaterObservations();
      if (isAnantapur) {
        clearDistrictHydroLayers();
      } else {
        loadDistrictHydroLayers(districtId);
      }

      if (districtsLayer) {
        districtsLayer.setStyle(districtBoundaryStyle);
        const selectedBoundary = districtsLayer.getLayers().find(
          layer => layer.feature.properties.district_id === districtId
        );
        if (selectedBoundary) {
          map.fitBounds(selectedBoundary.getBounds(), { padding: [20, 20], maxZoom: 10 });
        }
      }

      if (!isAnantapur) {
        [overlayLayer, riversLayer, waterbodiesLayer, wellsLayer, nearbyLayer].forEach(layer => {
          if (layer && map.hasLayer(layer)) map.removeLayer(layer);
        });
        if (nearbyLayer) nearbyLayer.clearLayers();
        return;
      }

      const selectedLayer = document.querySelector('input[name="layer"]:checked');
      setOverlay(selectedLayer ? selectedLayer.value : 'classes');
      if (document.getElementById('toggle-rivers').checked && riversLayer) map.addLayer(riversLayer);
      if (document.getElementById('toggle-waterbodies').checked && waterbodiesLayer) map.addLayer(waterbodiesLayer);
      if (document.getElementById('toggle-wells').checked && wellsLayer) map.addLayer(wellsLayer);
      if (nearbyLayer) map.addLayer(nearbyLayer);
    }

    function initMap() {
      map = L.map('map', {
        zoomControl: false,
        attributionControl: false,
        preferCanvas: true
      }).setView(districtCenter, 9);
      window.map = map;
      nearbyLayer = L.layerGroup().addTo(map);

      L.control.zoom({ position: 'bottomright' }).addTo(map);

      // Dark Basemap
      L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        maxZoom: 18,
        subdomains: 'abcd'
      }).addTo(map);

      // Add Transparent Classified Overlay by default
      setOverlay('classes');

      // Add Transparent Rivers & Drainage Network Overlay
      riversLayer = L.imageOverlay('/overlays/overlay_rivers_transparent.png', imageBounds, {
        opacity: 0.95
      }).addTo(map);

      // Fetch and add Waterbodies GeoJSON (WRIS)
      fetch('/api/waterbodies')
        .then(r => r.json())
        .then(data => {
          waterbodiesLayer = L.geoJSON(data, {
            style: {
              color: '#00b4d8',
              fillColor: '#0077b6',
              weight: 1.5,
              opacity: 0.9,
              fillOpacity: 0.7
            },
            onEachFeature: function(feature, layer) {
              const p = feature.properties || {};
              const name = p.wbname || 'Unnamed Waterbody';
              const river = p.river_name || 'Penna Basin / Tributary';
              const area = p.area_ha ? `${parseFloat(p.area_ha).toFixed(1)} ha` : 'N/A';
              layer.bindPopup(`
                <div style="font-family:sans-serif; font-size:12px; line-height:1.4;">
                  <strong style="color:#00b4d8;">Waterbody:</strong> ${name}<br>
                  <strong>River / Basin:</strong> ${river}<br>
                  <strong>Area:</strong> ${area}<br>
                  <strong>District:</strong> ${p.district || 'Anantapur'}
                </div>
              `);
            }
          });
          if (activeDistrict === 'anantapur' && document.getElementById('toggle-waterbodies').checked) {
            waterbodiesLayer.addTo(map);
          }
        });

      fetch('/api/groundwater-observations')
        .then(response => {
          if (!response.ok) throw new Error('CGWB station observations could not be loaded.');
          return response.json();
        })
        .then(data => {
          groundwaterObservationsData = data;
          updateGroundwaterObservations();
        })
        .catch(error => {
          document.getElementById('groundwater-observation-status').textContent = error.message;
        });

      // Fetch and add 2011 Census boundaries for the four study districts
      fetch('/api/districts')
        .then(response => {
          if (!response.ok) throw new Error('District boundaries could not be loaded.');
          return response.json();
        })
        .then(geojson => {
          districtsLayer = L.geoJSON(geojson, {
            style: districtBoundaryStyle,
            onEachFeature: function(feature, layer) {
              const districtId = feature.properties.district_id;
              const districtName = districtLabels[districtId];
              layer.bindPopup(`<strong>${districtName}</strong><br>2011 Census boundary`);
              layer.on('click', event => {
                L.DomEvent.stopPropagation(event);
                selectDistrict(districtId);
              });
            }
          });
          if (document.getElementById('toggle-boundary').checked) districtsLayer.addTo(map);
          selectDistrict(activeDistrict);
        })
        .catch(error => {
          document.getElementById('district-status').textContent = error.message;
        });

      // Fetch and add Well Points
      fetch('/api/wells')
        .then(r => r.json())
        .then(wells => {
          const markers = [];
          wells.forEach(w => {
            const isDry = w.actual_dry === 1;
            const marker = L.circleMarker([w.latitude, w.longitude], {
              radius: isDry ? 5 : 3,
              fillColor: isDry ? '#f43f5e' : '#38bdf8',
              color: isDry ? '#ffffff' : '#0284c7',
              weight: isDry ? 1.5 : 0.5,
              opacity: 0.9,
              fillOpacity: isDry ? 0.95 : 0.6
            }).bindPopup(`
              <div style="font-family:sans-serif; font-size:12px;">
                <strong>Sample ID:</strong> ${w.sample_id}<br>
                <strong>Status:</strong> <span style="color:${isDry ? '#f43f5e':'#10b981'}; font-weight:bold;">${isDry ? 'DRY' : 'PERENNIAL'}</span><br>
                <strong>P(Dry):</strong> ${w.predicted_p_dry ? w.predicted_p_dry.toFixed(4) : 'N/A'}<br>
                <strong>Abs Error:</strong> ${w.absolute_error ? w.absolute_error.toFixed(4) : 'N/A'}<br>
                <strong>CV Fold:</strong> ${w.fold}
              </div>
            `);
            markers.push(marker);
          });
          wellsLayer = L.featureGroup(markers);
          if (activeDistrict === 'anantapur' && document.getElementById('toggle-wells').checked) {
            wellsLayer.addTo(map);
          }
        });

      // Interactive Map Click Sampler
      map.on('click', function(e) {
        if (activeDistrict === 'anantapur') samplePoint(e.latlng.lat, e.latlng.lng);
      });
    }

    function setOverlay(type) {
      if (!map || activeDistrict !== 'anantapur') return;
      if (overlayLayer && map.hasLayer(overlayLayer)) map.removeLayer(overlayLayer);
      let filename = 'overlay_classes_transparent.png';
      if (type === 'continuous') filename = 'overlay_potential_transparent.png';
      if (type === 'uncertainty') filename = 'overlay_uncertainty_transparent.png';
      overlayLayer = L.imageOverlay('/overlays/' + filename, imageBounds, { opacity: 0.85 }).addTo(map);
    }

    function toggleBoundary() {
      const show = document.getElementById('toggle-boundary').checked;
      if (!districtsLayer) return;
      if (show) { map.addLayer(districtsLayer); } else { map.removeLayer(districtsLayer); }
    }

    function toggleGroundwaterObservations() {
      updateGroundwaterObservations();
    }

    function clearDistrictHydroLayers() {
      [districtWellsLayer, districtRiversLayer].forEach(layer => {
        if (layer && map && map.hasLayer(layer)) map.removeLayer(layer);
      });
      districtWellsLayer = null;
      districtRiversLayer = null;
    }

    function loadDistrictHydroLayers(districtId) {
      clearDistrictHydroLayers();
      const status = document.getElementById('district-hydro-status');
      status.textContent = 'Loading mapped wells and rivers...';

      fetch(`/api/hydro-layers/${encodeURIComponent(districtId)}`)
        .then(response => {
          if (!response.ok) throw new Error('Mapped wells and rivers could not be loaded.');
          return response.json();
        })
        .then(data => {
          if (activeDistrict !== districtId) return;
          districtWellsLayer = L.geoJSON(data.wells, {
            pointToLayer: function(feature, latlng) {
              const tubeWell = feature.properties.source_type === 'SOI tube-well symbol';
              return L.circleMarker(latlng, {
                radius: 3,
                color: tubeWell ? '#ffffff' : '#0f172a',
                weight: 0.6,
                fillColor: tubeWell ? '#f59e0b' : '#38bdf8',
                fillOpacity: 0.8
              });
            },
            onEachFeature: function(feature, layer) {
              const properties = feature.properties;
              const popup = document.createElement('div');
              const title = document.createElement('strong');
              title.textContent = properties.source_type;
              popup.append(title, document.createElement('br'));
              popup.append('Mapped well location; current operation and water availability are not verified.');
              layer.bindPopup(popup);
            }
          });
          districtRiversLayer = L.geoJSON(data.rivers, {
            style: { color: '#22d3ee', weight: 2, opacity: 0.85 },
            onEachFeature: function(feature, layer) {
              const properties = feature.properties;
              const popup = document.createElement('div');
              const title = document.createElement('strong');
              title.textContent = 'HydroRIVERS reach';
              popup.append(title, document.createElement('br'));
              popup.append(`Stream order: ${properties.stream_order}`);
              popup.append(document.createElement('br'));
              popup.append(`Catchment area: ${Number(properties.catchment_area_km2).toFixed(1)} km²`);
              popup.append(document.createElement('br'));
              popup.append('Mapped network reach; current river flow is not verified.');
              layer.bindPopup(popup);
            }
          });
          updateDistrictHydroLayerVisibility();
          status.textContent = `Showing ${data.wells.features.length.toLocaleString()} mapped well locations and ${data.rivers.features.length.toLocaleString()} river reaches.`;
        })
        .catch(error => {
          if (activeDistrict === districtId) status.textContent = error.message;
        });
    }

    function updateDistrictHydroLayerVisibility() {
      if (!map) return;
      const wellsToggle = document.getElementById('toggle-district-wells');
      const riversToggle = document.getElementById('toggle-district-rivers');
      if (districtWellsLayer) {
        if (wellsToggle.checked && !map.hasLayer(districtWellsLayer)) map.addLayer(districtWellsLayer);
        if (!wellsToggle.checked && map.hasLayer(districtWellsLayer)) map.removeLayer(districtWellsLayer);
      }
      if (districtRiversLayer) {
        if (riversToggle.checked && !map.hasLayer(districtRiversLayer)) map.addLayer(districtRiversLayer);
        if (!riversToggle.checked && map.hasLayer(districtRiversLayer)) map.removeLayer(districtRiversLayer);
      }
    }

    function toggleDistrictWells() {
      updateDistrictHydroLayerVisibility();
    }

    function toggleDistrictRivers() {
      updateDistrictHydroLayerVisibility();
    }

    function updateGroundwaterObservations() {
      if (!map || !groundwaterObservationsData) return;
      if (groundwaterObservationsLayer && map.hasLayer(groundwaterObservationsLayer)) {
        map.removeLayer(groundwaterObservationsLayer);
      }

      const features = groundwaterObservationsData.features.filter(
        feature => feature.properties.district_id === activeDistrict
      );
      const status = document.getElementById('groundwater-observation-status');
      const show = document.getElementById('toggle-groundwater-observations').checked;
      if (!show) {
        status.textContent = `${features.length} station records available; observation markers are hidden.`;
        return;
      }
      if (!features.length) {
        status.textContent = `No CGWB station records are available for ${districtLabels[activeDistrict]}.`;
        return;
      }

      status.textContent = `Showing ${features.length} stations. The latest available reading varies by station (1996–2017).`;
      groundwaterObservationsLayer = L.geoJSON(
        { type: 'FeatureCollection', features },
        {
          pointToLayer: function(feature, latlng) {
            return L.circleMarker(latlng, {
              radius: 5,
              color: '#ffffff',
              weight: 1,
              fillColor: '#22d3ee',
              fillOpacity: 0.9
            });
          },
          onEachFeature: function(feature, layer) {
            const properties = feature.properties;
            const popup = document.createElement('div');
            popup.style.fontFamily = 'sans-serif';
            popup.style.fontSize = '12px';
            const addRow = (label, value) => {
              const strong = document.createElement('strong');
              strong.textContent = `${label}: `;
              popup.append(strong, document.createTextNode(String(value)));
              popup.appendChild(document.createElement('br'));
            };
            addRow('CGWB station', properties.station_code);
            addRow('District', properties.district_name);
            addRow(
              'Latest measured depth',
              `${Number(properties.latest_depth_to_water_m).toFixed(2)} m below ground`
            );
            addRow('Measurement month', properties.latest_measurement_month);
            addRow('Readings in source', properties.measurement_count);
            layer.bindPopup(popup);
          }
        }
      ).addTo(map);
    }

    function toggleRivers() {
      if (activeDistrict !== 'anantapur') return;
      const show = document.getElementById('toggle-rivers').checked;
      if (show) {
        if (riversLayer) map.addLayer(riversLayer);
      } else {
        if (riversLayer) map.removeLayer(riversLayer);
      }
    }

    function toggleWaterbodies() {
      if (activeDistrict !== 'anantapur') return;
      const show = document.getElementById('toggle-waterbodies').checked;
      if (show) {
        if (waterbodiesLayer) map.addLayer(waterbodiesLayer);
      } else {
        if (waterbodiesLayer) map.removeLayer(waterbodiesLayer);
      }
    }

    function toggleWells() {
      if (activeDistrict !== 'anantapur') return;
      const show = document.getElementById('toggle-wells').checked;
      if (show) { map.addLayer(wellsLayer); } else { map.removeLayer(wellsLayer); }
    }

    function samplePoint(lat, lon) {
      document.getElementById('sample-coords').innerText = `Lat: ${lat.toFixed(4)}, Lon: ${lon.toFixed(4)}`;
      document.getElementById('sample-potential').innerText = 'Loading...';

      fetch(`/api/sample?lat=${lat}&lon=${lon}`)
        .then(r => r.json())
        .then(data => {
          if (!data.inside_district) {
            document.getElementById('sample-potential').innerText = 'Off-Grid';
            document.getElementById('sample-zone').innerText = 'Outside District';
            document.getElementById('sample-zone').style.color = '#888';
            document.getElementById('sample-unc').innerText = 'N/A';
            return;
          }
          document.getElementById('sample-potential').innerText = data.potential_score.toFixed(4);
          document.getElementById('sample-zone').innerText = data.class_name + ' Potential';
          document.getElementById('sample-zone').style.color = data.class_color;
          document.getElementById('sample-unc').innerText = data.uncertainty_sd.toFixed(4);

          const cov = data.covariates;
          document.getElementById('cov-elev').innerText = cov.elevation_m + ' m';
          document.getElementById('cov-slope').innerText = cov.slope_deg + ' deg';
          document.getElementById('cov-twi').innerText = cov.twi;
          document.getElementById('cov-dtw').innerText = cov.dist_to_waterbody_m + ' m';
          document.getElementById('cov-dd').innerText = cov.drainage_density_km_km2 + ' km/km²';
          document.getElementById('cov-dtd').innerText = cov.dist_to_drainage_m + ' m';
        });
    }

    function findNearbyWater() {
        const status = document.getElementById('nearby-status');
        const results = document.getElementById('nearby-results');
        const button = document.getElementById('nearby-button');

        if (!navigator.geolocation) {
          status.textContent = 'Location services are not available in this browser.';
          return;
        }

        button.disabled = true;
        status.textContent = 'Requesting your location...';
        results.replaceChildren();

        navigator.geolocation.getCurrentPosition(async position => {
          const latitude = position.coords.latitude;
          const longitude = position.coords.longitude;
          try {
            const response = await fetch(`/api/nearby?lat=${encodeURIComponent(latitude)}&lon=${encodeURIComponent(longitude)}`);
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Nearby search failed.');

            nearbyLayer.clearLayers();
            const sourceMarker = L.marker([latitude, longitude]).bindPopup('Your location');
            nearbyLayer.addLayer(sourceMarker);
            const items = [...data.waterbodies, ...data.wells];
            items.forEach(item => {
              const marker = L.circleMarker([item.latitude, item.longitude], {
                radius: 6,
                color: item.type === 'Waterbody' ? '#00b4d8' : '#10b981',
                fillOpacity: 0.85
              }).bindPopup(`${item.type}: ${item.name}`);
              nearbyLayer.addLayer(marker);
            });
            map.setView([latitude, longitude], 11);

            status.textContent = items.length
              ? 'Nearest mapped destinations (approximate straight-line distances):'
              : 'No nearby water locations are available in the project data.';
            renderNearbyResults('Waterbodies', data.waterbodies, results, latitude, longitude);
            renderNearbyResults('Perennial wells', data.wells, results, latitude, longitude);
          } catch (error) {
            status.textContent = error.message || 'Could not search nearby water locations.';
          } finally {
            button.disabled = false;
          }
        }, error => {
          const messages = {
            1: 'Location permission was denied. Allow location access in your browser and try again.',
            2: 'Your location could not be determined. Try again when location services are available.',
            3: 'Location request timed out. Please try again.'
          };
          status.textContent = messages[error.code] || 'Could not get your location.';
          button.disabled = false;
        }, { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 });
    }

    function renderNearbyResults(title, items, container, originLat, originLon) {
        if (!items.length) return;

        const heading = document.createElement('strong');
        heading.textContent = title;
        container.appendChild(heading);

        items.forEach(item => {
          const card = document.createElement('div');
          card.className = 'route-result';
          const name = document.createElement('strong');
          name.textContent = item.name;
          const distance = document.createElement('span');
          distance.textContent = `${item.distance_km.toFixed(1)} km straight-line distance`;
          const directions = document.createElement('a');
          const directionsUrl = new URL('https://www.google.com/maps/dir/');
          directionsUrl.searchParams.set('api', '1');
          directionsUrl.searchParams.set('origin', `${originLat},${originLon}`);
          directionsUrl.searchParams.set('destination', `${item.latitude},${item.longitude}`);
          directionsUrl.searchParams.set('travelmode', 'driving');
          directions.href = directionsUrl.toString();
          directions.target = '_blank';
          directions.rel = 'noopener noreferrer';
          directions.textContent = 'Get directions';
          card.append(name, distance, document.createElement('br'), directions);
          container.appendChild(card);
        });
    }

    // Quantum Lab Simulation
    const qbitNames = [
      "Layer: Elev", "Layer: Slope", "Layer: Aspect", "Layer: Curvature", "Layer: TWI",
      "Layer: DD", "Layer: Dist Drainage", "Layer: Dist Water", "Patch Size (2b)", "Conv1 Filters",
      "Conv2 Filters", "Dense Units", "Dropout Rate", "Learning Rate", "Aspect Circular"
    ];
    let qbitThetas = new Array(15).fill(Math.PI / 4);

    function renderQbits() {
      const grid = document.getElementById('qbit-grid');
      grid.innerHTML = '';
      qbitThetas.forEach((th, i) => {
        const prob1 = Math.pow(Math.sin(th), 2);
        const pct = Math.round(prob1 * 100);
        const cell = document.createElement('div');
        cell.className = 'qbit-cell';
        cell.innerHTML = `
          <div class="qbit-gauge" style="--pct: ${pct}%;">
            <div class="qbit-gauge-inner">${pct}%</div>
          </div>
          <div class="qbit-label" title="${qbitNames[i]}">${qbitNames[i]}</div>
        `;
        grid.appendChild(cell);
      });
    }

    let qStep = 0;
    function stepQIEA() {
      qStep++;
      qbitThetas = qbitThetas.map(th => {
        const delta = (Math.random() > 0.4 ? 0.05 : -0.05) * Math.PI;
        let n = th + delta;
        if (Math.random() < 0.04) n = (Math.PI / 2) - n; // Quantum NOT mutation
        return Math.max(0.05 * Math.PI, Math.min(0.45 * Math.PI, n));
      });
      renderQbits();
      document.getElementById('qiea-step-status').innerText = `Generation ${qStep}: Q-bits rotated toward optimal fitness draw`;
    }

    // Load explainability bars
    function loadXai() {
      fetch('/api/explainability')
        .then(r => r.json())
        .then(d => {
          if (d.shap_importance) {
            const container = document.getElementById('shap-bars');
            container.innerHTML = '';
            d.shap_importance.forEach(item => {
              const pct = (item.mean_abs_shap / 0.1878) * 100;
              container.innerHTML += `
                <div style="margin-bottom:0.4rem;">
                  <div style="display:flex; justify-content:space-between; font-size:0.75rem;">
                    <span>${item.feature}</span>
                    <strong style="color:var(--primary); font-family:var(--font-mono);">${item.mean_abs_shap.toFixed(4)}</strong>
                  </div>
                  <div style="width:100%; height:6px; background:rgba(255,255,255,0.05); border-radius:3px; margin-top:2px;">
                    <div style="width:${pct}%; height:100%; background:linear-gradient(90deg, #06b6d4, #8b5cf6); border-radius:3px;"></div>
                  </div>
                </div>
              `;
            });
          }
        });
    }

    document.addEventListener('DOMContentLoaded', () => {
      initMap();
      renderQbits();
      loadXai();
    });
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    if account_count() == 0:
        if not os.environ.get("APP_LOGIN_ID"):
            os.environ["APP_LOGIN_ID"] = input("Create login ID: ").strip()
        if not os.environ.get("APP_LOGIN_PASSWORD"):
            os.environ["APP_LOGIN_PASSWORD"] = getpass.getpass("Create login password: ")
        os.environ["APP_LOGIN_ID"] = os.environ.get("APP_LOGIN_ID", "").strip()
        if not os.environ["APP_LOGIN_ID"] or not os.environ["APP_LOGIN_PASSWORD"]:
            raise SystemExit("A non-empty login ID and password are required.")
        ensure_account_store()
    app.run(host=os.environ.get("APP_HOST", "127.0.0.1"), port=5000, debug=False)
