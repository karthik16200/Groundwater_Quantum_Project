import builtins
import io
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pytest

import app as webapp


@pytest.fixture
def account_db(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="webapp-auth-", dir=webapp.ROOT) as folder:
        monkeypatch.setattr(webapp, "ACCOUNT_DB_PATH", Path(folder) / "accounts.sqlite3")
        yield


@pytest.fixture
def client(monkeypatch, account_db):
    monkeypatch.setenv("APP_LOGIN_ID", "test-user")
    monkeypatch.setenv("APP_LOGIN_PASSWORD", "test-password")
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


def test_login_protects_dashboard_and_api(client):
    response = client.get("/")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/login")
    assert client.get("/api/groundwater-observations").status_code == 302

    response = client.post(
        "/login",
        data={"login_id": "test-user", "password": "wrong-password"},
    )
    assert response.status_code == 401

    response = client.post(
        "/login",
        data={"login_id": "test-user", "password": "test-password"},
    )
    assert response.status_code == 302
    assert client.get("/").status_code == 200
    assert client.get("/api/wells").status_code == 200
    assert client.get("/api/groundwater-observations").status_code == 200
    assert client.get("/api/hydro-layers/kadapa").status_code == 200

    assert client.post("/logout").status_code == 302
    assert client.get("/api/wells").status_code == 302
    assert client.get("/api/hydro-layers/kadapa").status_code == 302


def test_login_page_offers_account_creation(account_db):
    response = webapp.app.test_client().get("/login")
    assert response.status_code == 200
    assert b"Create an account" in response.data


def test_signup_creates_persistent_hashed_account_and_logs_in(client):
    signup_page = client.get("/register")
    assert signup_page.status_code == 200
    assert b"Create an account" in signup_page.data
    assert b"Email address" in signup_page.data

    response = client.post(
        "/register",
        data={
            "email": "New.User_1@example.com",
            "password": "a-strong-password-123",
            "confirm_password": "a-strong-password-123",
        },
    )
    assert response.status_code == 302
    assert client.get("/").status_code == 200

    with closing(sqlite3.connect(webapp.ACCOUNT_DB_PATH)) as connection:
        password_hash = connection.execute(
            "SELECT password_hash FROM accounts WHERE login_id = ?",
            ("new.user_1@example.com",),
        ).fetchone()[0]
    assert password_hash != "a-strong-password-123"

    assert client.post("/logout").status_code == 302
    response = client.post(
        "/login",
        data={
            "email": "NEW.USER_1@EXAMPLE.COM",
            "password": "a-strong-password-123",
        },
    )
    assert response.status_code == 302

    response = client.post(
        "/register",
        data={
            "email": "new.user_1@example.com",
            "password": "a-different-password-123",
            "confirm_password": "a-different-password-123",
        },
    )
    assert response.status_code == 409


@pytest.mark.parametrize(
    ("login_id", "password", "confirmation", "expected_status"),
    [
        ("not-an-email", "a-strong-password-123", "a-strong-password-123", 400),
        ("user@localhost", "a-strong-password-123", "a-strong-password-123", 400),
        ("valid.user@example.com", "too-short", "too-short", 400),
        (
            "valid.user@example.com",
            "a-strong-password-123",
            "a-different-password",
            400,
        ),
        (
            "a" * 243 + "@example.com",
            "a-strong-password-123",
            "a-strong-password-123",
            400,
        ),
    ],
)
def test_signup_rejects_invalid_details(
    client, login_id, password, confirmation, expected_status
):
    response = client.post(
        "/register",
        data={
            "email": login_id,
            "password": password,
            "confirm_password": confirmation,
        },
    )
    assert response.status_code == expected_status


def test_district_boundary_api_lists_four_2011_districts(client):
    client.post(
        "/login",
        data={"login_id": "test-user", "password": "test-password"},
    )
    response = client.get("/api/districts")

    assert response.status_code == 200
    features = response.get_json()["features"]
    districts = {feature["properties"]["district_id"]: feature["properties"] for feature in features}
    assert set(districts) == {"anantapur", "kadapa", "kurnool", "chittoor"}
    assert districts["kadapa"]["source_district_name"] == "Y.s.r."
    assert districts["anantapur"]["model_available"] is True
    assert all(not districts[name]["model_available"] for name in ("kadapa", "kurnool", "chittoor"))


def test_groundwater_observation_api_lists_historical_cgwb_stations_by_district(client):
    client.post(
        "/login",
        data={"login_id": "test-user", "password": "test-password"},
    )
    response = client.get("/api/groundwater-observations")

    assert response.status_code == 200
    data = response.get_json()
    assert data["dataset_period"] == "1996-05 to 2017-01"
    features = data["features"]
    station_counts = {}
    for feature in features:
        properties = feature["properties"]
        district_id = properties["district_id"]
        station_counts[district_id] = station_counts.get(district_id, 0) + 1
        assert properties["measurement_count"] > 0
        assert properties["latest_measurement_month"] <= "2017-01"
        assert properties["latest_depth_to_water_m"] is not None
        assert feature["geometry"]["type"] == "Point"

    assert station_counts == {
        "anantapur": 201,
        "kadapa": 111,
        "kurnool": 178,
        "chittoor": 153,
    }


def test_hydro_layers_api_returns_wells_and_rivers_for_other_districts(client):
    client.post(
        "/login",
        data={"login_id": "test-user", "password": "test-password"},
    )
    for district_id in ("kadapa", "kurnool", "chittoor"):
        response = client.get(f"/api/hydro-layers/{district_id}")
        assert response.status_code == 200
        data = response.get_json()
        assert data["district_id"] == district_id
        assert data["wells"]["features"]
        assert data["rivers"]["features"]
        assert all(
            feature["geometry"]["type"] == "Point"
            for feature in data["wells"]["features"]
        )
        assert all(
            feature["geometry"]["type"] in ("LineString", "MultiLineString")
            for feature in data["rivers"]["features"]
        )

    assert client.get("/api/hydro-layers/anantapur").status_code == 404


def test_dashboard_exposes_district_selector_and_hydro_layers(client):
    client.post(
        "/login",
        data={"login_id": "test-user", "password": "test-password"},
    )
    response = client.get("/")

    assert response.status_code == 200
    assert b'id="district-select"' in response.data
    assert b'value="kadapa"' in response.data
    assert b'value="kurnool"' in response.data
    assert b'value="chittoor"' in response.data
    assert b"CGWB measured water levels" in response.data
    assert b"not live levels or potential predictions" in response.data
    assert b"Mapped features and observations, not predictions" in response.data
    assert b"SOI mapped wells & tube wells" in response.data
    assert b"Rivers & major streams (HydroRIVERS)" in response.data


def test_nearby_search_returns_nearest_perennial_wells_and_waterbodies(
    client, monkeypatch
):
    wells_path = "test-wells.json"
    waterbodies_path = "test-waterbodies.geojson"
    test_data = {
        wells_path: json.dumps(
            [
                {
                    "sample_id": "near-dry",
                    "latitude": 14.0001,
                    "longitude": 77.0,
                    "actual_dry": 1,
                },
                {
                    "sample_id": "near-perennial",
                    "latitude": 14.001,
                    "longitude": 77.0,
                    "actual_dry": 0,
                },
            ]
        ),
        waterbodies_path: json.dumps({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"wbname": "Test tank"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [77.002, 14.0],
                        [77.003, 14.0],
                        [77.003, 14.001],
                        [77.002, 14.001],
                        [77.002, 14.0],
                    ]],
                },
            }],
        }),
    }

    original_open = builtins.open

    def open_test_data(path, *args, **kwargs):
        if str(path) in test_data:
            return io.StringIO(test_data[str(path)])
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", open_test_data)
    monkeypatch.setattr(webapp, "WELLS_PATH", wells_path)
    monkeypatch.setattr(webapp, "WATERBODIES_PATH", waterbodies_path)

    client.post(
        "/login",
        data={"login_id": "test-user", "password": "test-password"},
    )
    response = client.get("/api/nearby?lat=14&lon=77")

    assert response.status_code == 200
    result = response.get_json()
    assert result["wells"][0]["name"] == "Perennial well near-perennial"
    assert result["wells"][0]["distance_km"] > 0
    assert result["waterbodies"][0]["name"] == "Test tank"


@pytest.mark.parametrize("query", ["lat=abc&lon=77", "lat=91&lon=77", "lat=14&lon=181"])
def test_nearby_search_rejects_invalid_coordinates(client, query):
    client.post(
        "/login",
        data={"login_id": "test-user", "password": "test-password"},
    )
    response = client.get(f"/api/nearby?{query}")
    assert response.status_code == 400
