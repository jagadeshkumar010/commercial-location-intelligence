"""
Commercial Location Intelligence & SME Feasibility Dashboard
Consolidated, deployment-oriented Streamlit application.

Research integrity:
- Synthetic mode is demonstration data, not observed market evidence.
- OSM mode uses mapped road nodes and POIs; demand, population and rent remain proxies.
- Replace proxies with verified local data before drawing investment conclusions.
"""

from __future__ import annotations

import math
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

try:
    import osmnx as ox
    OSMNX_AVAILABLE = True
except Exception:
    ox = None
    OSMNX_AVAILABLE = False


# Public Overpass instances are independent services. If one is unavailable,
# try another rather than failing the entire location analysis.
OVERPASS_ENDPOINTS = [
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.nchc.org.tw/api/interpreter",
]


def _osm_query_with_fallback(query_function):
    """
    Run an OSMnx query against several public Overpass instances.
    Returns the first successful result; raises a readable error if all fail.
    """
    if not OSMNX_AVAILABLE:
        raise RuntimeError("OSMnx is not installed. Add osmnx to requirements.txt.")

    ox.settings.timeout = 90
    ox.settings.use_cache = True
    errors = []

    for endpoint in OVERPASS_ENDPOINTS:
        try:
            # OSMnx reads this setting when it builds the Overpass request.
            ox.settings.overpass_url = endpoint
            result = query_function()
            return result
        except Exception as exc:
            errors.append(f"{endpoint}: {type(exc).__name__}: {exc}")

    details = "\\n".join(errors)
    raise RuntimeError(
        "All configured OpenStreetMap Overpass servers failed. "
        "This is usually a temporary public-server/network issue, not an "
        "invalid coordinate. Please retry later. Attempts:\\n" + details
    )

try:
    from statsmodels.tsa.arima.model import ARIMA
    STATSMODELS_AVAILABLE = True
except Exception:
    ARIMA = None
    STATSMODELS_AVAILABLE = False

try:
    import folium
    from streamlit_folium import st_folium
    FOLIUM_AVAILABLE = True
except Exception:
    folium = None
    st_folium = None
    FOLIUM_AVAILABLE = False

try:
    from geopy.geocoders import Nominatim
    GEOPY_AVAILABLE = True
except Exception:
    Nominatim = None
    GEOPY_AVAILABLE = False


# ---------------------------------------------------------------------
# Configuration and dissertation weights
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Commercial Location Intelligence | SME Feasibility",
    page_icon="📍",
    layout="wide",
)

AHP_WEIGHTS = {
    "Kirana / Daily Needs": {"w1": 0.34, "w2": 0.28, "w3": 0.38},
    "Quick-Service Restaurant (QSR)": {"w1": 0.36, "w2": 0.24, "w3": 0.40},
    "Pharmacy & Personal Care": {"w1": 0.38, "w2": 0.22, "w3": 0.40},
    "Specialty Apparel": {"w1": 0.48, "w2": 0.19, "w3": 0.33},
    "General SME Baseline": {"w1": 0.39, "w2": 0.24, "w3": 0.37},
}

RLI_WEIGHTS = {
    "healthcare": 0.30,
    "education": 0.25,
    "transit": 0.25,
    "green_space": 0.20,
}

MORPHOLOGIES = [
    "High-Density CBD",
    "Mixed-Use Residential",
    "Emerging Peri-Urban",
]

DEMAND_SCALE = {
    "Kirana / Daily Needs": 260,
    "Quick-Service Restaurant (QSR)": 340,
    "Pharmacy & Personal Care": 190,
    "Specialty Apparel": 150,
    "General SME Baseline": 240,
}


RETAIL_CATEGORIES = {
    "Kirana / Daily Needs": {
        "shop": ["convenience", "supermarket", "grocery", "general", "department_store"],
        "amenity": [], "weights": {"w1": 0.34, "w2": 0.28, "w3": 0.38},
        "description": "Daily essentials, groceries and household consumables.",
    },
    "Quick-Service Restaurant (QSR)": {
        "shop": [], "amenity": ["restaurant", "fast_food"],
        "weights": {"w1": 0.36, "w2": 0.24, "w3": 0.40},
        "description": "Fast meals, takeaway and high-frequency food service.",
    },
    "Pharmacy & Personal Care": {
        "shop": ["chemist", "medical_supply"], "amenity": ["pharmacy"],
        "weights": {"w1": 0.38, "w2": 0.22, "w3": 0.40},
        "description": "Medicines, health essentials and personal-care products.",
    },
    "Specialty Apparel": {
        "shop": ["clothes", "shoes", "fashion", "boutique"], "amenity": ["marketplace"],
        "weights": {"w1": 0.48, "w2": 0.19, "w3": 0.33},
        "description": "Clothing, footwear and fashion retail.",
    },
    "Cafe & Bakery": {
        "shop": ["bakery", "pastry"], "amenity": ["cafe", "ice_cream"],
        "weights": {"w1": 0.39, "w2": 0.24, "w3": 0.37},
        "description": "Coffee, bakery, snacks and neighbourhood food service.",
    },
    "Electronics & Mobile": {
        "shop": ["electronics", "computer", "mobile_phone", "hifi"], "amenity": [],
        "weights": {"w1": 0.39, "w2": 0.24, "w3": 0.37},
        "description": "Consumer electronics, mobile devices and accessories.",
    },
    "Salon & Beauty": {
        "shop": ["hairdresser", "beauty", "cosmetics"], "amenity": [],
        "weights": {"w1": 0.39, "w2": 0.24, "w3": 0.37},
        "description": "Hair, grooming, beauty and personal-care services.",
    },
    "Books & Stationery": {
        "shop": ["books", "stationery", "copyshop"], "amenity": ["library"],
        "weights": {"w1": 0.39, "w2": 0.24, "w3": 0.37},
        "description": "Books, school supplies, printing and office stationery.",
    },
}


# ---------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------

def minmax(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    lo = np.nanmin(arr)
    hi = np.nanmax(arr)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
        return np.full(arr.shape, 0.5, dtype=float)
    return np.nan_to_num((arr - lo) / (hi - lo), nan=0.5)


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized great-circle distance in metres."""
    radius = 6_371_000.0
    lat1 = np.radians(float(lat1))
    lon1 = np.radians(float(lon1))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def gaussian_accessibility(distances_m, sigma_m: float = 500.0) -> float:
    distances = np.asarray(distances_m, dtype=float)
    if distances.size == 0:
        return 0.0
    return float(np.sum(np.exp(-(distances ** 2) / (2 * sigma_m ** 2))))


def make_excel_bytes(frame: pd.DataFrame, risk_summary: pd.DataFrame) -> bytes:
    """Create an Excel workbook; defined before the UI uses it."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="Site Rankings")
        risk_summary.to_excel(writer, index=False, sheet_name="Risk Summary")
    return output.getvalue()


# ---------------------------------------------------------------------
# Data generation and OpenStreetMap retrieval
# ---------------------------------------------------------------------

def synthetic_candidates(
    n_nodes: int = 500,
    seed: int = 42,
    center_lat: float = 12.3051,
    center_lon: float = 76.6551,
) -> pd.DataFrame:
    """Generate reproducible demonstration records, not observed market data."""
    rng = np.random.default_rng(seed)
    tiers = rng.choice(MORPHOLOGIES, size=n_nodes, p=[0.28, 0.42, 0.30])
    records = []

    for i, tier in enumerate(tiers):
        if tier == "High-Density CBD":
            pop = rng.normal(18450, 3120)
            c250 = max(1, rng.normal(14.8, 4.6))
            c500 = max(3, rng.normal(46.2, 11.3))
            anchors = max(2, rng.normal(18.5, 5.2))
            transit = max(35, rng.normal(142, 68))
            demand = rng.normal(480, 95)
            rent = rng.normal(68000, 14000)
            spread = 0.015
        elif tier == "Mixed-Use Residential":
            pop = rng.normal(12840, 2490)
            c250 = max(0, rng.normal(6.4, 2.9))
            c500 = max(1, rng.normal(19.7, 6.8))
            anchors = max(1, rng.normal(9.2, 3.4))
            transit = max(60, rng.normal(285, 115))
            demand = rng.normal(390, 80)
            rent = rng.normal(36000, 8500)
            spread = 0.035
        else:
            pop = rng.normal(5620, 1780)
            c250 = max(0, rng.normal(2.1, 1.4))
            c500 = max(0, rng.normal(6.8, 3.5))
            anchors = max(0, rng.normal(3.4, 1.9))
            transit = max(150, rng.normal(640, 245))
            demand = rng.normal(195, 60)
            rent = rng.normal(18000, 5000)
            spread = 0.06

        anchor_distances = np.abs(rng.normal(transit, 180, size=8))
        access = gaussian_accessibility(anchor_distances)

        records.append({
            "node_id": f"NODE_{i + 1:03d}",
            "ward_morphology": tier,
            "lat": center_lat + rng.uniform(-spread, spread),
            "lon": center_lon + rng.uniform(-spread, spread),
            "pop_density": np.clip(pop, 1500, 30000),
            "competitors_250m": c250,
            "competitors_500m": c500,
            "anchors_500m": anchors,
            "transit_dist_m": transit,
            "accessibility_score": access,
            "pred_daily_demand": np.clip(demand, 50, 900),
            "monthly_rent_inr": np.clip(rent, 8000, 150000),
            "data_source": "Synthetic demonstration data",
        })

    return pd.DataFrame(records)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_osm_candidates(place: str, n_nodes: int = 350) -> pd.DataFrame:
    """
    Sample walk-network nodes and count nearby mapped POIs.
    Population, rent and demand are modeled proxies, not OSM observations.
    """
    if not OSMNX_AVAILABLE:
        raise RuntimeError("OSMnx is not installed.")

    ox.settings.timeout = 180
    ox.settings.use_cache = True

    graph = ox.graph_from_place(place, network_type="walk", simplify=True)
    nodes = ox.graph_to_gdfs(graph, edges=False).reset_index()
    nodes = nodes.dropna(subset=["y", "x"])

    if nodes.empty:
        raise RuntimeError("No walk-network nodes were returned.")

    nodes = nodes.sample(min(n_nodes, len(nodes)), random_state=42).reset_index(drop=True)
    nodes = nodes.rename(columns={"y": "lat", "x": "lon"})
    nodes["node_id"] = [f"OSM_{i + 1:03d}" for i in range(len(nodes))]

    tags = {
        "shop": True,
        "amenity": [
            "restaurant", "cafe", "pharmacy", "school", "university",
            "hospital", "clinic", "bank", "bus_station", "library",
        ],
        "leisure": ["park", "garden"],
        "public_transport": True,
    }

    pois = _osm_query_with_fallback(
        lambda: ox.features_from_place(place, tags=tags)
    ).reset_index()

    if pois.empty:
        raise RuntimeError("OSM returned no POIs for this place.")

    pois = pois[pois.geometry.notna()].copy()
    points = pois.geometry.representative_point()
    pois["poi_lat"] = points.y
    pois["poi_lon"] = points.x

    shop_mask = pois.get(
        "shop", pd.Series(index=pois.index, dtype=object)
    ).notna()

    amenity = pois.get(
        "amenity", pd.Series(index=pois.index, dtype=object)
    ).fillna("")

    leisure = pois.get(
        "leisure", pd.Series(index=pois.index, dtype=object)
    ).fillna("")

    public_transport = pois.get(
        "public_transport", pd.Series(index=pois.index, dtype=object)
    )

    transit_mask = amenity.eq("bus_station") | public_transport.notna()
    anchor_mask = (
        amenity.isin(["school", "university", "hospital", "clinic", "bank", "library"])
        | leisure.isin(["park", "garden"])
    )

    rng = np.random.default_rng(42)
    records = []

    for _, node in nodes.iterrows():
        distances = haversine_m(
            node.lat, node.lon, pois.poi_lat.to_numpy(), pois.poi_lon.to_numpy()
        )
        shop_values = shop_mask.to_numpy()
        anchor_values = anchor_mask.to_numpy()
        transit_values = transit_mask.to_numpy()

        transit_distances = distances[transit_values]
        anchor_distances = distances[anchor_values]

        nearest_transit = (
            float(np.min(transit_distances))
            if len(transit_distances) else 1000.0
        )

        nearby_anchors = anchor_distances[anchor_distances <= 2000]
        access = gaussian_accessibility(nearby_anchors, sigma_m=500)

        # These are transparent modeled proxies, not census or transaction records.
        pop_proxy = float(np.clip(
            5000 + 9000 * access / max(1, len(anchor_distances))
            + rng.normal(0, 700),
            1500, 30000,
        ))

        records.append({
            "node_id": node.node_id,
            "ward_morphology": "OSM street-network sample",
            "lat": float(node.lat),
            "lon": float(node.lon),
            "pop_density": pop_proxy,
            "competitors_250m": int(np.sum(shop_values & (distances <= 250))),
            "competitors_500m": int(np.sum(shop_values & (distances <= 500))),
            "anchors_500m": int(np.sum(anchor_values & (distances <= 500))),
            "transit_dist_m": nearest_transit,
            "accessibility_score": access,
            "pred_daily_demand": float(np.clip(
                pop_proxy * 0.018 /
                (1 + np.sum(shop_values & (distances <= 500)) * 0.025),
                40, 800,
            )),
            "monthly_rent_inr": float(np.clip(
                18000 + pop_proxy * 1.6, 12000, 100000
            )),
            "data_source": (
                "OpenStreetMap POIs + modeled population/rent/demand proxies"
            ),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------
# Analytical methods
# ---------------------------------------------------------------------

def run_clustering(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    out = df.copy()
    features = out[
        ["pred_daily_demand", "competitors_500m", "accessibility_score"]
    ].fillna(0)

    scaled = MinMaxScaler().fit_transform(features)
    k = min(max(2, n_clusters), len(out))
    labels = KMeans(
        n_clusters=k, random_state=42, n_init=10
    ).fit_predict(scaled)

    out["kmeans_cluster"] = labels

    profile = out.assign(_cluster=labels).groupby("_cluster").agg(
        demand=("pred_daily_demand", "mean"),
        rivals=("competitors_500m", "mean"),
    )

    remaining = list(profile.index)
    names = {}

    if remaining:
        white = max(
            remaining,
            key=lambda c: profile.loc[c, "demand"] - 4 * profile.loc[c, "rivals"],
        )
        names[white] = "High-Potential White Space"
        remaining.remove(white)

    if remaining:
        saturated = max(remaining, key=lambda c: profile.loc[c, "rivals"])
        names[saturated] = "Hyper-Saturated Corridor"
        remaining.remove(saturated)

    if remaining:
        low = min(remaining, key=lambda c: profile.loc[c, "demand"])
        names[low] = "Low-Density Peripheral Zone"
        remaining.remove(low)

    for cluster_id in remaining:
        names[cluster_id] = "Balanced Growth Corridor"

    out["market_archetype"] = [names[x] for x in labels]

    min_samples = min(4, max(2, len(out) // 10))
    out["dbscan_cluster"] = DBSCAN(
        eps=0.25, min_samples=min_samples
    ).fit_predict(scaled)

    return out


def compute_svi(
    df: pd.DataFrame,
    weights: dict,
    rent_shock_pct: float = 0,
    demand_shock_pct: float = 0,
    extra_competitors_250m: int = 0,
) -> pd.DataFrame:
    """
    Dissertation SVI structure:
    weighted demand + weighted Gaussian accessibility - weighted competition.
    Scores are normalized to 0-100 within the current evaluated candidate set.
    """
    out = df.copy()

    adjusted_demand = (
        out["pred_daily_demand"] * (1 + demand_shock_pct / 100.0)
    )
    adjusted_competition = (
        out["competitors_500m"] + extra_competitors_250m * 2.5
    )
    rent_penalty = max(0.0, rent_shock_pct / 100.0) * 0.22

    demand_norm = minmax(adjusted_demand)
    competition_norm = minmax(adjusted_competition)
    accessibility_norm = minmax(out["accessibility_score"])

    raw_svi = (
        weights["w1"] * demand_norm
        - weights["w2"] * competition_norm
        + weights["w3"] * accessibility_norm
        - rent_penalty
    )

    out["svi_score"] = np.round(
        np.clip(minmax(raw_svi) * 100, 0, 100), 1
    )

    out["risk_tier"] = pd.cut(
        out["svi_score"],
        bins=[-0.1, 34.9, 54.9, 74.9, 100.1],
        labels=[
            "Tier 4: Non-Viable",
            "Tier 3: Marginal",
            "Tier 2: Moderate",
            "Tier 1: High Viability",
        ],
    )

    return out


def compute_rli(df: pd.DataFrame) -> pd.DataFrame:
    """Dual-use residential liveability proxy index."""
    out = df.copy()

    healthcare = minmax(
        out["anchors_500m"] * 0.4 + out["accessibility_score"] * 0.6
    )
    education = minmax(
        out["pop_density"] * 0.5 + out["anchors_500m"] * 0.5
    )
    transit = minmax(out["accessibility_score"])
    green_space = minmax(1 / (1 + out["competitors_250m"] / 10))

    raw_rli = (
        RLI_WEIGHTS["healthcare"] * healthcare
        + RLI_WEIGHTS["education"] * education
        + RLI_WEIGHTS["transit"] * transit
        + RLI_WEIGHTS["green_space"] * green_space
    )

    out["rli_score"] = np.round(minmax(raw_rli) * 100, 1)
    return out


def forecast_demo(category: str, seed: int = 42):
    """
    Demonstration forecasting workflow.
    Replace the generated series with actual daily POS sales for research validation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=240, freq="D")
    scale = DEMAND_SCALE.get(category, 240)
    weekdays = dates.dayofweek.to_numpy()
    weekly = np.where(weekdays >= 5, 1.2, 1.0)
    seasonal = 1 + 0.10 * np.sin(
        2 * np.pi * np.arange(len(dates)) / 90
    )

    actual = scale * weekly * seasonal + rng.normal(0, 18, len(dates))
    frame = pd.DataFrame({"date": dates, "actual": np.maximum(actual, 1)})

    frame["lag1"] = frame["actual"].shift(1)
    frame["lag7"] = frame["actual"].shift(7)
    frame["rolling7"] = frame["actual"].shift(1).rolling(7).mean()
    frame["dow"] = frame["date"].dt.dayofweek
    frame = frame.dropna().reset_index(drop=True)

    features = ["lag1", "lag7", "rolling7", "dow"]
    split = int(len(frame) * 0.8)
    train = frame.iloc[:split]
    test = frame.iloc[split:]

    model = XGBRegressor(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=2,
    )
    model.fit(train[features], train["actual"])
    prediction = model.predict(test[features])

    result = pd.DataFrame({
        "Date": test["date"].to_numpy(),
        "Actual Demand (Demo)": test["actual"].to_numpy(),
        "XGBoost Forecast": prediction,
    })

    metrics = {
        "MAE": mean_absolute_error(test["actual"], prediction),
        "RMSE": math.sqrt(mean_squared_error(test["actual"], prediction)),
        "MAPE (%)": np.mean(
            np.abs(
                (test["actual"].to_numpy() - prediction)
                / np.maximum(test["actual"].to_numpy(), 1)
            )
        ) * 100,
        "R2": r2_score(test["actual"], prediction),
    }

    if STATSMODELS_AVAILABLE and len(train) >= 40:
        try:
            arima_model = ARIMA(
                train["actual"], order=(2, 1, 2)
            ).fit()
            arima_prediction = np.asarray(
                arima_model.forecast(steps=len(test))
            )
            result["ARIMA Forecast"] = arima_prediction
            metrics["ARIMA MAE"] = mean_absolute_error(
                test["actual"], arima_prediction
            )
            metrics["ARIMA RMSE"] = math.sqrt(
                mean_squared_error(test["actual"], arima_prediction)
            )
            metrics["ARIMA MAPE (%)"] = np.mean(
                np.abs(
                    (test["actual"].to_numpy() - arima_prediction)
                    / np.maximum(test["actual"].to_numpy(), 1)
                )
            ) * 100
        except Exception:
            pass

    return result, metrics


def monte_carlo(
    df: pd.DataFrame,
    weights: dict,
    iterations: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for iteration in range(iterations):
        rent_shock = rng.normal(25, 4)
        demand_shock = rng.normal(-15, 3)
        additional_rivals = int(np.clip(rng.poisson(2), 0, 5))

        stressed = compute_svi(
            df,
            weights,
            rent_shock_pct=rent_shock,
            demand_shock_pct=demand_shock,
            extra_competitors_250m=additional_rivals,
        )

        rows.append({
            "iteration": iteration + 1,
            "rent_shock_pct": rent_shock,
            "demand_shock_pct": demand_shock,
            "additional_competitors": additional_rivals,
            "viable_nodes_pct": (
                stressed["svi_score"].ge(55).mean() * 100
            ),
        })

    return pd.DataFrame(rows)


def greedy_route(df: pd.DataFrame, depot_lat: float, depot_lon: float):
    """Nearest-neighbour straight-line route baseline, not a full road CVRP."""
    remaining = df.copy().reset_index(drop=True)
    route_rows = []
    current_lat = depot_lat
    current_lon = depot_lon
    total_distance = 0.0

    while len(remaining) > 0:
        distances = haversine_m(
            current_lat, current_lon,
            remaining["lat"].to_numpy(),
            remaining["lon"].to_numpy(),
        )
        chosen_index = int(np.argmin(distances))
        chosen = remaining.iloc[chosen_index]
        total_distance += float(distances[chosen_index])
        route_rows.append(chosen.to_dict())
        current_lat = float(chosen["lat"])
        current_lon = float(chosen["lon"])
        remaining = remaining.drop(index=chosen_index).reset_index(drop=True)

    return pd.DataFrame(route_rows), total_distance



# ---------------------------------------------------------------------
# Location selection and retail recommendation engine
# ---------------------------------------------------------------------

def geocode_location(query: str):
    if not GEOPY_AVAILABLE:
        raise RuntimeError("geopy is not installed.")
    geocoder = Nominatim(user_agent="commercial_location_intelligence_app")
    result = geocoder.geocode(query, timeout=20)
    if result is None:
        raise ValueError("Location not found. Try a more specific address or locality.")
    return float(result.latitude), float(result.longitude), str(result.address)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_selected_location_pois(lat: float, lon: float, radius_m: int):
    if not OSMNX_AVAILABLE:
        raise RuntimeError("OSMnx is not installed.")
    tags = {
        "shop": True,
        "amenity": True,
        "building": ["residential", "apartments", "house", "commercial", "retail"],
        "leisure": ["park", "garden", "playground"],
        "public_transport": True,
        "highway": ["bus_stop"],
    }
    def _query_selected_point():
        try:
            return ox.features_from_point(
                (lat, lon), tags=tags, dist=radius_m
            )
        except AttributeError:
            # Compatibility with older OSMnx releases.
            return ox.geometries_from_point(
                (lat, lon), tags=tags, dist=radius_m
            )

    gdf = _osm_query_with_fallback(_query_selected_point)
    if gdf is None or gdf.empty:
        return pd.DataFrame(columns=[
            "lat", "lon", "distance_m", "shop", "amenity", "building",
            "leisure", "public_transport", "highway", "name"
        ])
    gdf = gdf[gdf.geometry.notna()].copy()
    points = gdf.geometry.representative_point()
    gdf["lat"] = points.y
    gdf["lon"] = points.x
    gdf["distance_m"] = haversine_m(
        lat, lon, gdf["lat"].to_numpy(), gdf["lon"].to_numpy()
    )
    keep = ["lat", "lon", "distance_m"]
    for col in ["shop", "amenity", "building", "leisure",
                "public_transport", "highway", "name"]:
        if col not in gdf.columns:
            gdf[col] = ""
        gdf[col] = gdf[col].fillna("").astype(str)
        keep.append(col)
    return pd.DataFrame(gdf[keep]).reset_index(drop=True)


def analyse_retail_categories(pois: pd.DataFrame) -> pd.DataFrame:
    if pois.empty:
        raise ValueError("No OpenStreetMap features found in this catchment.")

    residential = int(pois["building"].isin(
        ["residential", "apartments", "house"]
    ).sum())
    commercial = int(pois["building"].isin(["commercial", "retail"]).sum())
    schools = int(pois["amenity"].isin(
        ["school", "college", "university"]
    ).sum())
    health = int(pois["amenity"].isin(
        ["hospital", "clinic", "doctors", "pharmacy"]
    ).sum())
    banks = int(pois["amenity"].isin(["bank", "atm"]).sum())
    transit = int((
        pois["public_transport"].ne("")
        | pois["highway"].eq("bus_stop")
        | pois["amenity"].eq("bus_station")
    ).sum())

    residential_score = float(np.clip(22 * np.log1p(residential), 0, 100))
    anchor_count = schools + health + banks
    anchor_score = float(np.clip(18 * np.log1p(anchor_count), 0, 100))
    transit_score = float(np.clip(28 * np.log1p(transit), 0, 100))
    access_score = float(np.clip(
        0.55 * anchor_score + 0.45 * transit_score, 0, 100
    ))

    rows = []
    for category, cfg in RETAIL_CATEGORIES.items():
        direct = (
            pois["shop"].isin(cfg["shop"])
            | pois["amenity"].isin(cfg["amenity"])
        )
        competitor_count = int(direct.sum())
        competition_opportunity = float(
            100 * np.exp(-competitor_count / 4.0)
        )

        if category in ["Kirana / Daily Needs", "Pharmacy & Personal Care"]:
            demand_score = 0.72 * residential_score + 0.28 * anchor_score
        elif category in ["Quick-Service Restaurant (QSR)", "Cafe & Bakery"]:
            demand_score = 0.62 * residential_score + 0.38 * access_score
        elif category == "Specialty Apparel":
            demand_score = 0.45 * residential_score + 0.35 * min(100, commercial * 8) + 0.20 * access_score
        elif category == "Books & Stationery":
            demand_score = 0.45 * residential_score + 0.55 * min(100, schools * 18)
        elif category == "Salon & Beauty":
            demand_score = 0.72 * residential_score + 0.28 * min(100, commercial * 8)
        else:
            demand_score = 0.55 * residential_score + 0.45 * min(100, commercial * 8)

        demand_score = float(np.clip(demand_score, 0, 100))
        w = cfg["weights"]
        score = (
            w["w1"] * demand_score
            + w["w2"] * competition_opportunity
            + w["w3"] * access_score
        ) / (w["w1"] + w["w2"] + w["w3"])

        rows.append({
            "Retail business": category,
            "Opportunity score": round(float(np.clip(score, 0, 100)), 1),
            "Mapped direct competitors": competitor_count,
            "Demand proxy score": round(demand_score, 1),
            "Accessibility score": round(access_score, 1),
            "Competition opportunity score": round(competition_opportunity, 1),
            "Description": cfg["description"],
        })

    return pd.DataFrame(rows).sort_values(
        "Opportunity score", ascending=False
    ).reset_index(drop=True)


def build_location_map(lat: float, lon: float, radius_m: int,
                       pois: pd.DataFrame | None = None):
    m = folium.Map(location=[lat, lon], zoom_start=15, control_scale=True)
    folium.Marker(
        [lat, lon], tooltip="Selected business location",
        icon=folium.Icon(color="red", icon="map-marker")
    ).add_to(m)
    folium.Circle(
        [lat, lon], radius=radius_m, color="#2563eb",
        fill=True, fill_opacity=0.08,
        tooltip=f"{radius_m} metre catchment"
    ).add_to(m)
    if pois is not None and not pois.empty:
        for _, row in pois.nsmallest(250, "distance_m").iterrows():
            label = (
                row.get("name", "") or row.get("shop", "")
                or row.get("amenity", "") or row.get("building", "")
                or "Mapped feature"
            )
            folium.CircleMarker(
                [float(row["lat"]), float(row["lon"])],
                radius=3, color="#2563eb", fill=True,
                fill_opacity=0.65,
                tooltip=f"{label} · {row['distance_m']:.0f} m"
            ).add_to(m)
    return m


# ---------------------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------------------

st.title("📍 Commercial Location Intelligence & SME Feasibility")
st.caption(
    "Dissertation-faithful analytical framework with enhanced interactive dashboard"
)

with st.sidebar:
    st.header("Study configuration")

    data_mode = st.radio(
        "Data mode",
        ["Synthetic demonstration", "Live OpenStreetMap"],
    )

    place = st.text_input(
        "Place for OpenStreetMap search",
        "Mysuru, Karnataka, India",
    )

    candidate_count = st.slider(
        "Candidate locations",
        min_value=100,
        max_value=800,
        value=500,
        step=50,
    )

    retail_format = st.selectbox(
        "Retail format / AHP profile",
        list(AHP_WEIGHTS.keys()),
    )

    st.divider()
    st.subheader("Deterministic scenario")

    rent_shock = st.slider(
        "Rent increase (%)", 0, 60, 0, 5
    )
    demand_shock = st.slider(
        "Demand change (%)", -50, 30, 0, 5
    )
    additional_competitors = st.slider(
        "Additional competitors within 250m", 0, 8, 0
    )

    weights = AHP_WEIGHTS[retail_format]
    st.caption(
        f"AHP weights — Demand: {weights['w1']:.2f}; "
        f"Competition: {weights['w2']:.2f}; "
        f"Accessibility: {weights['w3']:.2f}"
    )


# Select base data
if data_mode == "Live OpenStreetMap":
    if not OSMNX_AVAILABLE:
        st.error(
            "OSMnx is unavailable. Check requirements.txt and reboot the app."
        )
        base_df = synthetic_candidates(candidate_count)
        st.warning("Synthetic demonstration data is being displayed.")
    else:
        try:
            with st.spinner(
                f"Retrieving OpenStreetMap data for {place}..."
            ):
                base_df = fetch_osm_candidates(place, candidate_count)
            st.success(
                f"Retrieved {len(base_df)} candidate street nodes."
            )
        except Exception as error:
            st.error(f"OpenStreetMap retrieval failed: {error}")
            st.warning(
                "Using synthetic demonstration data as a fallback."
            )
            base_df = synthetic_candidates(candidate_count)
else:
    base_df = synthetic_candidates(candidate_count)


# Optional CSV override
with st.expander("Upload your own candidate-site CSV (optional)"):
    st.markdown(
        "Required columns: `node_id, lat, lon, competitors_250m, "
        "competitors_500m, anchors_500m, transit_dist_m, "
        "accessibility_score, pred_daily_demand, monthly_rent_inr`."
    )
    csv_file = st.file_uploader(
        "Upload candidate-site CSV", type=["csv"]
    )

    if csv_file is not None:
        try:
            uploaded_df = pd.read_csv(csv_file)
            required_columns = [
                "node_id", "lat", "lon", "competitors_250m",
                "competitors_500m", "anchors_500m", "transit_dist_m",
                "accessibility_score", "pred_daily_demand",
                "monthly_rent_inr",
            ]
            missing_columns = [
                column for column in required_columns
                if column not in uploaded_df.columns
            ]

            if missing_columns:
                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )
            else:
                if "pop_density" not in uploaded_df.columns:
                    uploaded_df["pop_density"] = 8000
                if "ward_morphology" not in uploaded_df.columns:
                    uploaded_df["ward_morphology"] = "Uploaded data"
                uploaded_df["data_source"] = "User-uploaded CSV"
                base_df = uploaded_df.copy()
                st.success(
                    f"Loaded {len(base_df)} uploaded candidate records."
                )
        except Exception as error:
            st.error(f"CSV could not be read: {error}")


# Validate minimum rows and required numeric fields
if len(base_df) < 2:
    st.error("At least two valid candidate-site records are required.")
    st.stop()

numeric_columns = [
    "lat", "lon", "pop_density", "competitors_250m",
    "competitors_500m", "anchors_500m", "transit_dist_m",
    "accessibility_score", "pred_daily_demand", "monthly_rent_inr",
]

for column in numeric_columns:
    base_df[column] = pd.to_numeric(base_df[column], errors="coerce")

base_df = base_df.dropna(subset=[
    "lat", "lon", "competitors_500m",
    "accessibility_score", "pred_daily_demand",
]).copy()

if len(base_df) < 2:
    st.error("Not enough valid records after removing incomplete rows.")
    st.stop()

source_description = str(base_df["data_source"].iloc[0])

st.info(
    f"**Data provenance:** {source_description}. "
    "Population, rent and demand are modeled proxies unless verified data "
    "has been uploaded."
)

# Run analysis
clustered_df = run_clustering(base_df)
scored_df = compute_svi(
    clustered_df,
    weights,
    rent_shock_pct=rent_shock,
    demand_shock_pct=demand_shock,
    extra_competitors_250m=additional_competitors,
)
scored_df = compute_rli(scored_df)

ranked_df = scored_df.sort_values(
    "svi_score", ascending=False
).reset_index(drop=True)

# ---------------------------------------------------------------------
# Main-page location intelligence: OpenStreetMap + business selection + SVI
# ---------------------------------------------------------------------
st.divider()
st.header("🌍 Select a business location and assess its viability")
st.write(
    "The OpenStreetMap view is the starting point of this dashboard. "
    "Choose a business category, enter coordinates or double-click the map, "
    "then calculate a category-specific Site Viability Index (SVI)."
)

if "home_map_lat" not in st.session_state:
    st.session_state.home_map_lat = float(base_df["lat"].median())
if "home_map_lon" not in st.session_state:
    st.session_state.home_map_lon = float(base_df["lon"].median())
if "home_map_label" not in st.session_state:
    st.session_state.home_map_label = "Initial map centre from study data"

home_left, home_right = st.columns([1.65, 1])
with home_right:
    selected_business = st.selectbox(
        "Select type of business",
        list(RETAIL_CATEGORIES.keys()),
        key="home_business_category",
    )
    st.caption(RETAIL_CATEGORIES[selected_business]["description"])

    location_method = st.radio(
        "Choose how to set the proposed location",
        ["Double-click on map", "Enter coordinates"],
        key="home_location_method",
    )

    if location_method == "Enter coordinates":
        home_lat = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=float(st.session_state.home_map_lat),
            format="%.6f",
            key="home_lat_input",
        )
        home_lon = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=float(st.session_state.home_map_lon),
            format="%.6f",
            key="home_lon_input",
        )
        if st.button("Set selected coordinates", key="home_set_coordinates"):
            st.session_state.home_map_lat = float(home_lat)
            st.session_state.home_map_lon = float(home_lon)
            st.session_state.home_map_label = "Manually entered coordinates"
            st.rerun()

    home_radius = st.select_slider(
        "Catchment radius",
        options=[250, 500, 750, 1000, 1500, 2000],
        value=500,
        format_func=lambda value: f"{value:,} m",
        key="home_analysis_radius",
    )

    st.write(
        f"**Selected coordinates:** "
        f"{st.session_state.home_map_lat:.6f}, "
        f"{st.session_state.home_map_lon:.6f}"
    )
    st.caption(st.session_state.home_map_label)

with home_left:
    if FOLIUM_AVAILABLE:
        home_map = folium.Map(
            location=[
                st.session_state.home_map_lat,
                st.session_state.home_map_lon,
            ],
            zoom_start=14,
            tiles="OpenStreetMap",
            doubleClickZoom=False,
            control_scale=True,
        )
        folium.Marker(
            [
                st.session_state.home_map_lat,
                st.session_state.home_map_lon,
            ],
            tooltip="Proposed business location",
            icon=folium.Icon(color="red", icon="商", prefix="fa"),
        ).add_to(home_map)
        folium.Circle(
            [
                st.session_state.home_map_lat,
                st.session_state.home_map_lon,
            ],
            radius=int(home_radius),
            color="blue",
            fill=True,
            fill_opacity=0.08,
            tooltip=f"{home_radius} metre analysis catchment",
        ).add_to(home_map)
        home_map_event = st_folium(
            home_map,
            height=540,
            width=None,
            key="home_openstreetmap",
            returned_objects=["last_clicked"],
        )
        if home_map_event and home_map_event.get("last_clicked"):
            clicked = home_map_event["last_clicked"]
            new_lat = float(clicked["lat"])
            new_lon = float(clicked["lng"])
            if (
                abs(new_lat - st.session_state.home_map_lat) > 0.000001
                or abs(new_lon - st.session_state.home_map_lon) > 0.000001
            ):
                st.session_state.home_map_lat = new_lat
                st.session_state.home_map_lon = new_lon
                st.session_state.home_map_label = "Selected directly on OpenStreetMap"
                st.rerun()
    else:
        st.error(
            "The interactive map needs folium and streamlit-folium. "
            "Install them from requirements.txt and reboot the app."
        )

if st.button(
    "Analyse selected business location and calculate SVI",
    type="primary",
    key="home_run_location_svi",
):
    chosen_lat = float(st.session_state.home_map_lat)
    chosen_lon = float(st.session_state.home_map_lon)
    category_weights = RETAIL_CATEGORIES[selected_business]["weights"]

    # Calculate category-specific SVI for the candidate-site dataset, then
    # identify the candidate nearest to the point selected on the map.
    category_scored = compute_svi(
        run_clustering(base_df),
        category_weights,
        rent_shock_pct=rent_shock,
        demand_shock_pct=demand_shock,
        extra_competitors_250m=additional_competitors,
    )
    distance_km = np.sqrt(
        ((category_scored["lat"] - chosen_lat) * 111.0) ** 2
        + (
            (category_scored["lon"] - chosen_lon)
            * 111.0
            * math.cos(math.radians(chosen_lat))
        ) ** 2
    )
    nearest_index = distance_km.idxmin()
    nearest_candidate = category_scored.loc[nearest_index].copy()
    st.session_state.home_selected_svi = float(nearest_candidate["svi_score"])
    st.session_state.home_selected_risk = str(nearest_candidate["risk_tier"])
    st.session_state.home_nearest_distance = float(distance_km.loc[nearest_index])
    st.session_state.home_selected_category = selected_business
    st.session_state.home_selected_candidate = nearest_candidate.to_dict()

    if OSMNX_AVAILABLE:
        try:
            with st.spinner("Checking OpenStreetMap features in the selected catchment..."):
                home_pois = fetch_selected_location_pois(
                    chosen_lat, chosen_lon, int(home_radius)
                )
            st.session_state.home_selected_poi_count = int(len(home_pois))
            if not home_pois.empty:
                home_recommendations = analyse_retail_categories(home_pois)
                selected_rows = home_recommendations.loc[
                    home_recommendations["Retail business"] == selected_business
                ]
                st.session_state.home_category_opportunity = (
                    float(selected_rows.iloc[0]["Opportunity score"])
                    if not selected_rows.empty else None
                )
            else:
                st.session_state.home_category_opportunity = None
        except Exception as map_error:
            st.session_state.home_osm_error = str(map_error)
            st.session_state.home_selected_poi_count = None
    else:
        st.session_state.home_selected_poi_count = None
        st.session_state.home_category_opportunity = None

if "home_selected_svi" in st.session_state:
    st.subheader("Selected location assessment")
    m1, m2, m3 = st.columns(3)
    m1.metric("Category-specific SVI", f"{st.session_state.home_selected_svi:.1f}/100")
    m2.metric("SVI risk / viability tier", st.session_state.home_selected_risk)
    m3.metric(
        "Nearest candidate distance",
        f"{st.session_state.home_nearest_distance:.2f} km",
    )
    st.caption(
        f"Business category assessed: {st.session_state.home_selected_category}. "
        "SVI is calculated from the nearest candidate in the study dataset; "
        "it is not a direct measurement of the exact map point."
    )
    if st.session_state.get("home_selected_poi_count") is not None:
        st.metric(
            "OpenStreetMap mapped features in catchment",
            f"{st.session_state.home_selected_poi_count:,}",
        )
    if st.session_state.get("home_category_opportunity") is not None:
        st.metric(
            f"{st.session_state.home_selected_category} OSM opportunity score",
            f"{st.session_state.home_category_opportunity:.1f}/100",
        )
    if st.session_state.get("home_osm_error"):
        st.warning(
            "SVI was calculated from the study candidate dataset, but the "
            "OpenStreetMap POI query is temporarily unavailable. "
            "The SVI shown above is still calculated from the study candidate "
            "dataset; live mapped-feature counts and OSM-based category "
            "recommendations could not be refreshed. "
            + st.session_state.home_osm_error
        )

top_site = ranked_df.iloc[0]

# KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Candidate sites", f"{len(ranked_df):,}")
k2.metric("Average SVI", f"{ranked_df['svi_score'].mean():.1f}/100")
k3.metric(
    "High viability sites",
    int(ranked_df["svi_score"].ge(75).sum()),
)
k4.metric(
    "White-space candidates",
    int(
        ranked_df["market_archetype"]
        .eq("High-Potential White Space").sum()
    ),
)

st.success(
    f"Top-ranked candidate: {top_site['node_id']} | "
    f"SVI {top_site['svi_score']:.1f} | "
    f"{top_site['risk_tier']} | "
    f"{top_site['market_archetype']}"
)


# ---------------------------------------------------------------------
# Dashboard tabs
# ---------------------------------------------------------------------

tabs = st.tabs([
    "Executive Overview",
    "Spatial Map & Clusters",
    "SVI Rankings & Stress Test",
    "XGBoost Demand Forecast",
    "Dual-Use Liveability & VRP",
    "Reports & Downloads",
    "Select Location & Retail Recommendation",
])


# 1. Executive overview
with tabs[0]:
    st.subheader("Site viability distribution")

    left, right = st.columns([1.4, 1])

    with left:
        fig = px.histogram(
            ranked_df,
            x="svi_score",
            color="risk_tier",
            nbins=25,
            title="SVI distribution by risk tier",
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        risk_summary = (
            ranked_df["risk_tier"]
            .value_counts()
            .rename_axis("Risk tier")
            .reset_index(name="Sites")
        )
        st.subheader("Risk-tier summary")
        st.dataframe(
            risk_summary,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Top five candidate locations")
        st.dataframe(
            ranked_df[
                ["node_id", "svi_score", "risk_tier", "market_archetype"]
            ].head(5),
            use_container_width=True,
            hide_index=True,
        )


# 2. Spatial map and clusters
with tabs[1]:
    st.subheader("Candidate Nodes by Market Archetype & SVI Score")

    map_df = ranked_df.copy()

    # px.scatter_map is the current Plotly map API.
    # Requires Plotly >= 5.24 as specified in requirements.txt.
    fig_map = px.scatter_map(
        map_df,
        lat="lat",
        lon="lon",
        color="svi_score",
        size="svi_score",
        hover_name="node_id",
        hover_data=[
            "ward_morphology",
            "svi_score",
            "competitors_500m",
            "pred_daily_demand",
            "risk_tier",
            "market_archetype",
        ],
        color_continuous_scale="RdYlGn",
        map_style="open-street-map",
        zoom=10,
        height=620,
    )

    fig_map.update_layout(
        margin={"l": 0, "r": 0, "t": 25, "b": 0}
    )

    st.plotly_chart(fig_map, use_container_width=True)

    st.caption(
        "Live mode maps sampled OSM street-network nodes. "
        "Synthetic mode maps demonstration coordinates."
    )

    archetype_summary = (
        ranked_df.groupby("market_archetype", as_index=False)
        .agg(
            sites=("node_id", "count"),
            mean_demand=("pred_daily_demand", "mean"),
            mean_competitors=("competitors_500m", "mean"),
            mean_svi=("svi_score", "mean"),
        )
    )

    st.subheader("Market archetype summary")
    st.dataframe(
        archetype_summary,
        use_container_width=True,
        hide_index=True,
    )


# 3. SVI ranking and deterministic stress test
with tabs[2]:
    st.subheader("Site Viability Index (SVI) leaderboard")

    st.markdown(
        "The scoring structure combines normalized demand, competitor "
        "intensity and Gaussian accessibility using the selected "
        "category-specific AHP weights."
    )

    st.dataframe(
        ranked_df[
            [
                "node_id", "ward_morphology",
                "pred_daily_demand", "competitors_250m",
                "competitors_500m", "accessibility_score",
                "monthly_rent_inr", "svi_score", "risk_tier",
            ]
        ],
        use_container_width=True,
        height=430,
        hide_index=True,
    )

    selected_node = st.selectbox(
        "Inspect a candidate site",
        ranked_df["node_id"].tolist(),
    )

    selected = ranked_df.loc[
        ranked_df["node_id"] == selected_node
    ].iloc[0]

    c1, c2, c3 = st.columns(3)
    c1.metric("SVI", f"{selected['svi_score']:.1f}/100")
    c2.metric(
        "Daily demand proxy",
        f"{selected['pred_daily_demand']:,.0f}",
    )
    c3.metric(
        "Monthly rent proxy",
        f"₹{selected['monthly_rent_inr']:,.0f}",
    )

    st.write(
        f"**Risk classification:** {selected['risk_tier']}. "
        "This is a screening score, not a guarantee of profitability."
    )

    st.subheader("Scenario assumptions")
    st.write(f"Rent shock: {rent_shock}%")
    st.write(f"Demand change: {demand_shock}%")
    st.write(f"Additional competitors: {additional_competitors}")

    st.subheader("Monte Carlo stress test")
    iterations = st.slider(
        "Simulation iterations",
        min_value=100,
        max_value=3000,
        value=1000,
        step=100,
        key="mc_iterations",
    )

    if st.button("Run Monte Carlo simulation", key="run_mc"):
        with st.spinner("Running scenario simulations..."):
            mc_df = monte_carlo(
                clustered_df,
                weights,
                iterations=iterations,
            )

        m1, m2 = st.columns(2)
        m1.metric(
            "Mean viable-site share",
            f"{mc_df['viable_nodes_pct'].mean():.1f}%",
        )
        m2.metric(
            "5th percentile viable-site share",
            f"{mc_df['viable_nodes_pct'].quantile(0.05):.1f}%",
        )

        fig_mc = px.histogram(
            mc_df,
            x="viable_nodes_pct",
            nbins=35,
            title="Viable-site share under simulated shocks",
        )
        st.plotly_chart(fig_mc, use_container_width=True)

        st.download_button(
            "Download Monte Carlo results",
            data=mc_df.to_csv(index=False).encode("utf-8"),
            file_name="monte_carlo_stress_test.csv",
            mime="text/csv",
        )


# 4. XGBoost and ARIMA demand forecast
with tabs[3]:
    st.subheader("XGBoost Demand Forecasting")

    st.warning(
        "The default forecast uses a synthetic demonstration series. "
        "Its accuracy metrics must not be represented as empirical results."
    )

    category = st.selectbox(
        "Forecast category",
        list(DEMAND_SCALE.keys()),
        key="forecast_category",
    )

    forecast_df, forecast_metrics = forecast_demo(category)

    metric_cols = st.columns(4)
    for col, metric_name in zip(
        metric_cols, ["MAE", "RMSE", "MAPE (%)", "R2"]
    ):
        metric_value = forecast_metrics[metric_name]
        col.metric(
            metric_name,
            f"{metric_value:.3f}"
            if metric_name == "R2"
            else f"{metric_value:.2f}",
        )

    fig_forecast = go.Figure()

    fig_forecast.add_trace(
        go.Scatter(
            x=forecast_df["Date"],
            y=forecast_df["Actual Demand (Demo)"],
            mode="lines",
            name="Actual (Demo)",
        )
    )

    fig_forecast.add_trace(
        go.Scatter(
            x=forecast_df["Date"],
            y=forecast_df["XGBoost Forecast"],
            mode="lines",
            name="XGBoost",
        )
    )

    if "ARIMA Forecast" in forecast_df.columns:
        fig_forecast.add_trace(
            go.Scatter(
                x=forecast_df["Date"],
                y=forecast_df["ARIMA Forecast"],
                mode="lines",
                name="ARIMA",
            )
        )

    fig_forecast.update_layout(
        title="Holdout-period demand comparison",
        xaxis_title="Date",
        yaxis_title="Daily demand units",
    )

    st.plotly_chart(fig_forecast, use_container_width=True)

    if "ARIMA MAE" in forecast_metrics:
        st.write({
            key: round(value, 3)
            for key, value in forecast_metrics.items()
            if key.startswith("ARIMA")
        })

    st.download_button(
        "Download forecast CSV",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name="demand_forecast.csv",
        mime="text/csv",
    )


# 5. Dual-use liveability and route baseline
with tabs[4]:
    st.subheader("Dual-Use Residential Liveability Index (RLI)")

    st.markdown(
        "RLI re-weights the spatial framework around healthcare, "
        "education, transit and green-space accessibility."
    )

    rli_df = ranked_df.sort_values(
        "rli_score", ascending=False
    )

    st.dataframe(
        rli_df[
            [
                "node_id", "ward_morphology", "anchors_500m",
                "transit_dist_m", "rli_score", "svi_score",
            ]
        ].head(50),
        use_container_width=True,
        hide_index=True,
    )

    fig_rli = px.scatter(
        ranked_df,
        x="svi_score",
        y="rli_score",
        color="market_archetype",
        hover_name="node_id",
        title="Commercial viability versus residential liveability",
    )
    st.plotly_chart(fig_rli, use_container_width=True)

    st.divider()
    st.subheader("Micro-logistics route demonstration")

    st.warning(
        "This is a nearest-neighbour straight-line route baseline. "
        "It is not a road-network CVRP solver and does not enforce "
        "vehicle capacity or time windows."
    )

    max_stops = min(40, len(ranked_df))
    default_stops = min(15, max_stops)

    number_of_stops = st.slider(
        "High-ranked replenishment stops",
        min_value=2,
        max_value=max_stops,
        value=max(2, default_stops),
    )

    stops_df = ranked_df.head(number_of_stops)
    depot_lat = float(stops_df["lat"].mean())
    depot_lon = float(stops_df["lon"].mean())

    route_df, route_distance = greedy_route(
        stops_df, depot_lat, depot_lon
    )

    st.metric(
        "Greedy route distance (straight-line estimate)",
        f"{route_distance / 1000:.2f} km",
    )

    st.dataframe(
        route_df[
            [
                "node_id", "lat", "lon",
                "pred_daily_demand", "svi_score",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


# 6. Downloads
with tabs[5]:
    st.subheader("Download research outputs")

    risk_summary = (
        ranked_df.groupby("risk_tier", observed=False)
        .size()
        .reset_index(name="Number of Sites")
    )

    st.download_button(
        "Download complete site rankings (CSV)",
        data=ranked_df.to_csv(index=False).encode("utf-8"),
        file_name="site_viability_rankings.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download complete site rankings (Excel)",
        data=make_excel_bytes(ranked_df, risk_summary),
        file_name="site_viability_rankings.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Current data preview")
    st.dataframe(
        ranked_df.head(25),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------------------
# Research limitations and provenance
# ---------------------------------------------------------------------

st.divider()
st.caption(
    "Research-use notice: OpenStreetMap may omit informal vendors and "
    "businesses. Population, rent and demand are proxies unless verified "
    "datasets are uploaded. Synthetic demonstration data are not observed "
    "empirical evidence. SVI and RLI are screening indices and require "
    "local validation. The route demonstration is not a full CVRP solution."
)



# 7. Select a site and compare retail-business opportunities
with tabs[6]:
    st.subheader("Select a location and discover suitable retail businesses")
    st.markdown(
        "Search for an address, enter latitude/longitude coordinates, or "
        "double-click the map to choose the proposed retail site. The "
        "application will query OpenStreetMap for mapped businesses, "
        "buildings, amenities and transit features in the selected catchment."
    )

    if not (OSMNX_AVAILABLE and FOLIUM_AVAILABLE and GEOPY_AVAILABLE):
        st.error(
            "This module requires osmnx, folium, streamlit-folium and geopy. "
            "Check requirements.txt and reboot the Streamlit app."
        )
    else:
        mode = st.radio(
            "Choose location method",
            ["Search address / locality", "Enter coordinates", "Double-click on map"],
            horizontal=True,
            key="retail_location_method",
        )

        if "retail_lat" not in st.session_state:
            st.session_state.retail_lat = 12.3051
            st.session_state.retail_lon = 76.6551
            st.session_state.retail_label = "Default map centre — Mysuru"

        if mode == "Search address / locality":
            query = st.text_input(
                "Address, locality, city or landmark",
                "Mysuru Palace, Mysuru, Karnataka, India",
                key="retail_location_query",
            )
            if st.button("Find location", key="retail_find_location"):
                try:
                    lat, lon, label = geocode_location(query)
                    st.session_state.retail_lat = lat
                    st.session_state.retail_lon = lon
                    st.session_state.retail_label = label
                    st.success(f"Found: {label}")
                except Exception as exc:
                    st.error(str(exc))

        elif mode == "Enter coordinates":
            c1, c2 = st.columns(2)
            lat_value = c1.number_input(
                "Latitude", min_value=-90.0, max_value=90.0,
                value=float(st.session_state.retail_lat), format="%.6f"
            )
            lon_value = c2.number_input(
                "Longitude", min_value=-180.0, max_value=180.0,
                value=float(st.session_state.retail_lon), format="%.6f"
            )
            if st.button("Use coordinates", key="retail_use_coords"):
                st.session_state.retail_lat = float(lat_value)
                st.session_state.retail_lon = float(lon_value)
                st.session_state.retail_label = "User-entered coordinates"

        else:
            st.info(
                "Double-click the map at the exact site you want to analyse. "
                "Map double-click zoom is disabled so the location can be selected."
            )
            click_map = folium.Map(
                location=[st.session_state.retail_lat, st.session_state.retail_lon],
                zoom_start=13,
                doubleClickZoom=False,
            )
            folium.Marker(
                [st.session_state.retail_lat, st.session_state.retail_lon],
                tooltip="Current selected location",
                icon=folium.Icon(color="red"),
            ).add_to(click_map)
            event = st_folium(
                click_map,
                height=460,
                width=None,
                key="retail_site_click_map",
                returned_objects=["last_clicked"],
            )
            if event and event.get("last_clicked"):
                point = event["last_clicked"]
                st.session_state.retail_lat = float(point["lat"])
                st.session_state.retail_lon = float(point["lng"])
                st.session_state.retail_label = "Selected on map"

        selected_lat = float(st.session_state.retail_lat)
        selected_lon = float(st.session_state.retail_lon)
        st.write(f"**Selected location:** {st.session_state.retail_label}")
        st.write(f"**Coordinates (latitude, longitude):** {selected_lat:.6f}, {selected_lon:.6f}")

        radius = st.select_slider(
            "Analysis catchment radius",
            options=[250, 500, 750, 1000, 1500, 2000],
            value=500,
            format_func=lambda x: f"{x:,} metres",
        )

        if st.button(
            "Connect to OpenStreetMap and analyse location",
            type="primary",
            key="run_location_retail_analysis",
        ):
            try:
                with st.spinner("Retrieving nearby OpenStreetMap features..."):
                    pois = fetch_selected_location_pois(
                        selected_lat, selected_lon, int(radius)
                    )
                if pois.empty:
                    st.warning(
                        "No mapped features found in this catchment. "
                        "Try a larger radius or another location."
                    )
                    st.session_state.retail_pois = pd.DataFrame()
                    st.session_state.retail_recommendations = pd.DataFrame()
                else:
                    recommendations = analyse_retail_categories(pois)
                    st.session_state.retail_pois = pois
                    st.session_state.retail_recommendations = recommendations
                    st.session_state.retail_analysis_lat = selected_lat
                    st.session_state.retail_analysis_lon = selected_lon
                    st.session_state.retail_analysis_radius = int(radius)
            except Exception as exc:
                st.error(
                    f"OpenStreetMap analysis failed: {exc}. "
                    "The public service may be temporarily unavailable or rate-limited."
                )

        if (
            "retail_recommendations" in st.session_state
            and not st.session_state.retail_recommendations.empty
        ):
            pois = st.session_state.retail_pois
            recommendations = st.session_state.retail_recommendations
            map_lat = st.session_state.retail_analysis_lat
            map_lon = st.session_state.retail_analysis_lon
            map_radius = st.session_state.retail_analysis_radius

            residential = int(pois["building"].isin(
                ["residential", "apartments", "house"]
            ).sum())
            commercial = int(pois["building"].isin(
                ["commercial", "retail"]
            ).sum())
            schools = int(pois["amenity"].isin(
                ["school", "college", "university"]
            ).sum())
            transit = int((
                pois["public_transport"].ne("")
                | pois["highway"].eq("bus_stop")
                | pois["amenity"].eq("bus_station")
            ).sum())

            st.divider()
            st.subheader("Micro-market profile from OpenStreetMap")
            a, b, c, d = st.columns(4)
            a.metric("Mapped features", f"{len(pois):,}")
            b.metric("Residential buildings", f"{residential:,}")
            c.metric("Commercial buildings", f"{commercial:,}")
            d.metric("Schools / colleges", f"{schools:,}")

            st.subheader("Selected location and surrounding catchment")
            st_folium(
                build_location_map(map_lat, map_lon, map_radius, pois),
                height=500, width=None,
                key="retail_location_analysis_map"
            )

            st.subheader("Retail business recommendations")
            best = recommendations.iloc[0]
            st.success(
                f"Highest-scoring category in this screening model: "
                f"{best['Retail business']} "
                f"({best['Opportunity score']:.1f}/100)"
            )

            st.dataframe(
                recommendations,
                use_container_width=True,
                hide_index=True,
            )

            chart = px.bar(
                recommendations.sort_values("Opportunity score"),
                x="Opportunity score",
                y="Retail business",
                orientation="h",
                color="Opportunity score",
                color_continuous_scale="RdYlGn",
                title="Comparative retail-category opportunity scores",
                hover_data=[
                    "Mapped direct competitors",
                    "Demand proxy score",
                    "Accessibility score",
                ],
            )
            st.plotly_chart(chart, use_container_width=True)

            category = st.selectbox(
                "Detailed category assessment",
                recommendations["Retail business"].tolist(),
                key="retail_detail_category",
            )
            detail = recommendations.loc[
                recommendations["Retail business"] == category
            ].iloc[0]
            x, y, z = st.columns(3)
            x.metric("Opportunity score", f"{detail['Opportunity score']:.1f}/100")
            y.metric("Mapped competitors", int(detail["Mapped direct competitors"]))
            z.metric("Demand proxy", f"{detail['Demand proxy score']:.1f}/100")
            st.write(f"**Business concept:** {detail['Description']}")

            st.download_button(
                "Download retail recommendation report",
                data=recommendations.to_csv(index=False).encode("utf-8"),
                file_name="location_retail_recommendations.csv",
                mime="text/csv",
            )

            st.warning(
                "These are screening recommendations based on mapped OSM features. "
                "OSM does not provide verified sales, footfall, household spending, "
                "commercial rent or business profitability. Unmapped shops and informal "
                "vendors can affect competition counts. Conduct field verification "
                "before making an investment decision."
            )

