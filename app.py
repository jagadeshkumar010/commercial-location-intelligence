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

    try:
        pois = ox.features_from_place(place, tags=tags).reset_index()
    except Exception as exc:
        raise RuntimeError(f"OSM POI query failed: {exc}") from exc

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

