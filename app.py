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


