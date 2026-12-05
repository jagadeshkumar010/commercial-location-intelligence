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

