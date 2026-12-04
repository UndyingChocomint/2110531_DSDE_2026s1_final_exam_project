import os
import numpy as np
import pandas as pd
import pydeck as pdk
import plotly.express as px
import streamlit as st
from sklearn.neighbors import KernelDensity
 
st.set_page_config(page_title="Bangkok Traffic Safety Monitor", layout="wide")
st.title("🚗 Bangkok Traffic Safety Monitor")
st.caption("Real-time accident risk prediction for Bangkok roads - helps identify dangerous locations to improve road safety")

# Add explanatory info box
with st.expander("ℹ️ How to understand this dashboard", expanded=True):
    st.markdown("""
    ### What does this dashboard show?
    This dashboard analyzes CCTV camera footage to predict where car accidents are most likely to happen in the next hour.
    
    **Risk Levels Explained:**
    - 🔴 **High Risk**: These locations have the highest chance of accidents - extra caution needed!
    - 🟠 **Medium Risk**: Moderate accident risk - stay alert
    - 🟢 **Low Risk**: Lower accident probability - but still drive safely
    
    **How to use this:**
    1. Check the maps to see which areas are dangerous right now
    2. Look at charts to understand patterns (time of day, weather, road type)
    3. Use filters on the left to explore specific conditions
    """)
 
EARTH_RADIUS_KM = 6371.0
DATA_FILE = "cctv_interim.csv"
 
RISK_ORDER = ["High", "Medium", "Low"]
RISK_COLORS = {            # RGBA for pydeck
    "High": [220, 38, 38, 200],
    "Medium": [245, 158, 11, 200],
    "Low": [34, 197, 94, 200],
}
RISK_HEX = {"High": "#dc2626", "Medium": "#f59e0b", "Low": "#22c55e"}
 
 
# ----------------------------------------------------------------------------
# Load and prepare data
# ----------------------------------------------------------------------------
@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["crash_next_hour"] = pd.to_numeric(df["crash_next_hour"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "crash_next_hour", "timestamp"])
    df["crash_next_hour"] = df["crash_next_hour"].astype(int)
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["road_type"] = df["road_type"].fillna("unknown")
    return df
 
 
if os.path.exists(DATA_FILE):
    data = load_data(DATA_FILE)
else:
    uploaded = st.sidebar.file_uploader("Upload cctv_interim.csv", type="csv")
    if uploaded is None:
        st.info("Put cctv_interim.csv next to this script, or upload it in the sidebar.")
        st.stop()
    data = load_data(uploaded)
 
 
# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.header("📊 Chart Display Options")
use_log_scale = st.sidebar.checkbox("Use logarithmic scale for distribution charts", value=False,
                                   help="Better for viewing data with large value ranges")

st.sidebar.header("🎯 Filter by Risk Level")
risk_view = st.sidebar.radio(
    "Which locations do you want to see?",
    options=["All", "High", "Medium", "Low"],
    horizontal=True,
    help="Choose which risk category to display on the map and charts.",
)
 
high_pct = st.sidebar.slider("How many cameras are 'High Risk'? (Top X%)", 5, 50, 20, step=5,
                            help="Top 20% of most dangerous locations are marked as High Risk")
medium_pct = st.sidebar.slider("How many cameras are 'Medium Risk'? (Next X%)", 10, 60, 30, step=5,
                              help="Next 30% are marked as Medium Risk; remaining are Low Risk")
shrink = st.sidebar.slider(
    "Data smoothing (reliability adjustment)", 0, 200, 20, step=10,
    help="Adjusts for cameras with less data, making predictions more reliable by considering overall patterns.",
)
 
st.sidebar.header("📅 Filter Data")
min_d, max_d = data["date"].min(), data["date"].max()
date_range = st.sidebar.date_input("Select date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
hour_range = st.sidebar.slider("Select time of day", 0, 23, (0, 23))
road_options = sorted(data["road_type"].unique())
road_sel = st.sidebar.multiselect("Select road types", road_options, default=road_options)
rain_only = st.sidebar.checkbox("Show only rainy conditions (precipitation > 0)", value=False)
 
st.sidebar.header("🗺️ Danger Zone Map Settings")
heat_levels = st.sidebar.multiselect(
    "Show which risk levels on heatmap?", RISK_ORDER, default=["High"],
    help="Select which risk categories to highlight on the danger zone map. High risk is shown by default.",
)
bandwidth_km = st.sidebar.slider("Area spread (km)", 0.2, 5.0, 1.0, step=0.1,
                                help="How far the risk spreads from each camera location")
grid_size = st.sidebar.slider("Map detail level", 100, 400, 300, step=50,
                              help="Higher values = more detailed map (slower to load)")
heat_cutoff_pct = st.sidebar.slider("Hide low-risk areas below (% of peak)", 5, 60, 30, step=5,
                                    help="Only show the most dangerous areas; hides minor risks")
heat_opacity = st.sidebar.slider("Color intensity (%)", 20, 100, 55, step=5,
                                help="How strong the danger zone colors appear")
map_style = st.sidebar.selectbox("Map Background Style", ["Dark", "Light", "Road"], index=0)
 
MAP_STYLES = {
    "Dark": pdk.map_styles.CARTO_DARK,
    "Light": pdk.map_styles.CARTO_LIGHT,
    "Road": pdk.map_styles.CARTO_ROAD,
}
 
 
# ----------------------------------------------------------------------------
# Filter rows, then aggregate to one row per camera
# ----------------------------------------------------------------------------
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    d0, d1 = date_range
else:
    d0 = d1 = date_range[0] if isinstance(date_range, (tuple, list)) else date_range
 
rows = data[
    (data["date"] >= d0) & (data["date"] <= d1)
    & (data["hour"].between(hour_range[0], hour_range[1]))
    & (data["road_type"].isin(road_sel))
]
if rain_only:
    rows = rows[rows["precipitation"] > 0]
 
if rows.empty:
    st.warning("No images match the current filters.")
    st.stop()
 
global_rate = rows["crash_next_hour"].mean()
 
cam = (
    rows.groupby("camera_id")
    .agg(
        location=("location_en", "first"),
        detail=("location_detail_en", "first"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        road_type=("road_type", lambda s: s.mode().iat[0]),
        lane_count=("lane_count", "mean"),
        speed_limit=("speed_limit_raw", "mean"),
        images=("crash_next_hour", "size"),
        crash_images=("crash_next_hour", "sum"),
    )
    .reset_index()
)
cam["crash_rate"] = cam["crash_images"] / cam["images"]
# Smoothed rate (empirical-Bayes style shrinkage toward the overall rate)
cam["risk_score"] = (cam["crash_images"] + shrink * global_rate) / (cam["images"] + shrink)
 
# Risk level by rank so it adapts to whatever the data/filters look like
rank_pct = cam["risk_score"].rank(ascending=False, method="first") / len(cam) * 100
cam["risk_level"] = np.where(
    rank_pct <= high_pct, "High",
    np.where(rank_pct <= high_pct + medium_pct, "Medium", "Low"),
)
cam["color"] = cam["risk_level"].map(RISK_COLORS)
cam["risk_score_pct"] = (cam["risk_score"] * 100).round(2)
cam["crash_rate_pct"] = (cam["crash_rate"] * 100).round(2)
 
view = cam if risk_view == "All" else cam[cam["risk_level"] == risk_view]
 
# ----------------------------------------------------------------------------
# Key metrics + alert banner
# ----------------------------------------------------------------------------
n_high = int((cam["risk_level"] == "High").sum())
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📹 Cameras Monitored", len(cam))
c2.metric("🖼️ Total Snapshots Analyzed", f"{len(rows):,}")
c3.metric("⚠️ Dangerous Situations Detected", f"{int(rows['crash_next_hour'].sum()):,}")
c4.metric("🎯 Overall Accident Likelihood", f"{global_rate * 100:.2f}%")
c5.metric("🔴 High-Risk Locations", n_high)
 
if n_high:
    worst = cam.sort_values("risk_score", ascending=False).iloc[0]
    st.error(
        f"⚠️ **ALERT**: {n_high} high-risk locations detected! "
        f"The most dangerous area is **{worst['location']}** (Camera #{worst['camera_id']}) "
        f"with {worst['risk_score_pct']}% accident risk in the next hour."
    )
 
# ----------------------------------------------------------------------------
# Risk overview charts
# ----------------------------------------------------------------------------
st.header("📊 Safety Overview")
left, right = st.columns(2)
 
with left:
    level_counts = cam["risk_level"].value_counts().reindex(RISK_ORDER).fillna(0).reset_index()
    level_counts.columns = ["risk_level", "cameras"]
    fig_levels = px.bar(
        level_counts, x="risk_level", y="cameras", color="risk_level",
        color_discrete_map=RISK_HEX, title="How Many Cameras in Each Risk Category?",
    )
    st.plotly_chart(fig_levels, use_container_width=True)
 
with right:
    fig_hist = px.histogram(
        cam, x="risk_score_pct", nbins=30, color="risk_level",
        color_discrete_map=RISK_HEX, title="Accident Risk Distribution Across All Cameras",
        labels={"risk_score_pct": "Accident Risk (%)"},
        log_y=use_log_scale,
    )
    if use_log_scale:
        fig_hist.update_yaxes(title_text="Count (log scale)")
    st.plotly_chart(fig_hist, use_container_width=True)
 
left, right = st.columns(2)
with left:
    by_hour = rows.groupby("hour")["crash_next_hour"].mean().mul(100).reset_index()
    fig_hour = px.line(
        by_hour, x="hour", y="crash_next_hour", markers=True,
        title="What Time of Day Are Accidents Most Likely?",
        labels={"crash_next_hour": "Accident Risk (%)", "hour": "Time of Day (Hour)"},
    )
    st.plotly_chart(fig_hour, use_container_width=True)
 
with right:
    by_road = (
        rows.groupby("road_type")["crash_next_hour"].agg(["mean", "size"]).reset_index()
    )
    by_road["mean"] *= 100
    fig_road = px.bar(
        by_road, x="road_type", y="mean", hover_data=["size"],
        title="Which Road Types Are Most Dangerous?",
        labels={"mean": "Accident Risk (%)", "size": "Snapshots Analyzed"},
    )
    st.plotly_chart(fig_road, use_container_width=True)
 
# Weather relationship
rain = rows.assign(
    rain_bin=pd.cut(
        rows["precipitation"],
        bins=[-0.001, 0, 0.5, 2, 10, np.inf],
        labels=["0 (dry)", "0-0.5", "0.5-2", "2-10", ">10"],
    )
)
by_rain = rain.groupby("rain_bin", observed=True)["crash_next_hour"].agg(["mean", "size"]).reset_index()
by_rain["mean"] *= 100
fig_rain = px.bar(
    by_rain, x="rain_bin", y="mean", hover_data=["size"],
    title="Does Rain Increase Accident Risk?",
    labels={"mean": "Accident Risk (%)", "rain_bin": "Rain Amount (mm)", "size": "Snapshots Analyzed"},
    log_y=use_log_scale,
)
if use_log_scale:
    fig_rain.update_yaxes(title_text="Accident Risk (%) - log scale")
st.plotly_chart(fig_rain, use_container_width=True)
 
# ----------------------------------------------------------------------------
# Map 1: camera risk level
# ----------------------------------------------------------------------------
st.header("🗺️ Interactive Risk Map - Camera Locations")
st.caption("Click on any camera marker to see detailed information about that location")
# Fit the map to the cameras instead of a fixed zoom
view_state = pdk.data_utils.compute_view(
    cam[["longitude", "latitude"]].values.tolist(), view_proportion=0.9
)
view_state.pitch = 0
view_state.zoom = min(view_state.zoom, 13)
 
tooltip_cam = {
    "html": "<b>Camera:</b> {camera_id}<br/>"
            "<b>Location:</b> {location}<br/>"
            "<b>Detail:</b> {detail}<br/>"
            "<b>Risk level:</b> {risk_level}<br/>"
            "<b>Accident Risk:</b> {risk_score_pct}%<br/>"
            "<b>Raw Data:</b> {crash_rate_pct}% ({crash_images}/{images} snapshots)<br/>"
            "<b>Road type:</b> {road_type}"
}
 
cam_layer = pdk.Layer(
    "ScatterplotLayer", view,
    get_position=["longitude", "latitude"],
    get_color="color",
    get_radius=250,
    pickable=True,
)
st.pydeck_chart(
    pdk.Deck(layers=[cam_layer], initial_view_state=view_state,
             map_style=MAP_STYLES[map_style], tooltip=tooltip_cam),
    height=600,
)
 
# ----------------------------------------------------------------------------
# Map 2: KDE heatmap of high-risk areas
# ----------------------------------------------------------------------------
st.header("🔥 Danger Zone Map - Where Accidents Are Most Likely")
st.caption("Red/orange areas show where multiple high-risk cameras indicate dangerous conditions")
 
try:
    heat_cams = cam[cam["risk_level"].isin(heat_levels)]
    if heat_cams.empty:
        st.info("Select at least one risk level (with cameras in it) to see the danger zone map.")
    else:
        # Haversine KDE: coordinates in radians, bandwidth in km / Earth radius
        pts = np.radians(heat_cams[["latitude", "longitude"]].values)
        kde = KernelDensity(
            bandwidth=bandwidth_km / EARTH_RADIUS_KM,
            metric="haversine",
            kernel="gaussian",
        )
        kde.fit(pts, sample_weight=heat_cams["risk_score"].values)
 
        # Evaluate density on a regular grid with square cells (equal metres in x and y)
        pad = 0.02
        lat_min, lat_max = cam["latitude"].min() - pad, cam["latitude"].max() + pad
        lon_min, lon_max = cam["longitude"].min() - pad, cam["longitude"].max() + pad
        mid_lat = (lat_min + lat_max) / 2
        m_per_deg_lat = 111_320.0
        m_per_deg_lon = 111_320.0 * np.cos(np.radians(mid_lat))
        cell_m = (lat_max - lat_min) * m_per_deg_lat / grid_size
        lat_g = lat_min + (np.arange(grid_size) + 0.5) * (cell_m / m_per_deg_lat)
        n_lon = int(np.ceil((lon_max - lon_min) * m_per_deg_lon / cell_m))
        lon_g = lon_min + (np.arange(n_lon) + 0.5) * (cell_m / m_per_deg_lon)
        glat, glon = np.meshgrid(lat_g, lon_g)
        grid = pd.DataFrame({"latitude": glat.ravel(), "longitude": glon.ravel()})
        dens = np.exp(kde.score_samples(np.radians(grid[["latitude", "longitude"]].values)))
        grid["density"] = dens
        w = (dens - dens.min()) / (dens.max() - dens.min() + 1e-12)
        grid["weight"] = w
        grid["density_fmt"] = [f"{x:.2f}" for x in w]
        grid["camera_id"] = "-"
        grid["location"] = "(area, not a camera)"
 
        # Keep only the hot cells and make them translucent so roads stay visible
        cutoff = heat_cutoff_pct / 100
        alpha = (np.clip((w - cutoff) / (1 - cutoff), 0, 1) ** 0.8 * 255 * heat_opacity / 100).astype(int)
        keep = alpha > 0
        grid, w, alpha = grid[keep].copy(), w[keep], alpha[keep]
 
        # Yellow-orange-red ramp over the kept range
        ramp = np.array([
            [254, 217, 118], [254, 178, 76],
            [253, 141, 60], [240, 59, 32], [189, 0, 38],
        ])
        t = np.clip((w - cutoff) / (1 - cutoff), 0, 1)
        idx = t * (len(ramp) - 1)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, len(ramp) - 1)
        frac = (idx - lo)[:, None]
        rgb = ramp[lo] * (1 - frac) + ramp[hi] * frac
        grid["fill"] = [list(map(int, c)) + [int(a)] for c, a in zip(rgb, alpha)]
 
        heat_layer = pdk.Layer(
            "GridCellLayer", grid,
            get_position=["longitude", "latitude"],
            cell_size=cell_m * 1.02,   # tiny overlap closes hairline gaps
            get_fill_color="fill",
            extruded=False,
            pickable=True,
        )
        cam_points = pdk.Layer(
            "ScatterplotLayer", heat_cams,
            get_position=["longitude", "latitude"],
            get_color="color", get_radius=120, pickable=True,
        )
        st.pydeck_chart(
            pdk.Deck(layers=[heat_layer, cam_points], initial_view_state=view_state,
                     map_style=MAP_STYLES[map_style],
                     tooltip={"html": "<b>Danger Level:</b> {density_fmt}<br/>"
                                      "<b>Camera:</b> {camera_id}<br/><b>Location:</b> {location}"}),
            height=600,
        )
        st.caption(
            f"Analyzing {len(heat_cams)} cameras in {', '.join(heat_levels)} risk categories, "
            f"spread area: {bandwidth_km:.1f} km."
        )
except Exception as e:
    st.error(f"Could not generate danger zone map: {e}")
 
# ----------------------------------------------------------------------------
# Rankings and alert tracking
# ----------------------------------------------------------------------------
st.header("📋 Location Rankings - Most to Least Dangerous")
st.caption("Sorted by accident risk - highest risk locations appear first")
ranking = (
    view.sort_values("risk_score", ascending=False)[
        ["camera_id", "location", "detail", "risk_level", "risk_score_pct",
         "crash_rate_pct", "crash_images", "images", "road_type", "lane_count", "speed_limit"]
    ].reset_index(drop=True)
)
ranking.index = range(1, len(ranking) + 1)
ranking.index.name = "Rank"
st.dataframe(ranking, width="stretch")
 
with st.expander("🚨 Recent Dangerous Situations Detected", expanded=False):
    alerts = rows[rows["crash_next_hour"] == 1].sort_values("timestamp", ascending=False)
    alerts = alerts[["timestamp", "camera_id", "location_en", "road_type", "precipitation", "image_path"]]
    st.write(f"{len(alerts):,} dangerous situations detected with current filters. Showing the latest 50.")
    st.dataframe(alerts.head(50), use_container_width=True)
 