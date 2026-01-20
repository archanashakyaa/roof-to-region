"""
Roof-to-Region Intelligence Dashboard

Multi-class visualization for:
  🏠 Buildings
  ☀️ Solar Panels
  🏊 Swimming Pools
"""
import os
import geopandas as gpd
import folium
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Roof-to-Region Intelligence",
    page_icon="🏠",
    layout="wide"
)

# Header
st.title("🏠 Roof-to-Region Intelligence")
st.markdown("**AI-Detected Property Features from Satellite Imagery**")

# ============================================
# Load Data
# ============================================
# Try multi-class first, then fall back to single-class
MULTICLASS_PATH = "output/features_multiclass.geojson"
BUILDINGS_PATH = "output/buildings.geojson"
SOLAR_PATH = "output/solar_panels.geojson"
POOLS_PATH = "output/swimming_pools.geojson"

gdf_buildings = None
gdf_solar = None
gdf_pools = None

# Load multi-class combined file
if os.path.exists(MULTICLASS_PATH):
    try:
        gdf = gpd.read_file(MULTICLASS_PATH)
        gdf_buildings = gdf[gdf['class'] == 'building'] if 'class' in gdf.columns else gdf
        gdf_solar = gdf[gdf['class'] == 'solar_panel'] if 'class' in gdf.columns else None
        gdf_pools = gdf[gdf['class'] == 'swimming_pool'] if 'class' in gdf.columns else None
    except Exception as e:
        st.warning(f"Could not load multi-class data: {e}")

# Or load individual files
if gdf_buildings is None and os.path.exists(BUILDINGS_PATH):
    gdf_buildings = gpd.read_file(BUILDINGS_PATH)

if gdf_solar is None and os.path.exists(SOLAR_PATH):
    try:
        gdf_solar = gpd.read_file(SOLAR_PATH)
    except:
        pass

if gdf_pools is None and os.path.exists(POOLS_PATH):
    try:
        gdf_pools = gpd.read_file(POOLS_PATH)
    except:
        pass

# Check if we have any data
if gdf_buildings is None or len(gdf_buildings) == 0:
    st.error("❌ No building data found!")
    st.info("""
    Run the inference pipeline first:
    ```bash
    python inference/predict_multiclass.py
    python inference/vectorize_multiclass.py
    ```
    Or for single-class:
    ```bash
    python inference/predict.py
    python inference/vectorize.py
    ```
    """)
    st.stop()

# ============================================
# Prepare Data for Display
# ============================================
def prepare_for_display(gdf):
    """Convert to WGS84 for web display"""
    if gdf is None or len(gdf) == 0:
        return None
    if gdf.crs and gdf.crs.to_epsg() != 4326:
        return gdf.to_crs(epsg=4326)
    return gdf

gdf_buildings_display = prepare_for_display(gdf_buildings)
gdf_solar_display = prepare_for_display(gdf_solar)
gdf_pools_display = prepare_for_display(gdf_pools)

# Calculate map center
bounds = gdf_buildings_display.total_bounds
center_lat = (bounds[1] + bounds[3]) / 2
center_lon = (bounds[0] + bounds[2]) / 2

# ============================================
# Sidebar - Statistics & Controls
# ============================================
st.sidebar.header("📊 Detection Summary")

# Buildings stats
st.sidebar.subheader("🏠 Buildings")
st.sidebar.metric("Count", f"{len(gdf_buildings):,}")
if 'area_m2' in gdf_buildings.columns:
    st.sidebar.metric("Total Area", f"{gdf_buildings['area_m2'].sum():,.0f} m²")
    st.sidebar.metric("Avg Size", f"{gdf_buildings['area_m2'].mean():.0f} m²")

# Solar stats
if gdf_solar is not None and len(gdf_solar) > 0:
    st.sidebar.subheader("☀️ Solar Panels")
    st.sidebar.metric("Installations", f"{len(gdf_solar):,}")
    if 'area_m2' in gdf_solar.columns:
        total_solar = gdf_solar['area_m2'].sum()
        st.sidebar.metric("Total Area", f"{total_solar:,.0f} m²")
        # Estimate: ~150 kWh/m²/year for solar
        st.sidebar.metric("Est. Annual kWh", f"{total_solar * 150:,.0f}")

# Pools stats
if gdf_pools is not None and len(gdf_pools) > 0:
    st.sidebar.subheader("🏊 Swimming Pools")
    st.sidebar.metric("Count", f"{len(gdf_pools):,}")
    if 'area_m2' in gdf_pools.columns:
        st.sidebar.metric("Total Area", f"{gdf_pools['area_m2'].sum():,.0f} m²")

# Layer controls
st.sidebar.header("🗺️ Map Layers")
show_buildings = st.sidebar.checkbox("🏠 Buildings", value=True)
show_solar = st.sidebar.checkbox("☀️ Solar Panels", value=True)
show_pools = st.sidebar.checkbox("🏊 Swimming Pools", value=True)

# Basemap selection
basemap = st.sidebar.selectbox(
    "Basemap",
    ["Satellite", "OpenStreetMap", "CartoDB Positron"],
    index=0
)

# ============================================
# Create Map
# ============================================
m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=17,
    tiles=None  # We'll add tiles manually
)

# Add basemaps
if basemap == "Satellite":
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
    ).add_to(m)
elif basemap == "OpenStreetMap":
    folium.TileLayer("OpenStreetMap").add_to(m)
else:
    folium.TileLayer("CartoDB positron").add_to(m)

# ============================================
# Add Feature Layers
# ============================================

# Buildings Layer
if show_buildings and gdf_buildings_display is not None and len(gdf_buildings_display) > 0:
    buildings_layer = folium.FeatureGroup(name="🏠 Buildings")
    folium.GeoJson(
        gdf_buildings_display,
        style_function=lambda x: {
            'fillColor': '#ff7800',
            'color': '#000000',
            'weight': 1,
            'fillOpacity': 0.6
        },
        tooltip=folium.GeoJsonTooltip(
            fields=['area_m2'] if 'area_m2' in gdf_buildings_display.columns else [],
            aliases=['Area (m²):'] if 'area_m2' in gdf_buildings_display.columns else [],
            localize=True
        )
    ).add_to(buildings_layer)
    buildings_layer.add_to(m)

# Solar Panels Layer
if show_solar and gdf_solar_display is not None and len(gdf_solar_display) > 0:
    solar_layer = folium.FeatureGroup(name="☀️ Solar Panels")
    folium.GeoJson(
        gdf_solar_display,
        style_function=lambda x: {
            'fillColor': '#ffff00',
            'color': '#000000',
            'weight': 2,
            'fillOpacity': 0.8
        },
        tooltip=folium.GeoJsonTooltip(
            fields=['area_m2'] if 'area_m2' in gdf_solar_display.columns else [],
            aliases=['Panel Area (m²):'] if 'area_m2' in gdf_solar_display.columns else [],
            localize=True
        )
    ).add_to(solar_layer)
    solar_layer.add_to(m)

# Swimming Pools Layer
if show_pools and gdf_pools_display is not None and len(gdf_pools_display) > 0:
    pools_layer = folium.FeatureGroup(name="🏊 Swimming Pools")
    folium.GeoJson(
        gdf_pools_display,
        style_function=lambda x: {
            'fillColor': '#00bfff',
            'color': '#000000',
            'weight': 2,
            'fillOpacity': 0.8
        },
        tooltip=folium.GeoJsonTooltip(
            fields=['area_m2'] if 'area_m2' in gdf_pools_display.columns else [],
            aliases=['Pool Area (m²):'] if 'area_m2' in gdf_pools_display.columns else [],
            localize=True
        )
    ).add_to(pools_layer)
    pools_layer.add_to(m)

# Add layer control
folium.LayerControl().add_to(m)

# ============================================
# Display Map
# ============================================
st_folium(m, width=1200, height=700, use_container_width=True)

# ============================================
# Legend & Footer
# ============================================
st.markdown("---")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("🟧 **Buildings** - Property footprints for insurance & real estate")
with col2:
    st.markdown("🟨 **Solar Panels** - Existing installations & potential leads")
with col3:
    st.markdown("🟦 **Swimming Pools** - Risk assessment for insurance")

st.markdown("---")

# Use case examples
with st.expander("💡 Use Cases"):
    st.markdown("""
    **🏢 Real Estate**
    - Property valuation based on building size
    - Identify properties with solar panels (green premium)
    - Pool detection for luxury property listings
    
    **📋 Insurance**
    - Risk assessment (pools increase liability)
    - Building footprint for coverage calculation
    - Aerial verification of property features
    
    **☀️ Solar Lead Generation**
    - Identify buildings without solar
    - Estimate roof area for panel installation
    - Target neighborhoods with high adoption
    """)

st.markdown("---")
st.markdown("**Pipeline:** NAIP Imagery → U-Net Multi-Class Segmentation → Vectorization → Intelligence Dashboard")
