import geopandas as gpd
import folium
import streamlit as st
from streamlit_folium import st_folium

st.title("Roof-to-Region Intelligence")

path = "output/buildings.geojson"
try:
    gdf = gpd.read_file(path)
except Exception as e:
    st.error(
        f"Could not read {path}. Run inference/vectorize.py first.\n\nError: {e}"
    )
    st.stop()

m = folium.Map(location=[47.61, -122.33], zoom_start=15)
folium.GeoJson(gdf, tooltip=folium.GeoJsonTooltip(fields=["area_m2"])).add_to(m)

st_folium(m, width=800, height=600)
