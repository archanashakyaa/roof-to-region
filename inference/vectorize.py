import os

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape

os.makedirs("output", exist_ok=True)

with rasterio.open("data/naip/seattle.tif") as src:
    transform = src.transform
    crs = src.crs

mask = np.load("output/pred_mask.npy")

geoms = []
for geom, value in shapes(mask, transform=transform):
    if value == 1:
        geoms.append(shape(geom))

gdf = gpd.GeoDataFrame(geometry=geoms, crs=crs)
gdf = gdf.to_crs("EPSG:3857")
gdf["area_m2"] = gdf.geometry.area

gdf.to_file("output/buildings.geojson", driver="GeoJSON")
print("Wrote output/buildings.geojson")
