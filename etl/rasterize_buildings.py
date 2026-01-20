import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box

NAIP_PATH = "data/naip/austin.tif"
BUILDINGS_PATH = "data/labels/texas_buildings.geojson"
OUTPUT_MASK = "data/naip/austin_mask.tif"

with rasterio.open(NAIP_PATH) as src:
    transform = src.transform
    crs = src.crs
    height = src.height
    width = src.width
    bounds = src.bounds

buildings = gpd.read_file(BUILDINGS_PATH)
buildings = buildings.to_crs(crs)

image_bounds = box(*bounds)
buildings = buildings[buildings.intersects(image_bounds)]

shapes = [(geom, 1) for geom in buildings.geometry]

mask = rasterize(
    shapes=shapes,
    out_shape=(height, width),
    transform=transform,
    fill=0,
    dtype=np.uint8,
)

with rasterio.open(
    OUTPUT_MASK,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=1,
    dtype=np.uint8,
    crs=crs,
    transform=transform,
) as dst:
    dst.write(mask, 1)
