"""
Download a sample NAIP tile for Austin, TX via Microsoft Planetary Computer.
Free public access, no authentication required.
"""
import os

import planetary_computer
import pystac_client
import rasterio
from rasterio.windows import Window

# Austin, TX bounding box - must match buildings area (30.24-30.32 lat, -97.78 to -97.68 lon)
AUSTIN_BBOX = [-97.75, 30.26, -97.70, 30.30]  # Center of building footprints area
OUTPUT_PATH = "data/naip/austin.tif"

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

print("Searching Planetary Computer for NAIP imagery near Austin, TX...")

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

search = catalog.search(
    collections=["naip"],
    bbox=AUSTIN_BBOX,
    datetime="2020-01-01/2022-12-31",
    max_items=1,
)

items = list(search.items())
if not items:
    raise RuntimeError("No NAIP items found for Austin area")

item = items[0]
print(f"Found item: {item.id}")

asset = item.assets["image"]
href = asset.href
print(f"Downloading from: {href[:80]}...")

# Read a 4096x4096 window from the center of the tile
with rasterio.open(href) as src:
    # Take center crop
    cx, cy = src.width // 2, src.height // 2
    half = 2048
    win = Window(
        col_off=max(0, cx - half),
        row_off=max(0, cy - half),
        width=4096,
        height=4096,
    )
    
    data = src.read(window=win)
    transform = src.window_transform(win)
    profile = src.profile.copy()
    profile.update(
        width=win.width,
        height=win.height,
        transform=transform,
    )

print(f"Writing {data.shape} to {OUTPUT_PATH}...")
with rasterio.open(OUTPUT_PATH, "w", **profile) as dst:
    dst.write(data)

print(f"\n✅ Downloaded successfully to {OUTPUT_PATH}")
print(f"   Shape: {data.shape}")
print(f"   File size: {os.path.getsize(OUTPUT_PATH) / 1e6:.1f} MB")
