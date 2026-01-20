"""
Download NAIP imagery for any US city.
Usage: python scripts/download_city_naip.py --city houston
"""
import argparse
import os

import planetary_computer
import pystac_client
import rasterio
from rasterio.windows import Window

# City coordinates (add more as needed)
CITIES = {
    "austin": {
        "bbox": [-97.75, 30.26, -97.70, 30.30],
        "state": "TX"
    },
    "houston": {
        "bbox": [-95.38, 29.74, -95.33, 29.78],
        "state": "TX"
    },
    "dallas": {
        "bbox": [-96.82, 32.76, -96.77, 32.80],
        "state": "TX"
    },
    "los_angeles": {
        "bbox": [-118.26, 34.04, -118.21, 34.08],
        "state": "CA"
    },
    "san_francisco": {
        "bbox": [-122.42, 37.77, -122.37, 37.81],
        "state": "CA"
    },
    "seattle": {
        "bbox": [-122.35, 47.60, -122.30, 47.64],
        "state": "WA"
    },
    "phoenix": {
        "bbox": [-112.09, 33.44, -112.04, 33.48],
        "state": "AZ"
    },
    "denver": {
        "bbox": [-104.99, 39.73, -104.94, 39.77],
        "state": "CO"
    },
    "chicago": {
        "bbox": [-87.65, 41.87, -87.60, 41.91],
        "state": "IL"
    },
    "miami": {
        "bbox": [-80.21, 25.76, -80.16, 25.80],
        "state": "FL"
    },
    "atlanta": {
        "bbox": [-84.40, 33.74, -84.35, 33.78],
        "state": "GA"
    },
    "new_york": {
        "bbox": [-74.01, 40.71, -73.96, 40.75],
        "state": "NY"
    },
    "boston": {
        "bbox": [-71.08, 42.35, -71.03, 42.39],
        "state": "MA"
    },
}


def download_naip(city_name):
    if city_name not in CITIES:
        print(f"❌ City '{city_name}' not found. Available: {list(CITIES.keys())}")
        return

    city = CITIES[city_name]
    bbox = city["bbox"]
    
    # Create output directory
    output_dir = f"data/cities/{city_name}"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/{city_name}.tif"

    print(f"🔍 Searching NAIP imagery for {city_name.upper()}, {city['state']}...")
    print(f"   Bounding box: {bbox}")

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search = catalog.search(
        collections=["naip"],
        bbox=bbox,
        datetime="2020-01-01/2023-12-31",
        max_items=1,
    )

    items = list(search.items())
    if not items:
        print(f"❌ No NAIP items found for {city_name}")
        return

    item = items[0]
    print(f"✅ Found: {item.id}")

    href = item.assets["image"].href
    print(f"📥 Downloading from Planetary Computer...")

    with rasterio.open(href) as src:
        cx, cy = src.width // 2, src.height // 2
        win = Window(
            col_off=max(0, cx - 2048),
            row_off=max(0, cy - 2048),
            width=4096,
            height=4096,
        )
        data = src.read(window=win)
        transform = src.window_transform(win)
        profile = src.profile.copy()
        profile.update(width=4096, height=4096, transform=transform)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data)

    print(f"\n✅ Downloaded: {output_path}")
    print(f"   Shape: {data.shape}")
    print(f"   Size: {os.path.getsize(output_path) / 1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download NAIP imagery for a US city")
    parser.add_argument("--city", required=True, help=f"City name: {list(CITIES.keys())}")
    args = parser.parse_args()
    
    download_naip(args.city.lower().replace(" ", "_"))
