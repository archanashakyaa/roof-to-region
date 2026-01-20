"""
Process a city's data: rasterize buildings and create training chips.
Usage: python scripts/process_city.py --city houston
"""
import argparse
import os

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box


def process_city(city_name):
    city_dir = f"data/cities/{city_name}"
    
    naip_path = f"{city_dir}/{city_name}.tif"
    buildings_path = f"{city_dir}/{city_name}_buildings.geojson"
    mask_path = f"{city_dir}/{city_name}_mask.tif"
    chips_img_dir = f"{city_dir}/chips/images"
    chips_mask_dir = f"{city_dir}/chips/masks"
    
    # Check files exist
    if not os.path.exists(naip_path):
        print(f"❌ NAIP not found: {naip_path}")
        print(f"   Run: python scripts/download_city_naip.py --city {city_name}")
        return
    
    if not os.path.exists(buildings_path):
        print(f"❌ Buildings not found: {buildings_path}")
        print(f"   Run: python scripts/download_city_buildings.py --city {city_name}")
        return
    
    os.makedirs(chips_img_dir, exist_ok=True)
    os.makedirs(chips_mask_dir, exist_ok=True)
    
    # === Step 1: Rasterize Buildings ===
    print(f"📍 Processing {city_name.upper()}...")
    print("   Step 1: Rasterizing buildings...")
    
    with rasterio.open(naip_path) as src:
        transform = src.transform
        crs = src.crs
        height = src.height
        width = src.width
        bounds = src.bounds
        image = src.read()

    buildings = gpd.read_file(buildings_path)
    buildings = buildings.to_crs(crs)
    buildings = buildings[buildings.intersects(box(*bounds))]
    
    if len(buildings) == 0:
        print(f"❌ No buildings overlap with NAIP tile!")
        return

    shapes = [(geom, 1) for geom in buildings.geometry]
    mask = rasterize(shapes, out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)

    with rasterio.open(
        mask_path, "w", driver="GTiff",
        height=height, width=width, count=1,
        dtype=np.uint8, crs=crs, transform=transform
    ) as dst:
        dst.write(mask, 1)

    print(f"   ✅ Mask created: {mask.sum()} building pixels")

    # === Step 2: Create Chips ===
    print("   Step 2: Creating training chips...")
    
    TILE = 512
    count = 0
    
    for y in range(0, image.shape[1], TILE):
        for x in range(0, image.shape[2], TILE):
            img_tile = image[:, y:y+TILE, x:x+TILE]
            mask_tile = mask[y:y+TILE, x:x+TILE]

            if img_tile.shape[1:] != (TILE, TILE):
                continue
            if mask_tile.sum() == 0:
                continue

            np.save(f"{chips_img_dir}/{city_name}_{count}.npy", img_tile)
            np.save(f"{chips_mask_dir}/{city_name}_{count}.npy", mask_tile)
            count += 1

    print(f"   ✅ Created {count} chips")
    print(f"\n✅ {city_name.upper()} processed successfully!")
    print(f"   Chips location: {chips_img_dir}/")
    
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process city data for training")
    parser.add_argument("--city", required=True, help="City name")
    args = parser.parse_args()
    
    process_city(args.city.lower().replace(" ", "_"))
