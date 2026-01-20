"""
Create multi-class raster masks for semantic segmentation.

Classes:
  0: Background
  1: Building Footprints
  2: Solar Panels (existing installations)
  3: Swimming Pools

This script combines multiple GeoJSON sources into a single multi-class mask.
"""
import argparse
import os
import numpy as np
import rasterio
from rasterio import features
import geopandas as gpd
from shapely.geometry import box


def rasterize_multiclass(city_name):
    """Create multi-class mask from multiple GeoJSON sources"""
    
    # Paths
    naip_path = f"data/naip/{city_name}.tif"
    buildings_path = f"data/labels/texas_buildings.geojson"  # Main buildings file
    city_buildings_path = f"data/labels/{city_name}/buildings.geojson"
    pools_path = f"data/labels/{city_name}/pools.geojson"
    solar_path = f"data/labels/{city_name}/solar_panels.geojson"
    
    output_path = f"data/naip/{city_name}_multiclass_mask.tif"
    
    # Check NAIP exists
    if not os.path.exists(naip_path):
        print(f"❌ NAIP image not found: {naip_path}")
        return None
    
    # Get reference from NAIP image
    with rasterio.open(naip_path) as src:
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        height = src.height
        width = src.width
        bounds = src.bounds
    
    print(f"📐 Creating multi-class mask for {city_name.upper()}")
    print(f"   Output size: {width}x{height}")
    print(f"   CRS: {crs}")
    
    # Initialize mask (0 = background)
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Create bounding box for filtering
    bbox_poly = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
    
    # ============================================
    # CLASS 1: Buildings
    # ============================================
    buildings_loaded = False
    
    # Try city-specific buildings first
    if os.path.exists(city_buildings_path):
        try:
            gdf = gpd.read_file(city_buildings_path)
            if len(gdf) > 0:
                buildings_loaded = True
                print(f"   Loading city buildings: {city_buildings_path}")
        except:
            pass
    
    # Fall back to main buildings file
    if not buildings_loaded and os.path.exists(buildings_path):
        try:
            gdf = gpd.read_file(buildings_path)
            if len(gdf) > 0:
                buildings_loaded = True
                print(f"   Loading main buildings: {buildings_path}")
        except:
            pass
    
    if buildings_loaded:
        # Reproject to match NAIP CRS
        if gdf.crs != crs:
            gdf = gdf.to_crs(crs)
        
        # Clip to bounds
        gdf = gdf[gdf.intersects(bbox_poly)]
        
        if len(gdf) > 0:
            shapes = [(geom, 1) for geom in gdf.geometry if geom is not None and geom.is_valid]
            if shapes:
                features.rasterize(shapes, out=mask, transform=transform, default_value=0)
                print(f"   ✅ Buildings: {len(shapes)} polygons → {(mask == 1).sum():,} pixels")
    else:
        print("   ⚠️ No building data found")
    
    # ============================================
    # CLASS 2: Solar Panels
    # ============================================
    if os.path.exists(solar_path):
        try:
            solar_gdf = gpd.read_file(solar_path)
            if len(solar_gdf) > 0:
                if solar_gdf.crs != crs:
                    solar_gdf = solar_gdf.to_crs(crs)
                solar_gdf = solar_gdf[solar_gdf.intersects(bbox_poly)]
                
                if len(solar_gdf) > 0:
                    shapes = [(geom, 2) for geom in solar_gdf.geometry if geom is not None and geom.is_valid]
                    if shapes:
                        features.rasterize(shapes, out=mask, transform=transform, default_value=0)
                        print(f"   ✅ Solar Panels: {len(shapes)} polygons → {(mask == 2).sum():,} pixels")
                else:
                    print("   ⚠️ No solar panels in bounds")
            else:
                print("   ⚠️ Solar panel file empty")
        except Exception as e:
            print(f"   ⚠️ Could not load solar panels: {e}")
    else:
        print(f"   ⚠️ Solar panel file not found: {solar_path}")
    
    # ============================================
    # CLASS 3: Swimming Pools
    # ============================================
    if os.path.exists(pools_path):
        try:
            pools_gdf = gpd.read_file(pools_path)
            if len(pools_gdf) > 0:
                if pools_gdf.crs != crs:
                    pools_gdf = pools_gdf.to_crs(crs)
                pools_gdf = pools_gdf[pools_gdf.intersects(bbox_poly)]
                
                if len(pools_gdf) > 0:
                    shapes = [(geom, 3) for geom in pools_gdf.geometry if geom is not None and geom.is_valid]
                    if shapes:
                        features.rasterize(shapes, out=mask, transform=transform, default_value=0)
                        print(f"   ✅ Swimming Pools: {len(shapes)} polygons → {(mask == 3).sum():,} pixels")
                else:
                    print("   ⚠️ No pools in bounds")
            else:
                print("   ⚠️ Pools file empty")
        except Exception as e:
            print(f"   ⚠️ Could not load pools: {e}")
    else:
        print(f"   ⚠️ Pools file not found: {pools_path}")
    
    # ============================================
    # Save multi-class mask
    # ============================================
    profile.update(dtype='uint8', count=1, nodata=255)
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(mask, 1)
    
    print(f"\n✅ Saved: {output_path}")
    print(f"   Class distribution:")
    print(f"     0 (Background): {(mask == 0).sum():,} pixels ({(mask == 0).sum()/mask.size*100:.1f}%)")
    print(f"     1 (Building):   {(mask == 1).sum():,} pixels ({(mask == 1).sum()/mask.size*100:.1f}%)")
    print(f"     2 (Solar):      {(mask == 2).sum():,} pixels ({(mask == 2).sum()/mask.size*100:.2f}%)")
    print(f"     3 (Pool):       {(mask == 3).sum():,} pixels ({(mask == 3).sum()/mask.size*100:.2f}%)")
    
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create multi-class raster mask")
    parser.add_argument("--city", default="austin", help="City name")
    args = parser.parse_args()
    
    rasterize_multiclass(args.city.lower())
