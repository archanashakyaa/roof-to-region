"""
Multi-class Vectorization

Convert multi-class prediction masks to GeoJSON with separate layers
for buildings, solar panels, and swimming pools.
"""
import argparse
import os
import numpy as np
import rasterio
from rasterio import features
import geopandas as gpd
from shapely.geometry import shape, mapping
from shapely.validation import make_valid
from scipy import ndimage


CLASS_CONFIG = {
    1: {
        "name": "building",
        "min_area_m2": 10,
        "color": "#ff7800",
        "description": "Building footprint"
    },
    2: {
        "name": "solar_panel",
        "min_area_m2": 5,
        "color": "#ffff00",
        "description": "Solar panel installation"
    },
    3: {
        "name": "swimming_pool",
        "min_area_m2": 3,
        "color": "#00bfff",
        "description": "Swimming pool"
    }
}


def vectorize_multiclass(
    mask_path="output/pred_multiclass.npy",
    reference_path="data/naip/austin.tif",
    output_dir="output"
):
    """Convert multi-class mask to GeoJSON layers"""
    
    print("="*60)
    print("📐 Multi-Class Vectorization")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load mask
    if mask_path.endswith('.npy'):
        mask = np.load(mask_path)
    else:
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
    
    print(f"   Mask shape: {mask.shape}")
    print(f"   Unique classes: {np.unique(mask)}")
    
    # Get geospatial reference from NAIP image
    with rasterio.open(reference_path) as src:
        transform = src.transform
        src_crs = src.crs
        pixel_size = abs(src.transform.a)  # Pixel size in CRS units
    
    print(f"   CRS: {src_crs}")
    print(f"   Pixel size: {pixel_size:.2f} units")
    
    all_features = []
    
    # Process each class
    for cls, config in CLASS_CONFIG.items():
        print(f"\n🔄 Processing {config['name']}...")
        
        # Extract class mask
        class_mask = (mask == cls).astype(np.uint8)
        
        # Clean up with morphological operations
        # Remove small noise
        class_mask = ndimage.binary_opening(class_mask, iterations=1).astype(np.uint8)
        # Fill small holes
        class_mask = ndimage.binary_closing(class_mask, iterations=1).astype(np.uint8)
        
        # Vectorize
        polygons = []
        for geom, value in features.shapes(class_mask, transform=transform):
            if value == 1:
                poly = shape(geom)
                if not poly.is_valid:
                    poly = make_valid(poly)
                if poly.is_valid and not poly.is_empty:
                    polygons.append(poly)
        
        print(f"   Raw polygons: {len(polygons)}")
        
        # Filter by minimum area
        min_area = config["min_area_m2"]
        
        # Convert to GeoDataFrame for area calculation
        if len(polygons) > 0:
            gdf_class = gpd.GeoDataFrame(geometry=polygons, crs=src_crs)
            
            # Project to metric CRS for area calculation
            gdf_metric = gdf_class.to_crs(epsg=3857)
            gdf_metric['area_m2'] = gdf_metric.geometry.area
            
            # Filter by area
            gdf_filtered = gdf_metric[gdf_metric['area_m2'] >= min_area].copy()
            
            print(f"   After filtering (>={min_area} m²): {len(gdf_filtered)}")
            
            if len(gdf_filtered) > 0:
                # Add properties
                gdf_filtered['class'] = config['name']
                gdf_filtered['color'] = config['color']
                gdf_filtered['description'] = config['description']
                
                # Add centroid
                centroids = gdf_filtered.geometry.centroid
                gdf_filtered['centroid_x'] = centroids.x
                gdf_filtered['centroid_y'] = centroids.y
                
                # Save individual class file
                class_output = f"{output_dir}/{config['name']}s.geojson"
                gdf_filtered.to_file(class_output, driver="GeoJSON")
                print(f"   ✓ Saved: {class_output}")
                
                # Add to combined features
                all_features.append(gdf_filtered)
    
    # Combine all features
    if len(all_features) > 0:
        combined = gpd.GeoDataFrame(
            pd.concat(all_features, ignore_index=True),
            crs=all_features[0].crs
        )
        
        # Save combined file
        combined_path = f"{output_dir}/features_multiclass.geojson"
        combined.to_file(combined_path, driver="GeoJSON")
        
        print(f"\n✅ Combined output: {combined_path}")
        print(f"   Total features: {len(combined)}")
        
        # Summary statistics
        print("\n📊 Summary:")
        for cls_name in ['building', 'solar_panel', 'swimming_pool']:
            subset = combined[combined['class'] == cls_name]
            if len(subset) > 0:
                print(f"   {cls_name}: {len(subset)} features, "
                      f"total area: {subset['area_m2'].sum():,.0f} m²")
    else:
        print("\n⚠️ No features detected!")
    
    return combined if len(all_features) > 0 else None


# Import pandas for concat
import pandas as pd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vectorize multi-class predictions")
    parser.add_argument("--mask", default="output/pred_multiclass.npy", help="Mask path")
    parser.add_argument("--reference", default="data/naip/austin.tif", help="Reference image")
    parser.add_argument("--output", default="output", help="Output directory")
    args = parser.parse_args()
    
    vectorize_multiclass(args.mask, args.reference, args.output)
