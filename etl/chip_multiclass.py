"""
Create training chips from NAIP imagery and multi-class masks.

Creates 512x512 chips with corresponding multi-class labels.
"""
import argparse
import os
import numpy as np
import rasterio


def chip_multiclass(city_name, chip_size=512, stride=512, min_feature_ratio=0.01):
    """
    Create training chips from imagery and multi-class mask.
    
    Args:
        city_name: Name of the city
        chip_size: Size of chips (default 512x512)
        stride: Step size between chips (default 512 = no overlap)
        min_feature_ratio: Minimum ratio of non-background pixels to include chip
    """
    
    naip_path = f"data/naip/{city_name}.tif"
    mask_path = f"data/naip/{city_name}_multiclass_mask.tif"
    
    output_dir = f"data/chips_multiclass/{city_name}"
    img_dir = f"{output_dir}/images"
    mask_dir = f"{output_dir}/masks"
    
    # Check inputs
    if not os.path.exists(naip_path):
        print(f"❌ NAIP not found: {naip_path}")
        return
    if not os.path.exists(mask_path):
        print(f"❌ Mask not found: {mask_path}")
        print("   Run: python etl/rasterize_multiclass.py --city", city_name)
        return
    
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    
    print(f"🔲 Creating {chip_size}x{chip_size} chips for {city_name.upper()}")
    
    # Load data
    with rasterio.open(naip_path) as img_src:
        image = img_src.read()  # (C, H, W)
    
    with rasterio.open(mask_path) as mask_src:
        mask = mask_src.read(1)  # (H, W)
    
    _, H, W = image.shape
    print(f"   Image: {image.shape}")
    print(f"   Mask: {mask.shape}")
    
    # Statistics tracking
    chip_count = 0
    class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    
    # Generate chips
    for y in range(0, H - chip_size + 1, stride):
        for x in range(0, W - chip_size + 1, stride):
            # Extract chip
            img_chip = image[:, y:y+chip_size, x:x+chip_size]
            mask_chip = mask[y:y+chip_size, x:x+chip_size]
            
            # Calculate feature ratio (non-background pixels)
            feature_pixels = np.sum(mask_chip > 0)
            feature_ratio = feature_pixels / (chip_size * chip_size)
            
            # Skip chips with too few features
            if feature_ratio < min_feature_ratio:
                continue
            
            # Save chip
            chip_name = f"{city_name}_{chip_count:04d}"
            np.save(f"{img_dir}/{chip_name}.npy", img_chip)
            np.save(f"{mask_dir}/{chip_name}.npy", mask_chip)
            
            # Track class distribution
            for cls in range(4):
                class_counts[cls] += np.sum(mask_chip == cls)
            
            chip_count += 1
    
    print(f"\n✅ Created {chip_count} chips")
    print(f"   Images: {img_dir}")
    print(f"   Masks: {mask_dir}")
    
    # Print class distribution
    total_pixels = sum(class_counts.values())
    if total_pixels > 0:
        print(f"\n   Class distribution across chips:")
        print(f"     Background: {class_counts[0]/total_pixels*100:.1f}%")
        print(f"     Building:   {class_counts[1]/total_pixels*100:.1f}%")
        print(f"     Solar:      {class_counts[2]/total_pixels*100:.2f}%")
        print(f"     Pool:       {class_counts[3]/total_pixels*100:.2f}%")
    
    return chip_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create multi-class training chips")
    parser.add_argument("--city", default="austin", help="City name")
    parser.add_argument("--chip-size", type=int, default=512, help="Chip size")
    parser.add_argument("--stride", type=int, default=512, help="Stride between chips")
    parser.add_argument("--min-ratio", type=float, default=0.001, help="Min feature ratio")
    args = parser.parse_args()
    
    chip_multiclass(
        args.city.lower(),
        chip_size=args.chip_size,
        stride=args.stride,
        min_feature_ratio=args.min_ratio
    )
