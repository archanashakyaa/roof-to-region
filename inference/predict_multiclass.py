"""
Multi-class Inference Script

Run U-Net predictions for:
  - Class 0: Background
  - Class 1: Buildings
  - Class 2: Solar Panels
  - Class 3: Swimming Pools

Processes full NAIP tiles with tiling for memory efficiency.
"""
import os
import argparse
import numpy as np
import rasterio
import torch
import segmentation_models_pytorch as smp

# Configuration
NUM_CLASSES = 4
TILE_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {
    0: "background",
    1: "building",
    2: "solar_panel",
    3: "swimming_pool"
}

CLASS_COLORS = {
    0: (0, 0, 0),       # Black - background
    1: (255, 128, 0),   # Orange - buildings
    2: (255, 255, 0),   # Yellow - solar
    3: (0, 191, 255),   # Blue - pools
}


def predict_multiclass(
    image_path="data/naip/austin.tif",
    model_path="models/unet_multiclass.pth",
    output_dir="output"
):
    """Run multi-class prediction on a NAIP tile"""
    
    print("="*60)
    print("🔮 Multi-Class Prediction")
    print("="*60)
    print(f"   Device: {DEVICE}")
    print(f"   Image: {image_path}")
    print(f"   Model: {model_path}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Check files exist
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("   Train first: python training/train_multiclass.py")
        return
    
    # Load model
    print("\n📦 Loading model...")
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
    )
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    print("   ✓ Model loaded")
    
    # Load image
    print("\n🖼️ Loading image...")
    with rasterio.open(image_path) as src:
        image = src.read()  # (C, H, W)
        profile = src.profile
        transform = src.transform
    
    C, H, W = image.shape
    print(f"   Shape: {C} channels, {H}x{W}")
    
    # Use RGB only
    rgb = image[:3].astype(np.float32) / 255.0
    
    # Initialize output mask
    output_mask = np.zeros((H, W), dtype=np.uint8)
    
    # Process in tiles for memory efficiency
    print("\n🔄 Running inference...")
    n_tiles = 0
    
    for y in range(0, H, TILE_SIZE):
        for x in range(0, W, TILE_SIZE):
            # Handle edge tiles
            y_end = min(y + TILE_SIZE, H)
            x_end = min(x + TILE_SIZE, W)
            
            # Extract tile
            tile = rgb[:, y:y_end, x:x_end]
            
            # Pad if necessary
            _, th, tw = tile.shape
            if th < TILE_SIZE or tw < TILE_SIZE:
                padded = np.zeros((3, TILE_SIZE, TILE_SIZE), dtype=np.float32)
                padded[:, :th, :tw] = tile
                tile = padded
            
            # Predict
            tile_tensor = torch.tensor(tile, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                pred = model(tile_tensor)
                pred_class = pred.argmax(dim=1)[0].cpu().numpy()
            
            # Store result (handle padding)
            output_mask[y:y_end, x:x_end] = pred_class[:th, :tw]
            n_tiles += 1
    
    print(f"   ✓ Processed {n_tiles} tiles")
    
    # Save outputs
    print("\n💾 Saving outputs...")
    
    # 1. Multi-class mask (numpy)
    np.save(f"{output_dir}/pred_multiclass.npy", output_mask)
    print(f"   ✓ {output_dir}/pred_multiclass.npy")
    
    # 2. Multi-class mask (GeoTIFF)
    profile.update(dtype='uint8', count=1)
    with rasterio.open(f"{output_dir}/pred_multiclass.tif", 'w', **profile) as dst:
        dst.write(output_mask, 1)
    print(f"   ✓ {output_dir}/pred_multiclass.tif")
    
    # 3. Individual class masks
    for cls, name in CLASS_NAMES.items():
        if cls == 0:  # Skip background
            continue
        class_mask = (output_mask == cls).astype(np.uint8)
        np.save(f"{output_dir}/pred_{name}.npy", class_mask)
        print(f"   ✓ {output_dir}/pred_{name}.npy")
    
    # 4. Colored visualization
    colored = np.zeros((H, W, 3), dtype=np.uint8)
    for cls, color in CLASS_COLORS.items():
        colored[output_mask == cls] = color
    
    vis_profile = profile.copy()
    vis_profile.update(dtype='uint8', count=3)
    with rasterio.open(f"{output_dir}/pred_visualization.tif", 'w', **vis_profile) as dst:
        dst.write(colored.transpose(2, 0, 1))
    print(f"   ✓ {output_dir}/pred_visualization.tif")
    
    # Print statistics
    print("\n📊 Prediction Statistics:")
    total_pixels = H * W
    for cls, name in CLASS_NAMES.items():
        count = np.sum(output_mask == cls)
        pct = count / total_pixels * 100
        print(f"   {name}: {count:,} pixels ({pct:.2f}%)")
    
    print("\n✅ Multi-class prediction complete!")
    
    return output_mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-class inference")
    parser.add_argument("--image", default="data/naip/austin.tif", help="Input NAIP image")
    parser.add_argument("--model", default="models/unet_multiclass.pth", help="Model path")
    parser.add_argument("--output", default="output", help="Output directory")
    args = parser.parse_args()
    
    predict_multiclass(args.image, args.model, args.output)
