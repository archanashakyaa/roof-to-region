"""
MULTI-CLASS ROOF-TO-REGION TRAINING NOTEBOOK FOR GOOGLE COLAB
=============================================================

Train a U-Net model to detect:
  - Class 1: Building Footprints 🏠
  - Class 2: Solar Panels ☀️
  - Class 3: Swimming Pools 🏊

Run this notebook cell-by-cell in Google Colab with GPU runtime.
"""

# ============================================
# CELL 1: Setup & Install Dependencies
# ============================================
"""
!pip install -q segmentation-models-pytorch rasterio geopandas planetary-computer pystac-client requests
"""

# ============================================
# CELL 2: Import Libraries
# ============================================
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import rasterio
from rasterio import features
from rasterio.windows import Window
import geopandas as gpd
from shapely.geometry import box
import requests
import planetary_computer
import pystac_client

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================
# CELL 3: Configuration
# ============================================
# Change these for different cities!
CITY = "austin"
BBOX = [-97.75, 30.26, -97.70, 30.30]  # [minlon, minlat, maxlon, maxlat]

# Training config
NUM_CLASSES = 4
BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Class weights (higher = more important for training)
CLASS_WEIGHTS = torch.tensor([0.1, 1.0, 10.0, 10.0], dtype=torch.float32)

print(f"Training for: {CITY.upper()}")
print(f"Device: {DEVICE}")

# ============================================
# CELL 4: Download NAIP Imagery
# ============================================
def download_naip(city, bbox):
    """Download NAIP imagery from Planetary Computer"""
    os.makedirs(f"data/{city}", exist_ok=True)
    output_path = f"data/{city}/{city}.tif"
    
    if os.path.exists(output_path):
        print(f"✅ NAIP already exists: {output_path}")
        return output_path
    
    print(f"🔍 Searching NAIP for {city}...")
    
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
        print("❌ No NAIP found!")
        return None
    
    item = items[0]
    print(f"✅ Found: {item.id}")
    
    href = item.assets["image"].href
    print("📥 Downloading...")
    
    with rasterio.open(href) as src:
        cx, cy = src.width // 2, src.height // 2
        win = Window(col_off=max(0, cx - 2048), row_off=max(0, cy - 2048),
                     width=4096, height=4096)
        data = src.read(window=win)
        transform = src.window_transform(win)
        profile = src.profile.copy()
        profile.update(width=4096, height=4096, transform=transform)
    
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data)
    
    print(f"✅ Saved: {output_path} ({data.shape})")
    return output_path

# Download NAIP
naip_path = download_naip(CITY, BBOX)

# ============================================
# CELL 5: Download Buildings from OSM
# ============================================
def download_osm_features(city, bbox, feature_type):
    """Download features from OpenStreetMap via Overpass API"""
    
    output_path = f"data/{city}/{feature_type}.geojson"
    if os.path.exists(output_path):
        print(f"✅ {feature_type} already exists")
        return output_path
    
    # Get actual NAIP bounds in WGS84 for accurate query
    naip_path = f"data/{city}/{city}.tif"
    with rasterio.open(naip_path) as src:
        naip_bounds = src.bounds
        naip_crs = src.crs
    
    # Convert to WGS84 if needed
    if naip_crs.to_epsg() != 4326:
        from pyproj import Transformer
        transformer = Transformer.from_crs(naip_crs, "EPSG:4326", always_xy=True)
        minx, miny = transformer.transform(naip_bounds.left, naip_bounds.bottom)
        maxx, maxy = transformer.transform(naip_bounds.right, naip_bounds.top)
        query_bbox = [miny, minx, maxy, maxx]  # Overpass format: s,w,n,e
    else:
        query_bbox = [naip_bounds.bottom, naip_bounds.left, naip_bounds.top, naip_bounds.right]
    
    print(f"🔍 Downloading {feature_type} for {city}...")
    print(f"   Query bounds: {query_bbox}")
    
    # Build Overpass query based on feature type
    if feature_type == "buildings":
        query = f"""
        [out:json][timeout:120];
        (way["building"]({query_bbox[0]},{query_bbox[1]},{query_bbox[2]},{query_bbox[3]}););
        out body; >; out skel qt;
        """
    elif feature_type == "pools":
        query = f"""
        [out:json][timeout:120];
        (way["leisure"="swimming_pool"]({query_bbox[0]},{query_bbox[1]},{query_bbox[2]},{query_bbox[3]}););
        out body; >; out skel qt;
        """
    elif feature_type == "solar":
        query = f"""
        [out:json][timeout:120];
        (way["generator:source"="solar"]({query_bbox[0]},{query_bbox[1]},{query_bbox[2]},{query_bbox[3]}););
        out body; >; out skel qt;
        """
    
    # Query Overpass
    url = "https://overpass-api.de/api/interpreter"
    for attempt in range(3):
        try:
            response = requests.post(url, data={"data": query}, timeout=180)
            if response.status_code == 200:
                data = response.json()
                break
            time.sleep(10)
        except:
            time.sleep(10)
    else:
        print(f"❌ Failed to download {feature_type}")
        return None
    
    # Convert to GeoJSON
    elements = data.get("elements", [])
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in elements if e["type"] == "node"}
    
    features_list = []
    for elem in elements:
        if elem["type"] == "way" and "nodes" in elem:
            coords = [nodes[n] for n in elem["nodes"] if n in nodes]
            if len(coords) >= 4:
                features_list.append({
                    "type": "Feature",
                    "properties": {"class": feature_type},
                    "geometry": {"type": "Polygon", "coordinates": [coords]}
                })
    
    geojson = {"type": "FeatureCollection", "features": features_list}
    with open(output_path, "w") as f:
        json.dump(geojson, f)
    
    print(f"✅ Downloaded {len(features_list)} {feature_type}")
    return output_path

# Download all feature types
buildings_path = download_osm_features(CITY, BBOX, "buildings")
pools_path = download_osm_features(CITY, BBOX, "pools")
solar_path = download_osm_features(CITY, BBOX, "solar")

# ============================================
# CELL 6: Create Multi-Class Mask
# ============================================
def create_multiclass_mask(city):
    """Create multi-class raster mask"""
    naip_path = f"data/{city}/{city}.tif"
    output_path = f"data/{city}/mask.tif"
    
    with rasterio.open(naip_path) as src:
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        height, width = src.height, src.width
        bounds = src.bounds
    
    mask = np.zeros((height, width), dtype=np.uint8)
    bbox_poly = box(bounds.left, bounds.bottom, bounds.right, bounds.top)
    
    # Class 1: Buildings
    buildings_path = f"data/{city}/buildings.geojson"
    if os.path.exists(buildings_path):
        gdf = gpd.read_file(buildings_path)
        if len(gdf) > 0:
            if gdf.crs != crs:
                gdf = gdf.to_crs(crs)
            gdf = gdf[gdf.intersects(bbox_poly)]
            if len(gdf) > 0:
                shapes = [(g, 1) for g in gdf.geometry if g is not None and g.is_valid]
                if shapes:
                    features.rasterize(shapes, out=mask, transform=transform)
                    print(f"✅ Buildings: {len(shapes)} polygons → {(mask==1).sum():,} pixels")
    
    # Class 2: Solar panels
    solar_path = f"data/{city}/solar.geojson"
    if os.path.exists(solar_path):
        gdf = gpd.read_file(solar_path)
        if len(gdf) > 0:
            if gdf.crs != crs:
                gdf = gdf.to_crs(crs)
            gdf = gdf[gdf.intersects(bbox_poly)]
            if len(gdf) > 0:
                shapes = [(g, 2) for g in gdf.geometry if g is not None and g.is_valid]
                if shapes:
                    features.rasterize(shapes, out=mask, transform=transform)
                    print(f"✅ Solar: {len(shapes)} polygons → {(mask==2).sum():,} pixels")
    
    # Class 3: Pools
    pools_path = f"data/{city}/pools.geojson"
    if os.path.exists(pools_path):
        gdf = gpd.read_file(pools_path)
        if len(gdf) > 0:
            if gdf.crs != crs:
                gdf = gdf.to_crs(crs)
            gdf = gdf[gdf.intersects(bbox_poly)]
            if len(gdf) > 0:
                shapes = [(g, 3) for g in gdf.geometry if g is not None and g.is_valid]
                if shapes:
                    features.rasterize(shapes, out=mask, transform=transform)
                    print(f"✅ Pools: {len(shapes)} polygons → {(mask==3).sum():,} pixels")
    
    # Save mask
    profile.update(dtype='uint8', count=1)
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(mask, 1)
    
    print(f"\n📊 Mask distribution:")
    for c in range(4):
        pct = (mask == c).sum() / mask.size * 100
        print(f"   Class {c}: {pct:.2f}%")
    
    return output_path

mask_path = create_multiclass_mask(CITY)

# ============================================
# CELL 7: Create Training Chips
# ============================================
def create_chips(city, chip_size=512, min_feature_ratio=0.001):
    """Create training chips"""
    os.makedirs(f"data/{city}/chips/images", exist_ok=True)
    os.makedirs(f"data/{city}/chips/masks", exist_ok=True)
    
    with rasterio.open(f"data/{city}/{city}.tif") as src:
        image = src.read()
    with rasterio.open(f"data/{city}/mask.tif") as src:
        mask = src.read(1)
    
    _, H, W = image.shape
    chip_count = 0
    
    for y in range(0, H - chip_size + 1, chip_size):
        for x in range(0, W - chip_size + 1, chip_size):
            img_chip = image[:, y:y+chip_size, x:x+chip_size]
            mask_chip = mask[y:y+chip_size, x:x+chip_size]
            
            # Skip chips with too few features
            feature_ratio = np.sum(mask_chip > 0) / (chip_size * chip_size)
            if feature_ratio < min_feature_ratio:
                continue
            
            np.save(f"data/{city}/chips/images/chip_{chip_count:04d}.npy", img_chip)
            np.save(f"data/{city}/chips/masks/chip_{chip_count:04d}.npy", mask_chip)
            chip_count += 1
    
    print(f"✅ Created {chip_count} training chips")
    return chip_count

num_chips = create_chips(CITY)

# ============================================
# CELL 8: Dataset Class
# ============================================
class MultiClassDataset(Dataset):
    def __init__(self, image_files, mask_files, augment=True):
        self.image_files = image_files
        self.mask_files = mask_files
        self.augment = augment
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        image = np.load(self.image_files[idx])[:3].astype(np.float32) / 255.0
        mask = np.load(self.mask_files[idx]).astype(np.int64)
        
        if self.augment and np.random.random() > 0.5:
            image = np.flip(image, axis=2).copy()
            mask = np.flip(mask, axis=1).copy()
        if self.augment and np.random.random() > 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=0).copy()
        
        return torch.tensor(image), torch.tensor(mask)

# ============================================
# CELL 9: Setup Data Loaders
# ============================================
import glob

# Collect all chips
image_files = sorted(glob.glob(f"data/{CITY}/chips/images/*.npy"))
mask_files = sorted(glob.glob(f"data/{CITY}/chips/masks/*.npy"))

print(f"Found {len(image_files)} chips")

# Split train/val
n_train = int(0.8 * len(image_files))
train_ds = MultiClassDataset(image_files[:n_train], mask_files[:n_train], augment=True)
val_ds = MultiClassDataset(image_files[n_train:], mask_files[n_train:], augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training: {len(train_ds)} chips")
print(f"Validation: {len(val_ds)} chips")

# ============================================
# CELL 10: Create Model & Training Setup
# ============================================
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=NUM_CLASSES,
).to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE))
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# ============================================
# CELL 11: Training Loop
# ============================================
best_loss = float('inf')

for epoch in range(EPOCHS):
    # Training
    model.train()
    train_loss = 0
    for images, masks in train_loader:
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    
    train_loss /= len(train_loader)
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    scheduler.step(val_loss)
    
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")
    
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), f"unet_multiclass_{CITY}.pth")
        print(f"   ✓ Saved best model")

print(f"\n✅ Training complete! Best val loss: {best_loss:.4f}")

# ============================================
# CELL 12: Download Model
# ============================================
from google.colab import files
files.download(f"unet_multiclass_{CITY}.pth")

# ============================================
# CELL 13 (OPTIONAL): Fine-tune on New City
# ============================================
"""
To add a new city:

1. Change CITY and BBOX:
   CITY = "houston"
   BBOX = [-95.38, 29.74, -95.33, 29.78]

2. Run cells 4-7 to download & process new city data

3. Load existing model:
   model.load_state_dict(torch.load("unet_multiclass_austin.pth"))

4. Lower learning rate for fine-tuning:
   LR = 5e-5

5. Run training cell (11) again

6. Download updated model
"""
