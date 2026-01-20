# 🏠 Roof-to-Region: Fine-tune Model on New City (Google Colab)
# 
# This notebook fine-tunes your existing Austin model on a new city.
# Upload your unet_buildings.pth before running!

#%% [markdown]
# ## Step 0: Setup (Run First!)

#%%
# Enable GPU: Runtime → Change runtime type → GPU (T4)
import torch
print(f"GPU: {torch.cuda.is_available()}")

#%%
!pip install -q rasterio geopandas segmentation-models-pytorch pystac-client planetary-computer

#%% [markdown]
# ## Step 1: Upload Your Trained Model
# 
# Run this cell and upload `unet_buildings.pth`:

#%%
from google.colab import files
import os

os.makedirs("models", exist_ok=True)

print("📤 Upload your unet_buildings.pth file:")
uploaded = files.upload()

for filename in uploaded.keys():
    os.rename(filename, "models/unet_buildings.pth")
    print(f"✅ Saved as models/unet_buildings.pth")

#%% [markdown]
# ## Step 2: Choose New City

#%%
# ========================================
# 🔧 CHANGE THIS TO YOUR NEXT CITY:
# ========================================
CITY = "houston"  # Options: houston, dallas, los_angeles, seattle, phoenix, etc.
# ========================================

CITIES = {
    "houston": {"bbox": [-95.38, 29.74, -95.33, 29.78], "state": "TX"},
    "dallas": {"bbox": [-96.82, 32.76, -96.77, 32.80], "state": "TX"},
    "los_angeles": {"bbox": [-118.26, 34.04, -118.21, 34.08], "state": "CA"},
    "san_francisco": {"bbox": [-122.42, 37.77, -122.37, 37.81], "state": "CA"},
    "seattle": {"bbox": [-122.35, 47.60, -122.30, 47.64], "state": "WA"},
    "phoenix": {"bbox": [-112.09, 33.44, -112.04, 33.48], "state": "AZ"},
    "denver": {"bbox": [-104.99, 39.73, -104.94, 39.77], "state": "CO"},
    "chicago": {"bbox": [-87.65, 41.87, -87.60, 41.91], "state": "IL"},
    "miami": {"bbox": [-80.21, 25.76, -80.16, 25.80], "state": "FL"},
    "atlanta": {"bbox": [-84.40, 33.74, -84.35, 33.78], "state": "GA"},
    "new_york": {"bbox": [-74.01, 40.71, -73.96, 40.75], "state": "NY"},
    "boston": {"bbox": [-71.08, 42.35, -71.03, 42.39], "state": "MA"},
}

city_info = CITIES[CITY]
print(f"🏙️ Selected: {CITY.upper()}, {city_info['state']}")
print(f"📍 Bbox: {city_info['bbox']}")

#%% [markdown]
# ## Step 3: Download NAIP Imagery

#%%
import planetary_computer
import pystac_client
import rasterio
from rasterio.windows import Window

os.makedirs(f"data/{CITY}", exist_ok=True)

bbox = city_info["bbox"]
print(f"🔍 Searching NAIP for {CITY}...")

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

items = list(catalog.search(
    collections=["naip"], bbox=bbox,
    datetime="2020-01-01/2023-12-31", max_items=1
).items())

item = items[0]
print(f"✅ Found: {item.id}")

with rasterio.open(item.assets["image"].href) as src:
    cx, cy = src.width // 2, src.height // 2
    win = Window(cx-2048, cy-2048, 4096, 4096)
    data = src.read(window=win)
    profile = src.profile.copy()
    profile.update(width=4096, height=4096, transform=src.window_transform(win))

naip_path = f"data/{CITY}/{CITY}.tif"
with rasterio.open(naip_path, "w", **profile) as dst:
    dst.write(data)

print(f"✅ NAIP saved: {data.shape}")

#%% [markdown]
# ## Step 4: Download Buildings

#%%
import json
import requests

bbox = city_info["bbox"]
overpass_bbox = f"{bbox[1]},{bbox[0]},{bbox[3]},{bbox[2]}"

query = f"""
[out:json][timeout:300];
(way["building"]({overpass_bbox}););
out body; >; out skel qt;
"""

print(f"📥 Downloading buildings for {CITY}...")
response = requests.post("https://overpass-api.de/api/interpreter", 
                        data={"data": query}, timeout=600)
osm_data = response.json()

nodes = {e["id"]: (e["lon"], e["lat"]) for e in osm_data["elements"] if e["type"] == "node"}
features = []
for e in osm_data["elements"]:
    if e["type"] == "way" and "nodes" in e:
        coords = [nodes[n] for n in e["nodes"] if n in nodes]
        if len(coords) >= 4:
            if coords[0] != coords[-1]: coords.append(coords[0])
            features.append({"type": "Feature", 
                           "geometry": {"type": "Polygon", "coordinates": [coords]}, 
                           "properties": {}})

buildings_path = f"data/{CITY}/{CITY}_buildings.geojson"
with open(buildings_path, "w") as f:
    json.dump({"type": "FeatureCollection", "features": features}, f)

print(f"✅ Downloaded {len(features)} buildings")

#%% [markdown]
# ## Step 5: Create Training Chips

#%%
import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from shapely.geometry import box

os.makedirs(f"data/{CITY}/chips/images", exist_ok=True)
os.makedirs(f"data/{CITY}/chips/masks", exist_ok=True)

with rasterio.open(naip_path) as src:
    transform, crs = src.transform, src.crs
    h, w, bounds = src.height, src.width, src.bounds
    image = src.read()

buildings = gpd.read_file(buildings_path).to_crs(crs)
buildings = buildings[buildings.intersects(box(*bounds))]
mask = rasterize([(g, 1) for g in buildings.geometry], (h, w), transform=transform, fill=0, dtype=np.uint8)

print(f"✅ Mask: {mask.sum()} building pixels")

# Create chips
count = 0
for y in range(0, h, 512):
    for x in range(0, w, 512):
        img_tile = image[:, y:y+512, x:x+512]
        mask_tile = mask[y:y+512, x:x+512]
        if img_tile.shape[1:] == (512, 512) and mask_tile.sum() > 0:
            np.save(f"data/{CITY}/chips/images/{CITY}_{count}.npy", img_tile)
            np.save(f"data/{CITY}/chips/masks/{CITY}_{count}.npy", mask_tile)
            count += 1

print(f"✅ Created {count} chips for {CITY}")

#%% [markdown]
# ## Step 6: Fine-tune Model 🚀

#%%
import glob
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader

class BuildingDataset(Dataset):
    def __init__(self, imgs, masks):
        self.imgs, self.masks = imgs, masks
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        return (torch.tensor(np.load(self.imgs[i])[:3]/255.0, dtype=torch.float32),
                torch.tensor(np.load(self.masks[i]), dtype=torch.float32).unsqueeze(0))

# Load new city chips
image_files = sorted(glob.glob(f"data/{CITY}/chips/images/*.npy"))
mask_files = sorted(glob.glob(f"data/{CITY}/chips/masks/*.npy"))
print(f"📊 Training chips: {len(image_files)}")

loader = DataLoader(BuildingDataset(image_files, mask_files), batch_size=8, shuffle=True)

# Load EXISTING model and fine-tune
device = torch.device("cuda")
model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load("models/unet_buildings.pth", map_location="cpu"))
model = model.to(device)
print("✅ Loaded existing model (Austin trained)")

loss_fn = smp.losses.DiceLoss(mode="binary")
optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)  # Lower LR for fine-tuning

# Fine-tune for 10 epochs
EPOCHS = 10
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for imgs, masks in loader:
        pred = model(imgs.to(device))
        loss = loss_fn(pred, masks.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{EPOCHS}: Loss = {total_loss/len(loader):.4f}")

print(f"\n✅ Fine-tuning complete! Model now trained on: Austin + {CITY.upper()}")

#%% [markdown]
# ## Step 7: Save & Download Updated Model

#%%
# Save model
model_path = f"models/unet_buildings_v2_{CITY}.pth"
torch.save(model.state_dict(), model_path)
print(f"✅ Saved: {model_path}")

# Download
from google.colab import files
files.download(model_path)

print(f"\n📥 Downloading model...")
print(f"   Save as: roof_to_region/models/unet_buildings.pth")

#%% [markdown]
# ## ✅ Done!
# 
# Your model is now trained on **Austin + {CITY}**.
# 
# Next steps:
# 1. Download the model
# 2. Replace `models/unet_buildings.pth` on your laptop
# 3. Run this notebook again with a NEW city
# 4. Repeat until you've covered all desired cities!
