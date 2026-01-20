import os

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch

MODEL_PATH = "models/unet_buildings.pth"
IMAGE_PATH = "data/naip/austin.tif"  # Use Austin NAIP tile

os.makedirs("output", exist_ok=True)

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,  # RGB only (model trained on 3 channels)
    classes=1,
)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()

with rasterio.open(IMAGE_PATH) as src:
    image = src.read()  # (C, H, W) - should be (4, H, W)
    profile = src.profile  # Save for output georeferencing

# Note: this script assumes the input fits in memory and is a single tile.
# For large rasters, add tiling + stitching.
tile = torch.tensor(image[:3] / 255.0, dtype=torch.float32).unsqueeze(0)  # Use RGB bands only

with torch.no_grad():
    pred = model(tile)[0][0].numpy()

binary = (pred > 0.5).astype("uint8")
np.save("output/pred_mask.npy", binary)
print("Wrote output/pred_mask.npy")
