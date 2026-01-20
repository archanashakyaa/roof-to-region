import os

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch

MODEL_PATH = "models/unet_buildings.pth"
IMAGE_PATH = "data/naip/seattle.tif"

os.makedirs("output", exist_ok=True)

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

with rasterio.open(IMAGE_PATH) as src:
    image = src.read()  # (C, H, W)

# Note: this script assumes the input fits in memory and is a single tile.
# For large rasters, add tiling + stitching.
tile = torch.tensor(image / 255.0, dtype=torch.float32).unsqueeze(0)

with torch.no_grad():
    pred = model(tile)[0][0].numpy()

binary = (pred > 0.5).astype("uint8")
np.save("output/pred_mask.npy", binary)
print("Wrote output/pred_mask.npy")
