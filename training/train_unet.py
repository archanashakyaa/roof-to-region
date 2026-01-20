import glob
import os

import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from training.dataset import BuildingDataset

image_files = sorted(glob.glob("data/chips/images/*.npy"))
mask_files = sorted(glob.glob("data/chips/masks/*.npy"))

if len(image_files) == 0:
    raise RuntimeError("No training chips found. Run etl/chip_images.py first.")

os.makedirs("models", exist_ok=True)

dataset = BuildingDataset(image_files, mask_files)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,
)

loss_fn = smp.losses.DiceLoss(mode="binary")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

model.train()
for epoch in range(10):
    for imgs, masks in loader:
        preds = model(imgs)
        loss = loss_fn(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch}: Loss = {loss.item():.4f}")

torch.save(model.state_dict(), "models/unet_buildings.pth")
print("Saved model to models/unet_buildings.pth")
