import os

import numpy as np
import rasterio

IMAGE_PATH = "data/naip/austin.tif"
MASK_PATH = "data/naip/austin_mask.tif"

OUT_IMG = "data/chips/images"
OUT_MASK = "data/chips/masks"

TILE = 512
os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_MASK, exist_ok=True)

with rasterio.open(IMAGE_PATH) as img_src, rasterio.open(MASK_PATH) as mask_src:
    image = img_src.read()
    mask = mask_src.read(1)

count = 0
for y in range(0, image.shape[1], TILE):
    for x in range(0, image.shape[2], TILE):
        img_tile = image[:, y : y + TILE, x : x + TILE]
        mask_tile = mask[y : y + TILE, x : x + TILE]

        if img_tile.shape[1:] != (TILE, TILE):
            continue
        if mask_tile.sum() == 0:
            continue

        np.save(f"{OUT_IMG}/img_{count}.npy", img_tile)
        np.save(f"{OUT_MASK}/mask_{count}.npy", mask_tile)
        count += 1

print(f"Wrote {count} chips to {OUT_IMG} and {OUT_MASK}")
