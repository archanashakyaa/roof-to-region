"""
Multi-class U-Net Training Script

Train a U-Net model for semantic segmentation of:
  - Class 0: Background
  - Class 1: Buildings
  - Class 2: Solar Panels
  - Class 3: Swimming Pools

Uses CrossEntropyLoss with class weights to handle imbalanced classes.
"""
import os
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from dataset import MultiClassDataset

# ============================================
# Configuration
# ============================================
NUM_CLASSES = 4
BATCH_SIZE = 4
EPOCHS = 50
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
CHIPS_DIR = "data/chips_multiclass"
MODEL_PATH = "models/unet_multiclass.pth"

# Class weights (adjust based on your data)
# Higher weights for rare classes (solar, pools)
CLASS_WEIGHTS = torch.tensor([0.1, 1.0, 5.0, 5.0], dtype=torch.float32)


def get_multiclass_data(cities=None):
    """Collect image/mask pairs from multiple cities"""
    
    if cities is None:
        # Auto-detect cities with multi-class chips
        cities = []
        if os.path.exists(CHIPS_DIR):
            for d in os.listdir(CHIPS_DIR):
                if os.path.isdir(os.path.join(CHIPS_DIR, d)):
                    cities.append(d)
    
    if not cities:
        print(f"❌ No chip directories found in {CHIPS_DIR}")
        return [], []
    
    print(f"📁 Loading data from cities: {cities}")
    
    image_files = []
    mask_files = []
    
    for city in cities:
        img_dir = f"{CHIPS_DIR}/{city}/images"
        mask_dir = f"{CHIPS_DIR}/{city}/masks"
        
        if not os.path.exists(img_dir):
            print(f"   ⚠️ Skipping {city}: no images found")
            continue
        
        imgs = sorted(glob.glob(f"{img_dir}/*.npy"))
        masks = sorted(glob.glob(f"{mask_dir}/*.npy"))
        
        if len(imgs) != len(masks):
            print(f"   ⚠️ Skipping {city}: image/mask count mismatch")
            continue
        
        image_files.extend(imgs)
        mask_files.extend(masks)
        print(f"   ✓ {city}: {len(imgs)} chips")
    
    print(f"   Total: {len(image_files)} chips")
    return image_files, mask_files


def train_multiclass():
    """Train multi-class segmentation model"""
    
    print("="*60)
    print("🧠 Multi-Class U-Net Training")
    print("="*60)
    print(f"   Device: {DEVICE}")
    print(f"   Classes: {NUM_CLASSES} (bg, building, solar, pool)")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Learning Rate: {LR}")
    
    # Load data
    image_files, mask_files = get_multiclass_data()
    
    if len(image_files) == 0:
        print("\n❌ No training data found!")
        print("   Run the following first:")
        print("   1. python scripts/download_pools_osm.py --city austin")
        print("   2. python scripts/download_solar_osm.py --city austin")
        print("   3. python etl/rasterize_multiclass.py --city austin")
        print("   4. python etl/chip_multiclass.py --city austin")
        return
    
    # Create dataset
    dataset = MultiClassDataset(
        image_files, 
        mask_files,
        use_rgb_only=True,
        augment=True
    )
    
    # Calculate class weights from data
    print("\n📊 Calculating class weights...")
    class_weights = dataset.get_class_weights()
    print(f"   Weights: {class_weights.tolist()}")
    
    # Train/val split (80/20)
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"\n📈 Training: {len(train_ds)} samples")
    print(f"📉 Validation: {len(val_ds)} samples")
    
    # Create model
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES,  # 4 classes
    ).to(DEVICE)
    
    # Loss function with class weights
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    os.makedirs("models", exist_ok=True)
    best_val_loss = float('inf')
    
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0
        
        for images, masks in train_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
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
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Calculate mIoU on validation
        miou = calculate_miou(model, val_loader, NUM_CLASSES, DEVICE)
        
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"mIoU: {miou:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"   ✓ Saved best model (val_loss: {val_loss:.4f})")
    
    print("\n" + "="*60)
    print(f"✅ Training complete!")
    print(f"   Best model saved: {MODEL_PATH}")
    print("="*60)


def calculate_miou(model, dataloader, num_classes, device):
    """Calculate mean Intersection over Union"""
    model.eval()
    
    intersection = torch.zeros(num_classes)
    union = torch.zeros(num_classes)
    
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            
            for cls in range(num_classes):
                pred_cls = (preds == cls)
                mask_cls = (masks == cls)
                
                intersection[cls] += (pred_cls & mask_cls).sum().item()
                union[cls] += (pred_cls | mask_cls).sum().item()
    
    iou = intersection / (union + 1e-6)
    miou = iou.mean().item()
    
    return miou


if __name__ == "__main__":
    train_multiclass()
