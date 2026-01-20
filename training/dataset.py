"""
Datasets for building segmentation and multi-class property feature detection.

Classes for MultiClassDataset:
  0: Background
  1: Building Footprints
  2: Solar Panels
  3: Swimming Pools
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class BuildingDataset(Dataset):
    """Single-class dataset for building segmentation (backward compatible)"""
    
    def __init__(self, image_files, mask_files):
        self.image_files = image_files
        self.mask_files = mask_files

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image = np.load(self.image_files[idx])
        
        # Use RGB only (first 3 channels) if 4-channel
        if image.shape[0] == 4:
            image = image[:3]
        
        image = image.astype(np.float32) / 255.0
        mask = np.load(self.mask_files[idx])

        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32).unsqueeze(0),
        )


class MultiClassDataset(Dataset):
    """
    Multi-class dataset for property feature detection.
    
    Classes:
        0: Background
        1: Building Footprints
        2: Solar Panels
        3: Swimming Pools
    """
    
    CLASSES = {
        0: "background",
        1: "building",
        2: "solar_panel",
        3: "swimming_pool"
    }
    NUM_CLASSES = 4
    
    def __init__(self, image_files, mask_files, use_rgb_only=True, augment=False):
        """
        Args:
            image_files: List of paths to image .npy files
            mask_files: List of paths to mask .npy files
            use_rgb_only: If True, use only RGB channels (ignore NIR)
            augment: If True, apply data augmentation
        """
        self.image_files = image_files
        self.mask_files = mask_files
        self.use_rgb_only = use_rgb_only
        self.augment = augment

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image
        image = np.load(self.image_files[idx]).astype(np.float32)
        
        # Use RGB only if specified
        if self.use_rgb_only and image.shape[0] == 4:
            image = image[:3]
        
        # Normalize to [0, 1]
        image = image / 255.0
        
        # Load mask (values 0-3 for multi-class)
        mask = np.load(self.mask_files[idx]).astype(np.int64)
        
        # Data augmentation
        if self.augment:
            image, mask = self._augment(image, mask)
        
        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.long),  # Long for CrossEntropyLoss
        )
    
    def _augment(self, image, mask):
        """Apply random augmentations"""
        # Random horizontal flip
        if np.random.random() > 0.5:
            image = np.flip(image, axis=2).copy()
            mask = np.flip(mask, axis=1).copy()
        
        # Random vertical flip
        if np.random.random() > 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=0).copy()
        
        # Random 90° rotation
        k = np.random.randint(0, 4)
        if k > 0:
            image = np.rot90(image, k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k).copy()
        
        return image, mask
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced data"""
        total_counts = np.zeros(self.NUM_CLASSES)
        
        for mask_file in self.mask_files:
            mask = np.load(mask_file)
            for cls in range(self.NUM_CLASSES):
                total_counts[cls] += np.sum(mask == cls)
        
        # Inverse frequency weighting
        weights = 1.0 / (total_counts + 1e-6)
        weights = weights / weights.sum() * self.NUM_CLASSES
        
        return torch.tensor(weights, dtype=torch.float32)
