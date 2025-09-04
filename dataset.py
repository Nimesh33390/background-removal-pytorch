# dataset.py
# Defines the Dataset class and data augmentation pipelines
# UPDATED to handle different image and mask file extensions (.jpg vs .png)

import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import os.path # <-- Make sure this is imported

class BackgroundRemovalDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_filename = self.images[idx]
        img_path = os.path.join(self.image_dir, img_filename)

        # --- THIS IS THE FIX ---
        # Get the base filename without the extension (e.g., ".jpg")
        base_filename = os.path.splitext(img_filename)[0]
        # Create the correct mask filename by adding ".png"
        mask_filename = base_filename + ".png"
        mask_path = os.path.join(self.mask_dir, mask_filename)
        # --- END OF FIX ---
        
        # Open as numpy arrays
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        
        # Albumentations expects masks to be 0 or 255, so we normalize after transform
        mask[mask == 255.0] = 1.0

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask.unsqueeze(0) # Add channel dimension to mask

# --- Data Augmentation Pipelines ---
def get_transforms(width, height):
    train_transform = A.Compose([
        A.Resize(height, width),
        A.Rotate(limit=35, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.Resize(height, width),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])
    
    return train_transform, val_transform