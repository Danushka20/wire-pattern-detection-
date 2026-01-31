import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from PIL import Image

class WireDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size=512, is_train=True):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.img_size = img_size
        self.is_train = is_train
        self.images = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.images)

    def transform(self, image, mask):
        # 1. Resize (Both)
        image = TF.resize(image, (self.img_size, self.img_size))
        mask = TF.resize(mask, (self.img_size, self.img_size))

        if self.is_train:
            # 2. Random horizontal flipping (Both)
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)

            # 3. Random vertical flipping (Both)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

            # 4. Random rotation (Both)
            angle = random.uniform(-35, 35)
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
            
            # 5. Color Jitter (Image only)
            if random.random() > 0.5:
                brightness = random.uniform(0.8, 1.2)
                contrast = random.uniform(0.8, 1.2)
                image = TF.adjust_brightness(image, brightness)
                image = TF.adjust_contrast(image, contrast)

        # 6. Transform to tensor (Both)
        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)

        # 7. Normalize (Image only)
        # Prevents the "shape mismatch" error during training
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # 8. Binarize mask (Mask only)
        mask = (mask > 0.5).float()

        return image, mask

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.images[idx])
        mask_name = os.path.splitext(self.images[idx])[0] + ".png"
        mask_path = os.path.join(self.masks_dir, mask_name)
        
        image = Image.open(img_path).convert("RGB")
        
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert("L")
        else:
            mask = Image.new("L", image.size, 0)

        image, mask = self.transform(image, mask)

        return image, mask

# Compatibility helpers (no-op now as logic moved to Dataset class)
def get_train_transform(img_size=512): return None
def get_val_transform(img_size=512): return None
