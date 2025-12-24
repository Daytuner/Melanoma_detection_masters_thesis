"""
dataset.py - HAM10000 Dataset Implementation
=============================================
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Union

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from sklearn.model_selection import train_test_split

# HAM10000 class mapping
LABEL_ENCODING = {
    'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6
}
LABEL_DECODING = {v: k for k, v in LABEL_ENCODING.items()}
CLASS_NAMES = list(LABEL_ENCODING.keys())
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size: int = 224) -> Dict[str, Callable]:
    """Create train and validation transform pipelines."""
    train_transforms = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.RandomRotation(degrees=30),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),

        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    val_transforms = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    return {'train': train_transforms, 'val': val_transforms, 'test': val_transforms}


class HAM10000Dataset(Dataset):
    """Custom PyTorch Dataset for HAM10000 Skin Lesion Classification."""
    
    def __init__(self, csv_path, image_dirs, transform=None, image_ids=None):
        self.csv_path = Path(csv_path)
        self.image_dirs = [Path(d) for d in image_dirs]
        self.transform = transform
        
        self.metadata = pd.read_csv(self.csv_path)
        if image_ids is not None:
            self.metadata = self.metadata[self.metadata['image_id'].isin(image_ids)].reset_index(drop=True)
        
        self.image_paths = self._build_image_paths()
        self._compute_class_weights()
    
    def _build_image_paths(self) -> Dict[str, Path]:
        image_paths = {}
        for image_dir in self.image_dirs:
            if image_dir.exists():
                for img_file in image_dir.iterdir():
                    if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        image_paths[img_file.stem] = img_file
        return image_paths
    
    def _compute_class_weights(self):
        class_counts = self.metadata['dx'].value_counts()
        total = len(self.metadata)
        self.class_weights = {name: total / (len(CLASS_NAMES) * class_counts.get(name, 1)) for name in CLASS_NAMES}
        self.sample_weights = torch.DoubleTensor([self.class_weights[row['dx']] for _, row in self.metadata.iterrows()])
    
    def __len__(self): return len(self.metadata)
    
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        image_id, label_str = row['image_id'], row['dx']
        label = LABEL_ENCODING[label_str]
        
        image_path = self.image_paths.get(image_id)
        if image_path is None:
            raise FileNotFoundError(f"Image not found: {image_id}")
        
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label
    
    def get_class_weights_tensor(self): 
        return torch.FloatTensor([self.class_weights[n] for n in CLASS_NAMES])
    
    @property
    def num_classes(self): return len(CLASS_NAMES)
    
    @property
    def class_names(self): return CLASS_NAMES.copy()


def get_data_splits(csv_path, image_dirs, val_split=0.15, test_split=0.15, batch_size=32, 
                    num_workers=4, image_size=224, random_seed=42):
    """Create train, validation, and test DataLoaders."""
    metadata = pd.read_csv(csv_path)
    all_ids, all_labels = metadata['image_id'].tolist(), metadata['dx'].tolist()
    
    train_val_ids, test_ids, train_val_labels, _ = train_test_split(
        all_ids, all_labels, test_size=test_split, stratify=all_labels, random_state=random_seed)
    
    train_ids, val_ids = train_test_split(
        train_val_ids, test_size=val_split/(1-test_split), stratify=train_val_labels, random_state=random_seed)
    
    print(f"📊 Split: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")
    
    transforms = get_transforms(image_size)
    train_ds = HAM10000Dataset(csv_path, image_dirs, transforms['train'], train_ids)
    val_ds = HAM10000Dataset(csv_path, image_dirs, transforms['val'], val_ids)
    test_ds = HAM10000Dataset(csv_path, image_dirs, transforms['test'], test_ids)
    
    sampler = WeightedRandomSampler(train_ds.sample_weights, len(train_ds), replacement=True)
    
    train_loader = DataLoader(train_ds, batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader


def denormalize(tensor):
    """Denormalize tensor from ImageNet normalization."""
    mean = torch.tensor(IMAGENET_MEAN).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(-1, 1, 1)
    return torch.clamp(tensor * std + mean, 0, 1)
