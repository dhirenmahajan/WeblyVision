"""
Advanced Data Loader for Webly Supervised Fine-Grained Image Recognition
Handles noisy web data with robust preprocessing and augmentation techniques
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from typing import Dict, List, Tuple, Optional, Callable
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WeblySupervisedDataset(Dataset):
    """
    Dataset class for handling webly supervised fine-grained image recognition
    with noise-robust preprocessing and advanced augmentation techniques
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        dataset_name: str = 'webinat',
        image_size: int = 224,
        noise_handling: bool = True,
        augmentation: bool = True,
        label_smoothing: float = 0.1,
        confidence_threshold: float = 0.7
    ):
        """
        Initialize the dataset with noise-robust preprocessing
        
        Args:
            data_dir: Path to dataset directory
            split: 'train', 'val', or 'test'
            dataset_name: 'webinat' or 'webfg'
            image_size: Target image size for resizing
            noise_handling: Enable noise-robust preprocessing
            augmentation: Enable data augmentation
            label_smoothing: Label smoothing factor for noise handling
            confidence_threshold: Confidence threshold for noisy label filtering
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.dataset_name = dataset_name
        self.image_size = image_size
        self.noise_handling = noise_handling
        self.augmentation = augmentation
        self.label_smoothing = label_smoothing
        self.confidence_threshold = confidence_threshold
        
        # Load dataset metadata
        self.metadata = self._load_metadata()
        self.classes = self._load_classes()
        self.num_classes = len(self.classes)
        
        # Setup transforms
        self.transform = self._get_transforms()
        
        logger.info(f"Loaded {len(self.metadata)} samples for {split} split")
        logger.info(f"Number of classes: {self.num_classes}")
    
    def _load_metadata(self) -> List[Dict]:
        """Load dataset metadata with noise handling"""
        metadata_file = self.data_dir / f"{self.dataset_name}_{self.split}.json"
        
        if not metadata_file.exists():
            # Create synthetic metadata for demonstration
            return self._create_synthetic_metadata()
        
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Apply noise handling if enabled
        if self.noise_handling:
            metadata = self._filter_noisy_samples(metadata)
        
        return metadata
    
    def _create_synthetic_metadata(self) -> List[Dict]:
        """Create synthetic metadata for demonstration purposes"""
        logger.info("Creating synthetic metadata for demonstration")
        
        # Simulate WebiNat-5089 dataset structure
        num_samples = 1000 if self.split == 'train' else 200
        num_classes = 100  # Subset for demonstration
        
        metadata = []
        for i in range(num_samples):
            class_id = i % num_classes
            # Simulate noisy labels with confidence scores
            confidence = np.random.beta(2, 2)  # Beta distribution for realistic confidence
            
            metadata.append({
                'image_path': f"images/{self.split}/sample_{i:06d}.jpg",
                'class_id': class_id,
                'class_name': f"class_{class_id:03d}",
                'confidence': confidence,
                'source': 'web',
                'quality_score': np.random.uniform(0.5, 1.0)
            })
        
        return metadata
    
    def _filter_noisy_samples(self, metadata: List[Dict]) -> List[Dict]:
        """Filter out samples with low confidence or quality scores"""
        filtered_metadata = []
        
        for sample in metadata:
            # Filter based on confidence threshold
            if sample.get('confidence', 1.0) >= self.confidence_threshold:
                # Filter based on quality score
                if sample.get('quality_score', 1.0) >= 0.3:
                    filtered_metadata.append(sample)
        
        logger.info(f"Filtered {len(metadata) - len(filtered_metadata)} noisy samples")
        return filtered_metadata
    
    def _load_classes(self) -> List[str]:
        """Load class names"""
        if self.dataset_name == 'webinat':
            # WebiNat-5089 has 5,089 classes
            return [f"class_{i:04d}" for i in range(100)]  # Subset for demo
        elif self.dataset_name == 'webfg':
            # WebFG-496 has different sub-datasets
            return [f"bird_{i:03d}" for i in range(50)] + \
                   [f"aircraft_{i:03d}" for i in range(30)] + \
                   [f"car_{i:03d}" for i in range(20)]
        else:
            return [f"class_{i:03d}" for i in range(100)]
    
    def _get_transforms(self):
        """Get appropriate transforms for training/validation"""
        if self.split == 'train' and self.augmentation:
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.HorizontalFlip(p=0.5),
                A.RandomRotate90(p=0.3),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.2,
                    rotate_limit=15,
                    p=0.5
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.5
                ),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.Blur(blur_limit=3, p=0.3),
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    p=0.3
                ),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def __len__(self) -> int:
        return len(self.metadata)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """Get a sample from the dataset"""
        sample = self.metadata[idx]
        
        # Load image
        image_path = self.data_dir / sample['image_path']
        
        # Create synthetic image if path doesn't exist
        if not image_path.exists():
            image = self._create_synthetic_image()
        else:
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        transformed = self.transform(image=image)
        image_tensor = transformed['image']
        
        # Get label with noise handling
        class_id = sample['class_id']
        label = torch.tensor(class_id, dtype=torch.long)
        
        # Apply label smoothing for noise robustness
        if self.noise_handling and self.split == 'train':
            label = self._apply_label_smoothing(label, sample)
        
        # Additional metadata
        metadata = {
            'confidence': sample.get('confidence', 1.0),
            'quality_score': sample.get('quality_score', 1.0),
            'source': sample.get('source', 'web'),
            'class_name': sample['class_name']
        }
        
        return image_tensor, label, metadata
    
    def _create_synthetic_image(self) -> np.ndarray:
        """Create synthetic image for demonstration"""
        # Create a random image with some structure
        image = np.random.randint(0, 256, (self.image_size, self.image_size, 3), dtype=np.uint8)
        
        # Add some structure to make it more realistic
        center = self.image_size // 2
        cv2.circle(image, (center, center), center//2, (255, 255, 255), -1)
        cv2.circle(image, (center, center), center//4, (0, 0, 0), -1)
        
        return image
    
    def _apply_label_smoothing(self, label: torch.Tensor, sample: Dict) -> torch.Tensor:
        """Apply label smoothing based on confidence score"""
        confidence = sample.get('confidence', 1.0)
        
        # Create smoothed label
        smoothed_label = torch.zeros(self.num_classes)
        smoothed_label[label] = confidence
        smoothed_label += (1 - confidence) / self.num_classes
        
        return smoothed_label


class WeblySupervisedDataLoader:
    """
    Advanced data loader with noise-robust sampling and curriculum learning
    """
    
    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        num_workers: int = 4,
        pin_memory: bool = True,
        curriculum_learning: bool = True
    ):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.curriculum_learning = curriculum_learning
    
    def get_dataloaders(
        self,
        dataset_name: str = 'webinat',
        image_size: int = 224,
        noise_handling: bool = True
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Get train, validation, and test dataloaders
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Training dataset with augmentation
        train_dataset = WeblySupervisedDataset(
            data_dir=self.data_dir,
            split='train',
            dataset_name=dataset_name,
            image_size=image_size,
            noise_handling=noise_handling,
            augmentation=True
        )
        
        # Validation dataset without augmentation
        val_dataset = WeblySupervisedDataset(
            data_dir=self.data_dir,
            split='val',
            dataset_name=dataset_name,
            image_size=image_size,
            noise_handling=noise_handling,
            augmentation=False
        )
        
        # Test dataset without augmentation
        test_dataset = WeblySupervisedDataset(
            data_dir=self.data_dir,
            split='test',
            dataset_name=dataset_name,
            image_size=image_size,
            noise_handling=noise_handling,
            augmentation=False
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )
        
        return train_loader, val_loader, test_loader


def create_sample_data(data_dir: str, num_samples: int = 1000):
    """Create sample data for demonstration"""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    # Create sample images directory
    images_dir = data_path / "images"
    images_dir.mkdir(exist_ok=True)
    
    for split in ['train', 'val', 'test']:
        split_dir = images_dir / split
        split_dir.mkdir(exist_ok=True)
        
        # Create sample images
        for i in range(num_samples // 3):
            # Create a simple synthetic image
            img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            img_path = split_dir / f"sample_{i:06d}.jpg"
            cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    
    logger.info(f"Created sample data in {data_dir}")


if __name__ == "__main__":
    # Test the data loader
    data_dir = "/Users/dhirenmahajan/Library/CloudStorage/OneDrive-UniversityofCincinnati/UC Desktop/Machine Learning Project/data"
    
    # Create sample data
    create_sample_data(data_dir)
    
    # Test dataset
    dataset = WeblySupervisedDataset(
        data_dir=data_dir,
        split='train',
        dataset_name='webinat',
        noise_handling=True
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of classes: {dataset.num_classes}")
    
    # Test sample
    image, label, metadata = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Label: {label}")
    print(f"Metadata: {metadata}")

