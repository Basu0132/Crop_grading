# src/capsicum_dataset.py
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import json

class CapsicumDataset(Dataset):
    """Custom dataset for capsicum images with multiple classification tasks"""
    
    def __init__(self, data_dir, transform=None, task='ripeness'):
        """
        Args:
            data_dir (str): Directory with all the images
            transform: Transform to be applied on images
            task (str): 'ripeness', 'quality', or 'both'
        """
        self.data_dir = data_dir
        self.transform = transform
        self.task = task
        self.samples = []
        
        # Define class mappings based on your project requirements
        self.ripeness_classes = ['immature', 'early_mid', 'mid_late', 'mature']
        self.quality_classes = ['healthy', 'spoilt']
        
        self._load_samples()
    
    def _load_samples(self):
        """Load image paths and labels based on directory structure"""
        # Expected directory structure:
        # data_dir/
        #   ├── immature/
        #   ├── early_mid/
        #   ├── mid_late/
        #   ├── mature/
        #   └── spoilt/  (optional, can be mixed with ripeness)
        
        for ripeness_class in self.ripeness_classes:
            class_dir = os.path.join(self.data_dir, ripeness_class)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        
                        # Determine quality (healthy/spoilt) from filename or subdirectory
                        quality = 'healthy'  # Default
                        if 'spoilt' in img_name.lower() or 'rotten' in img_name.lower():
                            quality = 'spoilt'
                        
                        self.samples.append({
                            'image_path': img_path,
                            'ripeness': ripeness_class,
                            'quality': quality,
                            'ripeness_label': self.ripeness_classes.index(ripeness_class),
                            'quality_label': self.quality_classes.index(quality)
                        })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample['image_path']).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        if self.task == 'ripeness':
            return image, sample['ripeness_label']
        elif self.task == 'quality':
            return image, sample['quality_label']
        else:
            # Return both labels for multi-task learning
            return image, (sample['ripeness_label'], sample['quality_label'])
    
    def get_class_distribution(self):
        """Get distribution of classes in dataset"""
        ripeness_dist = {cls: 0 for cls in self.ripeness_classes}
        quality_dist = {cls: 0 for cls in self.quality_classes}
        
        for sample in self.samples:
            ripeness_dist[sample['ripeness']] += 1
            quality_dist[sample['quality']] += 1
        
        return ripeness_dist, quality_dist

class CapsicumDataManager:
    """Manager for capsicum dataset loading and preprocessing"""
    
    def __init__(self, data_path, img_size=224, batch_size=32):
        self.data_path = data_path
        self.img_size = img_size
        self.batch_size = batch_size
        
        # Define transforms for capsicum (similar to fruit dataset)
        self.train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(0.3),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def create_data_loaders(self, task='ripeness'):
        """Create data loaders for specified task"""
        train_dataset = CapsicumDataset(
            os.path.join(self.data_path, 'train'),
            transform=self.train_transform,
            task=task
        )
        
        val_dataset = CapsicumDataset(
            os.path.join(self.data_path, 'val'),
            transform=self.val_transform,
            task=task
        )
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        
        # Get class distribution
        ripeness_dist, quality_dist = train_dataset.get_class_distribution()
        print("\nRipeness Distribution:")
        for cls, count in ripeness_dist.items():
            print(f"  {cls}: {count}")
        
        print("\nQuality Distribution:")
        for cls, count in quality_dist.items():
            print(f"  {cls}: {count}")
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, 
                                 shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, 
                               shuffle=False, num_workers=2)
        
        return train_loader, val_loader, train_dataset.ripeness_classes

    def visualize_dataset(self, num_images=8):
        """Visualize samples from the dataset"""
        dataset = CapsicumDataset(
            os.path.join(self.data_path, 'train'),
            transform=self.train_transform,
            task='ripeness'
        )
        
        loader = DataLoader(dataset, batch_size=num_images, shuffle=True)
        images, labels = next(iter(loader))
        
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        axes = axes.ravel()
        
        for i in range(min(num_images, len(images))):
            img = images[i].numpy().transpose((1, 2, 0))
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = std * img + mean
            img = np.clip(img, 0, 1)
            
            axes[i].imshow(img)
            ripeness_class = dataset.ripeness_classes[labels[i]]
            axes[i].set_title(f'Ripeness: {ripeness_class}', fontsize=12)
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()

# Test with sample structure
if __name__ == "__main__":
    # Create a sample directory structure for testing
    sample_structure = """
    Create this structure for testing:
    data/capsicum_sample/
        train/
            immature/
            early_mid/
            mid_late/
            mature/
        val/
            immature/
            early_mid/
            mid_late/
            mature/
    """
    print("Capsicum Dataset Manager Ready!")
    print("Expected directory structure:")
    print(sample_structure)
    
    # Test if sample data exists
    sample_path = "data/capsicum_sample"
    if os.path.exists(sample_path):
        manager = CapsicumDataManager(sample_path, batch_size=8)
        train_loader, val_loader, class_names = manager.create_data_loaders()
        manager.visualize_dataset()
    else:
        print(f"Sample data not found at {sample_path}")
        print("Please create the directory structure above with your capsicum images")