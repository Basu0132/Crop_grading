# src/data_preprocessing.py
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
import os
import matplotlib.pyplot as plt
import numpy as np

class FruitDataset:
    def __init__(self, data_path, img_size=224, batch_size=32):
        self.data_path = data_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.class_names = None
        
    def get_transforms(self):
        """Define data transformations for training and validation"""
        train_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.RandomHorizontalFlip(0.3),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def create_data_loaders(self):
        """Create PyTorch DataLoaders"""
        train_transform, val_transform = self.get_transforms()
        
        # Load datasets
        train_dataset = datasets.ImageFolder(
            root=os.path.join(self.data_path, 'train'),
            transform=train_transform
        )
        
        val_dataset = datasets.ImageFolder(
            root=os.path.join(self.data_path, 'test'),  # Using test as validation
            transform=val_transform
        )
        
        self.class_names = train_dataset.classes
        print(f"Found {len(train_dataset)} training images")
        print(f"Found {len(val_dataset)} validation images")
        print(f"Classes: {self.class_names}")
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=2
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=2
        )
        
        return train_loader, val_loader
    
    def visualize_batch(self, data_loader, num_images=8):
        """Visualize a batch of images"""
        images, labels = next(iter(data_loader))
        
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(num_images):
            # Denormalize image
            img = images[i].numpy().transpose((1, 2, 0))
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = std * img + mean
            img = np.clip(img, 0, 1)
            
            axes[i].imshow(img)
            axes[i].set_title(f'{self.class_names[labels[i]]}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()

# Test the preprocessing locally
if __name__ == "__main__":
    # Use your local sample path
    dataset = FruitDataset(data_path='data\\results\\sample_fruits', batch_size=8)
    train_loader, val_loader = dataset.create_data_loaders()
    
    print("Visualizing training batch:")
    dataset.visualize_batch(train_loader)