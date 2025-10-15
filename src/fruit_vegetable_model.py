# src/fruit_vegetable_model.py
"""
ADAPTED FOR FRUIT AND VEGETABLE DATASET
This dataset has 36 classes including bell pepper - perfect for your project!
"""

import torch
import torch.nn as nn
from torchvision import transforms, models, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
import json
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

class FruitVegetableClassifier:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.class_names = []
        self.history = {
            'train_loss': [], 'train_acc': [], 
            'val_loss': [], 'val_acc': []
        }
    
    def setup_data(self, data_path, batch_size=32, img_size=224):
        """Setup data loaders for fruit and vegetable dataset"""
        print("Setting up Fruit and Vegetable dataset...")
        
        # Data transformations
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(0.3),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load datasets - this dataset has train/test split
        train_dataset = datasets.ImageFolder(
            root=os.path.join(data_path, 'train'),
            transform=train_transform
        )
        
        val_dataset = datasets.ImageFolder(
            root=os.path.join(data_path, 'test'),
            transform=val_transform
        )
        
        self.class_names = train_dataset.classes
        print(f"Found {len(self.class_names)} classes: {self.class_names}")
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        
        # Show class distribution
        self._analyze_class_distribution(train_dataset, val_dataset)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=2
        )
        
        return train_loader, val_loader
    
    def _analyze_class_distribution(self, train_dataset, val_dataset):
        """Analyze and display class distribution"""
        train_counts = {cls: 0 for cls in self.class_names}
        val_counts = {cls: 0 for cls in self.class_names}
        
        for _, label in train_dataset.samples:
            train_counts[self.class_names[label]] += 1
        
        for _, label in val_dataset.samples:
            val_counts[self.class_names[label]] += 1
        
        print("\nClass Distribution:")
        print("Class".ljust(20) + "Train".ljust(10) + "Val".ljust(10))
        print("-" * 40)
        for cls in self.class_names:
            print(f"{cls.ljust(20)}{str(train_counts[cls]).ljust(10)}{str(val_counts[cls]).ljust(10)}")
    
    def create_model(self, num_classes):
        """Create ResNet18 model with transfer learning"""
        model = models.resnet18(pretrained=True)
        
        # Freeze early layers for transfer learning
        for param in list(model.parameters())[:-30]:  # Unfreeze more layers
            param.requires_grad = False
        
        # Replace the final layer
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        model = model.to(self.device)
        
        print(f"Created ResNet18 model for {num_classes} classes")
        print(f"Device: {self.device}")
        
        return model
    
    def train_model(self, train_loader, val_loader, num_epochs=20, learning_rate=0.001):
        """Train the model"""
        self.model = self.create_model(len(self.class_names))
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()), 
            lr=learning_rate
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
        
        best_acc = 0.0
        best_model_wts = None
        
        for epoch in range(num_epochs):
            print(f'Epoch {epoch+1}/{num_epochs}')
            print('-' * 50)
            
            for phase in ['train', 'val']:
                if phase == 'train':
                    self.model.train()
                    dataloader = train_loader
                else:
                    self.model.eval()
                    dataloader = val_loader
                
                running_loss = 0.0
                running_corrects = 0
                
                for inputs, labels in tqdm(dataloader, desc=phase):
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                    
                    optimizer.zero_grad()
                    
                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = self.model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)
                        
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()
                    
                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)
                
                if phase == 'train':
                    scheduler.step()
                
                epoch_loss = running_loss / len(dataloader.dataset)
                epoch_acc = running_corrects.double() / len(dataloader.dataset)
                
                if phase == 'train':
                    self.history['train_loss'].append(epoch_loss)
                    self.history['train_acc'].append(epoch_acc.cpu())
                else:
                    self.history['val_loss'].append(epoch_loss)
                    self.history['val_acc'].append(epoch_acc.cpu())
                
                print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
                
                # Save best model
                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = self.model.state_dict().copy()
                    torch.save(self.model.state_dict(), 'models/fruit_vegetable_best.pth')
            
            print()
        
        # Load best model weights
        if best_model_wts:
            self.model.load_state_dict(best_model_wts)
        
        print(f'Best Validation Accuracy: {best_acc:.4f}')
        return self.model
    
    def plot_training_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.history['train_loss'], label='Training Loss')
        ax1.plot(self.history['val_loss'], label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.history['train_acc'], label='Training Accuracy')
        ax2.plot(self.history['val_acc'], label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('results/fruit_vegetable_training.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate_model(self, val_loader):
        """Comprehensive model evaluation"""
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc="Evaluating"):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Classification report
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(all_labels, all_preds, 
                                  target_names=self.class_names, digits=4))
        
        # Confusion matrix (for first 15 classes for readability)
        plt.figure(figsize=(15, 12))
        cm = confusion_matrix(all_labels, all_preds)
        
        # Show only first 15 classes for readability
        show_classes = min(15, len(self.class_names))
        sns.heatmap(cm[:show_classes, :show_classes], 
                   annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names[:show_classes],
                   yticklabels=self.class_names[:show_classes])
        plt.title('Confusion Matrix (First 15 Classes)')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Calculate overall accuracy
        accuracy = (np.array(all_labels) == np.array(all_preds)).mean()
        print(f"\nOverall Accuracy: {accuracy:.4f}")
        
        return accuracy
    
    def predict_single_image(self, image_path):
        """Predict a single image"""
        if self.model is None:
            print("Model not trained yet!")
            return None
        
        # Load and preprocess image
        from PIL import Image
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_class = self.class_names[predicted_idx.item()]
        confidence = confidence.item()
        
        # Display result
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.title(f'Prediction: {predicted_class}\nConfidence: {confidence:.3f}')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        # Show top 5 predictions
        top5_probs, top5_indices = torch.topk(probabilities, 5)
        top5_probs = top5_probs.cpu().numpy()[0]
        top5_indices = top5_indices.cpu().numpy()[0]
        
        y_pos = np.arange(5)
        plt.barh(y_pos, top5_probs)
        plt.setp(plt.yticks(y_pos), rotation=45)
        plt.yticks(y_pos, [self.class_names[i] for i in top5_indices])
        plt.xlabel('Probability')
        plt.title('Top 5 Predictions')
        plt.gca().invert_yaxis()
        
        plt.tight_layout()
        plt.show()
        
        return predicted_class, confidence

def main():
    """Main function to run fruit and vegetable classification"""
    print("🌱 FRUIT & VEGETABLE CLASSIFICATION SYSTEM")
    print("=" * 60)
    
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Initialize classifier
    classifier = FruitVegetableClassifier()
    
    # Setup data - try different possible paths
    data_path = "D:/project/capstone_crop_grading/data/archive/"
    
    
    
    if data_path is None:
        print("❌ Dataset not found. Please download it first.")
        # print("Run: kaggle datasets download -d kritikseth/fruit-and-vegetable-image-recognition")
        return
    
    # Setup data loaders
    train_loader, val_loader = classifier.setup_data(data_path, batch_size=32)
    
    # Train model
    print("\n🎯 TRAINING MODEL...")
    classifier.train_model(train_loader, val_loader, num_epochs=15)
    
    # Plot results
    print("\n📊 PLOTTING RESULTS...")
    classifier.plot_training_history()
    
    # Evaluate model
    print("\n🔍 EVALUATING MODEL...")
    accuracy = classifier.evaluate_model(val_loader)
    
    print(f"\n✅ TRAINING COMPLETED!")
    print(f"Final Accuracy: {accuracy:.2%}")
    print(f"Number of classes: {len(classifier.class_names)}")
    
    # Check if bell pepper is in the classes
    bell_pepper_variants = ['bell pepper', 'capsicum', 'pepper']
    for variant in bell_pepper_variants:
        if variant in [cls.lower() for cls in classifier.class_names]:
            print(f"🎯 Bell Pepper (Capsicum) found in dataset: {variant}")
            break

if __name__ == "__main__":
    main()