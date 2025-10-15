# src/prediction_interface.py
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import json
import os
import cv2

class FruitQualityPredictor:
    def __init__(self, model_path, class_names, device='cpu'):
        self.device = device
        self.class_names = class_names
        self.model = self.load_model(model_path)
        self.transform = self.get_transform()
        
    def load_model(self, model_path):
        """Load the trained ResNet18 model"""
        model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, len(self.class_names))
        
        # Load trained weights
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        model.to(self.device)
        
        print(f"Model loaded from {model_path}")
        return model
    
    def get_transform(self):
        """Same transform as used during validation"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def predict_image(self, image_path):
        """Make prediction on a single image"""
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image)
        input_batch = input_tensor.unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            output = self.model(input_batch)
            probabilities = F.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_class = self.class_names[predicted_idx.item()]
        confidence = confidence.item()
        
        return predicted_class, confidence, probabilities.cpu().numpy()[0]
    
    def predict_and_visualize(self, image_path):
        """Make prediction and visualize results"""
        predicted_class, confidence, all_probs = self.predict_image(image_path)
        
        # Load and display image
        image = Image.open(image_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Show image
        ax1.imshow(image)
        ax1.set_title(f'Prediction: {predicted_class}\nConfidence: {confidence:.3f}', 
                     fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Show probability distribution
        y_pos = np.arange(len(self.class_names))
        ax2.barh(y_pos, all_probs, color='skyblue')
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(self.class_names)
        ax2.set_xlabel('Probability')
        ax2.set_title('Class Probabilities')
        ax2.grid(axis='x', alpha=0.3)
        
        # Add probability values on bars
        for i, v in enumerate(all_probs):
            ax2.text(v + 0.01, i, f'{v:.3f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        return predicted_class, confidence, all_probs
    
    def batch_predict(self, image_folder):
        """Predict on all images in a folder"""
        results = []
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        for filename in os.listdir(image_folder):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(image_folder, filename)
                try:
                    predicted_class, confidence, _ = self.predict_image(image_path)
                    results.append({
                        'filename': filename,
                        'prediction': predicted_class,
                        'confidence': confidence,
                        'is_fresh': 'rotten' not in predicted_class.lower()
                    })
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        
        return results
    
    def generate_quality_report(self, image_folder):
        """Generate a quality assessment report for multiple images"""
        predictions = self.batch_predict(image_folder)
        
        if not predictions:
            print("No images found or processed.")
            return
        
        # Calculate statistics
        total_images = len(predictions)
        fresh_count = sum(1 for p in predictions if p['is_fresh'])
        rotten_count = total_images - fresh_count
        avg_confidence = np.mean([p['confidence'] for p in predictions])
        
        print("=" * 50)
        print("QUALITY ASSESSMENT REPORT")
        print("=" * 50)
        print(f"Total Images Analyzed: {total_images}")
        print(f"Fresh Items: {fresh_count} ({fresh_count/total_images*100:.1f}%)")
        print(f"Rotten Items: {rotten_count} ({rotten_count/total_images*100:.1f}%)")
        print(f"Average Confidence: {avg_confidence:.3f}")
        print("\nDetailed Predictions:")
        print("-" * 30)
        
        for pred in predictions:
            status = "✅ FRESH" if pred['is_fresh'] else "❌ ROTTEN"
            print(f"{pred['filename']}: {pred['prediction']} ({pred['confidence']:.3f}) {status}")

# Load model and create predictor
def create_predictor():
    """Create predictor with trained model"""
    # Load class names from evaluation results
    with open('models/evaluation_results.json', 'r') as f:
        eval_results = json.load(f)
    
    # Extract class names (they might be stored as keys in class_accuracy)
    if 'class_accuracy' in eval_results:
        class_names = list(eval_results['class_accuracy'].keys())
    else:
        # Fallback to default class names
        class_names = ['freshapples', 'freshbanana', 'freshoranges', 
                      'rottenapples', 'rottenbanana', 'rottenoranges']
    
    model_path = 'models/fruit_classifier_final.pth'
    
    if not os.path.exists(model_path):
        print(f"Model file not found at {model_path}")
        print("Please download the trained model from Kaggle and place it in the models/ folder")
        return None
    
    predictor = FruitQualityPredictor(model_path, class_names, device='cpu')
    return predictor

# Test the prediction interface
if __name__ == "__main__":
    predictor = create_predictor()
    
    if predictor:
        print("Fruit Quality Predictor Ready!")
        print(f"Available classes: {predictor.class_names}")
        
        # Test with a sample image if available
        test_image = "D:\project\capstone_crop_grading\data\images_for_tests_from_internet\images.jpg" 
        if os.path.exists(test_image):
            print(f"\nTesting with {test_image}:")
            predicted_class, confidence, probs = predictor.predict_and_visualize(test_image)
            print(f"Result: {predicted_class} (confidence: {confidence:.3f})")
        else:
            print(f"\nTest image not found at {test_image}")
            print("Please place a test image in the project root and update the path.")