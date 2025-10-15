# src/bell_pepper_grader.py
"""
SPECIALIZED BELL PEPPER QUALITY ASSESSMENT SYSTEM
Uses the fruit and vegetable model but focuses on bell pepper quality
"""

import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import json
import cv2

class BellPepperGrader:
    def __init__(self, model_path, class_names, device='cpu'):
        self.device = device
        self.class_names = class_names
        self.model = self.load_model(model_path)
        self.transform = self.get_transform()
        
        # Bell pepper specific attributes
        self.bell_pepper_classes = self._get_bell_pepper_related_classes()
        self.quality_mapping = self._create_quality_mapping()
        
    def load_model(self, model_path):
        """Load the trained model"""
        model = models.resnet18(pretrained=False)
        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, len(self.class_names))
        
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            model.to(self.device)
            print(f"Model loaded from {model_path}")
        else:
            print(f"Model not found at {model_path}")
            return None
            
        return model
    
    def get_transform(self):
        """Get image transformation"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _get_bell_pepper_related_classes(self):
        """Identify classes related to bell pepper"""
        pepper_keywords = ['bell pepper', 'capsicum', 'pepper', 'chilli']
        related_classes = []
        
        for class_name in self.class_names:
            if any(keyword in class_name.lower() for keyword in pepper_keywords):
                related_classes.append(class_name)
        
        print(f"Found bell pepper related classes: {related_classes}")
        return related_classes
    
    def _create_quality_mapping(self):
        """Create quality assessment mapping based on appearance"""
        quality_mapping = {
            'fresh': ['bell pepper', 'capsicum'],  # Assume these are fresh
            'good_quality': ['bell pepper', 'capsicum'],
            'needs_inspection': ['chilli pepper'],  # Might be overripe or damaged
            'poor_quality': []  # We'd need specific rotten classes
        }
        return quality_mapping
    
    def predict_quality(self, image_path):
        """Predict bell pepper quality from image"""
        if self.model is None:
            return "Model not loaded", 0.0, []
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_class = self.class_names[predicted_idx.item()]
        confidence = confidence.item()
        all_probs = probabilities.cpu().numpy()[0]
        
        # Assess quality based on prediction
        quality_assessment = self.assess_quality(predicted_class, confidence, image)
        
        return quality_assessment, confidence, predicted_class, all_probs, image
    
    def assess_quality(self, predicted_class, confidence, image):
        """Assess bell pepper quality based on predicted class and visual features"""
        
        # Convert PIL to OpenCV for additional analysis
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Basic color analysis (you can enhance this)
        hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
        
        # Color ranges for bell pepper ripeness (approximate)
        # Green (unripe), Yellow (mid-ripe), Red (fully ripe)
        green_mask = cv2.inRange(hsv, (36, 25, 25), (86, 255, 255))
        yellow_mask = cv2.inRange(hsv, (20, 100, 100), (30, 255, 255))
        red_mask1 = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
        red_mask2 = cv2.inRange(hsv, (170, 100, 100), (180, 255, 255))
        red_mask = red_mask1 + red_mask2
        
        # Calculate color percentages
        total_pixels = img_cv.shape[0] * img_cv.shape[1]
        green_percent = np.sum(green_mask > 0) / total_pixels
        yellow_percent = np.sum(yellow_mask > 0) / total_pixels
        red_percent = np.sum(red_mask > 0) / total_pixels
        
        # Determine ripeness stage based on color
        if red_percent > 0.3:
            ripeness = "Fully Ripe"
            quality = "Excellent"
        elif yellow_percent > 0.3:
            ripeness = "Mid-Ripe" 
            quality = "Good"
        elif green_percent > 0.3:
            ripeness = "Unripe"
            quality = "Good (needs time)"
        else:
            ripeness = "Mixed Ripeness"
            quality = "Variable"
        
        # Check if it's actually a bell pepper class
        is_bell_pepper = any(pepper_class in predicted_class.lower() 
                            for pepper_class in ['bell pepper', 'capsicum', 'pepper'])
        
        if not is_bell_pepper:
            quality = "Not a bell pepper - " + quality
        
        assessment = {
            'predicted_class': predicted_class,
            'quality_grade': quality,
            'ripeness_stage': ripeness,
            'color_analysis': {
                'green_percent': green_percent,
                'yellow_percent': yellow_percent, 
                'red_percent': red_percent
            },
            'is_bell_pepper': is_bell_pepper,
            'recommendation': self.get_recommendation(quality, ripeness)
        }
        
        return assessment
    
    def get_recommendation(self, quality, ripeness):
        """Get recommendation based on quality and ripeness"""
        if "Not a bell pepper" in quality:
            return "This doesn't appear to be a bell pepper. Please upload a bell pepper image."
        
        recommendations = {
            "Excellent": "Ready for harvest and market. Best quality for fresh consumption.",
            "Good": "Good quality. Suitable for market or processing.",
            "Good (needs time)": "Not fully ripe. Wait for color development.",
            "Variable": "Mixed quality. Inspect individual peppers carefully."
        }
        
        return recommendations.get(quality, "Manual inspection recommended.")
    
    def visualize_quality_assessment(self, image_path):
        """Complete quality assessment with visualization"""
        assessment, confidence, predicted_class, all_probs, image = self.predict_quality(image_path)
        
        # Create comprehensive visualization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
        
        # Original image
        ax1.imshow(image)
        ax1.set_title(f'Original Image\nPredicted: {predicted_class}\nConfidence: {confidence:.3f}', 
                     fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # Quality assessment
        ax2.text(0.1, 0.9, 'QUALITY ASSESSMENT', fontsize=16, fontweight='bold')
        ax2.text(0.1, 0.7, f'Quality Grade: {assessment["quality_grade"]}', fontsize=14, fontweight='bold')
        ax2.text(0.1, 0.6, f'Ripeness Stage: {assessment["ripeness_stage"]}', fontsize=12)
        ax2.text(0.1, 0.5, f'Bell Pepper: {assessment["is_bell_pepper"]}', fontsize=12)
        ax2.text(0.1, 0.4, 'Color Analysis:', fontsize=12, fontweight='bold')
        ax2.text(0.1, 0.35, f'  Green: {assessment["color_analysis"]["green_percent"]:.1%}', fontsize=10)
        ax2.text(0.1, 0.3, f'  Yellow: {assessment["color_analysis"]["yellow_percent"]:.1%}', fontsize=10)
        ax2.text(0.1, 0.25, f'  Red: {assessment["color_analysis"]["red_percent"]:.1%}', fontsize=10)
        ax2.text(0.1, 0.1, f'Recommendation: {assessment["recommendation"]}', 
                fontsize=11, style='italic', wrap=True)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis('off')
        
        # Class probabilities (top 10)
        top_k = 10
        top_probs, top_indices = torch.topk(torch.tensor(all_probs), top_k)
        
        y_pos = np.arange(top_k)
        ax3.barh(y_pos, top_probs.numpy())
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels([self.class_names[i] for i in top_indices.numpy()])
        ax3.set_xlabel('Probability')
        ax3.set_title(f'Top {top_k} Predictions')
        ax3.grid(axis='x', alpha=0.3)
        
        # Color analysis visualization
        colors = ['green', 'yellow', 'red']
        percentages = [
            assessment["color_analysis"]["green_percent"],
            assessment["color_analysis"]["yellow_percent"], 
            assessment["color_analysis"]["red_percent"]
        ]
        
        ax4.bar(colors, percentages, color=colors)
        ax4.set_ylabel('Percentage')
        ax4.set_title('Color Distribution Analysis')
        ax4.set_ylim(0, 1)
        for i, v in enumerate(percentages):
            ax4.text(i, v + 0.01, f'{v:.1%}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results/bell_pepper_quality_assessment.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return assessment

    def batch_assess_quality(self, image_folder):
        """Assess quality for all images in a folder"""
        results = []
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        
        for filename in os.listdir(image_folder):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(image_folder, filename)
                try:
                    assessment, confidence, predicted_class, _, _ = self.predict_quality(image_path)
                    
                    results.append({
                        'filename': filename,
                        'predicted_class': predicted_class,
                        'quality_grade': assessment['quality_grade'],
                        'ripeness_stage': assessment['ripeness_stage'],
                        'confidence': confidence,
                        'is_bell_pepper': assessment['is_bell_pepper']
                    })
                    
                    print(f"Processed: {filename} -> {assessment['quality_grade']}")
                    
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        
        return results

def main():
    """Main function to demonstrate bell pepper quality assessment"""
    print("🌶️ BELL PEPPER QUALITY ASSESSMENT SYSTEM")
    print("=" * 60)
    
    # Create directories
    os.makedirs('results', exist_ok=True)
    
    # Load class names (from your trained model)
    try:
        with open('models/class_names.json', 'r') as f:
            class_names = json.load(f)
        print(f"Loaded {len(class_names)} classes")
    except:
        # Fallback class names based on the fruit-vegetable dataset
        class_names = [
            'apple', 'banana', 'bell pepper', 'cabbage', 'capsicum', 'carrot',
            'cauliflower', 'chilli pepper', 'corn', 'cucumber', 'eggplant',
            'garlic', 'ginger', 'grapes', 'jalepeno', 'kiwi', 'lemon', 'lettuce',
            'mango', 'onion', 'orange', 'paprika', 'pear', 'peas', 'pineapple',
            'pomegranate', 'potato', 'raddish', 'soy beans', 'spinach', 'sweetcorn',
            'sweetpotato', 'tomato', 'turnip', 'watermelon'
        ]
        print("Using default class names")
    
    # Initialize grader
    grader = BellPepperGrader(
        model_path='models/fruit_vegetable_final.pth',
        class_names=class_names,
        device='cpu'
    )
    
    if grader.model is None:
        print("❌ Model not found. Please train the model first or provide the correct path.")
        return
    
    # Test with sample images
    test_images = [
        "data/images_for_tests_from_internet/bell_pepper1.jpg",
        "data/images_for_tests_from_internet/bell_pepper2.jpg",
        "data/images_for_tests_from_internet/bell_pepper3.jpg",
        "data/images_for_tests_from_internet/bell_pepper4.jpg"
    ]
    
    for test_image in test_images:
        if os.path.exists(test_image):
            print(f"\n🔍 Analyzing: {test_image}")
            assessment = grader.visualize_quality_assessment(test_image)
            
            print(f"\n📊 QUALITY REPORT:")
            print(f"  Predicted Class: {assessment['predicted_class']}")
            print(f"  Quality Grade: {assessment['quality_grade']}")
            print(f"  Ripeness Stage: {assessment['ripeness_stage']}")
            print(f"  Is Bell Pepper: {assessment['is_bell_pepper']}")
            print(f"  Recommendation: {assessment['recommendation']}")
        else:
            print(f"❌ Test image not found: {test_image}")
    
    print("\n✅ Bell Pepper Quality Assessment System Ready!")
    print("This system can:")
    print("  • Identify bell peppers and similar crops")
    print("  • Assess quality based on color and appearance") 
    print("  • Determine ripeness stages")
    print("  • Provide harvest recommendations")

if __name__ == "__main__":
    main()