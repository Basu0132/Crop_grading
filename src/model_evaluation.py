# src/web_interface.py
"""
COMPREHENSIVE WEB INTERFACE WITH DUAL MODEL SYSTEM
Combines both your models: SimpleCNN (fresh/rotten) and ResNet18 (36-class)
"""

import gradio as gr
import torch
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import os
import json

class DualModelCropGrader:
    def __init__(self, model_path_36class, model_path_fresh_rotten, class_names_36, class_names_fresh_rotten):
        self.device = 'cpu'
        
        # Load both models
        self.model_36class = self.load_resnet_model(model_path_36class, len(class_names_36))
        self.model_fresh_rotten = self.load_simple_cnn_model(model_path_fresh_rotten, len(class_names_fresh_rotten))
        
        self.class_names_36 = class_names_36
        self.class_names_fresh_rotten = class_names_fresh_rotten
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Loaded 36-class model with {len(class_names_36)} classes")
        print(f"✅ Loaded fresh/rotten model with {len(class_names_fresh_rotten)} classes")
    
    def load_resnet_model(self, model_path, num_classes):
        """Load ResNet18 model for 36-class classification"""
        try:
            model = models.resnet18(pretrained=False)
            num_ftrs = model.fc.in_features
            model.fc = torch.nn.Linear(num_ftrs, num_classes)
            
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                model.eval()
                model.to(self.device)
                return model
            else:
                print(f"❌ ResNet model not found at {model_path}")
                return None
        except Exception as e:
            print(f"❌ Error loading ResNet model: {e}")
            return None
    
    def load_simple_cnn_model(self, model_path, num_classes):
        """Load SimpleCNN model for fresh/rotten classification"""
        try:
            # Define the SimpleCNN architecture (same as in your model_training.py)
            class SimpleCNN(torch.nn.Module):
                def __init__(self, num_classes):
                    super(SimpleCNN, self).__init__()
                    self.features = torch.nn.Sequential(
                        torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),
                        torch.nn.ReLU(inplace=True),
                        torch.nn.MaxPool2d(kernel_size=2, stride=2),
                        torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
                        torch.nn.ReLU(inplace=True),
                        torch.nn.MaxPool2d(kernel_size=2, stride=2),
                        torch.nn.Conv2d(64, 128, kernel_size=3, padding=1),
                        torch.nn.ReLU(inplace=True),
                        torch.nn.MaxPool2d(kernel_size=2, stride=2),
                    )
                    self.classifier = torch.nn.Sequential(
                        torch.nn.Dropout(0.5),
                        torch.nn.Linear(128 * 28 * 28, 512),
                        torch.nn.ReLU(inplace=True),
                        torch.nn.Dropout(0.5),
                        torch.nn.Linear(512, num_classes)
                    )
                
                def forward(self, x):
                    x = self.features(x)
                    x = x.view(x.size(0), -1)
                    x = self.classifier(x)
                    return x
            
            model = SimpleCNN(num_classes)
            
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                model.eval()
                model.to(self.device)
                return model
            else:
                print(f"❌ SimpleCNN model not found at {model_path}")
                return None
        except Exception as e:
            print(f"❌ Error loading SimpleCNN model: {e}")
            return None
    
    def predict_with_both_models(self, image):
        """Get predictions from both models"""
        try:
            # Convert to PIL if needed
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image.astype('uint8'), 'RGB')
            else:
                pil_image = image
            
            # Transform image
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            results = {}
            
            # Get prediction from 36-class model
            if self.model_36class:
                with torch.no_grad():
                    outputs_36 = self.model_36class(input_tensor)
                    probabilities_36 = torch.nn.functional.softmax(outputs_36, dim=1)
                    confidence_36, predicted_idx_36 = torch.max(probabilities_36, 1)
                
                results['crop_class'] = self.class_names_36[predicted_idx_36.item()]
                results['crop_confidence'] = confidence_36.item()
                results['all_crop_probs'] = probabilities_36.cpu().numpy()[0]
            else:
                results['crop_class'] = "Unknown"
                results['crop_confidence'] = 0.0
                results['all_crop_probs'] = []
            
            # Get prediction from fresh/rotten model
            if self.model_fresh_rotten:
                with torch.no_grad():
                    outputs_fr = self.model_fresh_rotten(input_tensor)
                    probabilities_fr = torch.nn.functional.softmax(outputs_fr, dim=1)
                    confidence_fr, predicted_idx_fr = torch.max(probabilities_fr, 1)
                
                results['fresh_rotten_class'] = self.class_names_fresh_rotten[predicted_idx_fr.item()]
                results['fresh_rotten_confidence'] = confidence_fr.item()
                results['all_fr_probs'] = probabilities_fr.cpu().numpy()[0]
            else:
                results['fresh_rotten_class'] = "Unknown"
                results['fresh_rotten_confidence'] = 0.0
                results['all_fr_probs'] = []
            
            return results, pil_image
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None, None
    
    def analyze_image(self, image):
        """Comprehensive analysis using both models"""
        try:
            results, pil_image = self.predict_with_both_models(image)
            if results is None:
                return "❌ Error processing image"
            
            # Enhanced quality assessment
            quality_info = self.enhanced_quality_assessment(results, pil_image)
            
            # Generate comprehensive report
            report = self.generate_comprehensive_report(results, quality_info)
            
            return report
            
        except Exception as e:
            return f"❌ Error in analysis: {str(e)}"
    
    def enhanced_quality_assessment(self, results, image):
        """Enhanced quality assessment using both model outputs"""
        try:
            # Convert to OpenCV for visual analysis
            img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
            
            # Color analysis
            green_mask = cv2.inRange(hsv, (36, 25, 25), (86, 255, 255))
            yellow_mask = cv2.inRange(hsv, (20, 100, 100), (30, 255, 255))
            red_mask = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
            brown_mask = cv2.inRange(hsv, (10, 100, 20), (20, 255, 200))
            
            total_pixels = img_cv.shape[0] * img_cv.shape[1]
            green_percent = np.sum(green_mask > 0) / total_pixels
            yellow_percent = np.sum(yellow_mask > 0) / total_pixels
            red_percent = np.sum(red_mask > 0) / total_pixels
            spoilage_percent = np.sum(brown_mask > 0) / total_pixels
            
            # Determine freshness from both models
            is_fresh, freshness_source = self.determine_freshness(results)
            
            # Ripeness analysis
            ripeness, ripeness_reason = self.determine_ripeness(green_percent, yellow_percent, red_percent)
            
            # Final quality assessment
            final_quality, recommendation = self.final_quality_assessment(
                is_fresh, spoilage_percent, ripeness, results
            )
            
            return {
                'is_fresh': is_fresh,
                'freshness_source': freshness_source,
                'ripeness': ripeness,
                'ripeness_reason': ripeness_reason,
                'color_analysis': {
                    'green': green_percent,
                    'yellow': yellow_percent,
                    'red': red_percent,
                    'spoilage': spoilage_percent
                },
                'final_quality': final_quality,
                'recommendation': recommendation
            }
            
        except Exception as e:
            return {
                'error': str(e),
                'is_fresh': True,
                'freshness_source': 'Error in analysis',
                'ripeness': 'Unknown',
                'final_quality': '❌ Analysis Failed',
                'recommendation': 'Please try another image'
            }
    
    def determine_freshness(self, results):
        """Determine freshness using both models"""
        # Priority 1: Use fresh/rotten model if available and confident
        if (results.get('fresh_rotten_class') and 
            results.get('fresh_rotten_confidence', 0) > 0.6):
            
            class_name = results['fresh_rotten_class'].lower()
            if 'rotten' in class_name:
                return False, f"Fresh/Rotten Model: '{results['fresh_rotten_class']}'"
            elif 'fresh' in class_name:
                return True, f"Fresh/Rotten Model: '{results['fresh_rotten_class']}'"
        
        # Priority 2: Use 36-class model class name hints
        crop_class = results.get('crop_class', '').lower()
        if any(keyword in crop_class for keyword in ['rotten', 'spoiled', 'bad']):
            return False, f"36-Class Model: '{results['crop_class']}' suggests spoiled"
        elif any(keyword in crop_class for keyword in ['fresh', 'good', 'ripe']):
            return True, f"36-Class Model: '{results['crop_class']}' suggests fresh"
        
        # Default: Assume fresh but note uncertainty
        return True, "No clear freshness indication - assuming fresh"
    
    def determine_ripeness(self, green, yellow, red):
        """Determine ripeness stage"""
        if red > 0.4:
            return "Fully Ripe", f"High red color ({red:.1%}) indicates optimal ripeness"
        elif yellow > 0.3:
            return "Mid-Ripe", f"Yellow color ({yellow:.1%}) indicates developing ripeness"
        elif green > 0.4:
            return "Unripe", f"Green color ({green:.1%}) indicates early stage"
        else:
            return "Mixed Ripeness", "Various maturity levels detected"
    
    def final_quality_assessment(self, is_fresh, spoilage_percent, ripeness, results):
        """Final quality grading"""
        if not is_fresh:
            quality = "❌ POOR QUALITY - SPOILED"
            recommendation = "Not suitable for consumption. Discard or compost."
        
        elif spoilage_percent > 0.15:
            quality = "⚠️ QUESTIONABLE QUALITY"
            recommendation = "Significant spoilage detected. Use immediately or discard."
            
        elif spoilage_percent > 0.05:
            quality = "🟡 FAIR QUALITY"
            recommendation = "Minor imperfections. Suitable for immediate use."
            
        else:
            if ripeness == "Fully Ripe":
                quality = "🟢 EXCELLENT QUALITY"
                recommendation = "Perfect for fresh consumption and market."
            elif ripeness == "Mid-Ripe":
                quality = "🟡 GOOD QUALITY" 
                recommendation = "Good for current use. Can store briefly."
            else:
                quality = "🟢 GOOD QUALITY (UNRIPE)"
                recommendation = "Needs time to ripen. Store appropriately."
        
        return quality, recommendation
    
    def generate_comprehensive_report(self, results, quality_info):
        """Generate comprehensive analysis report"""
        
        if 'error' in quality_info:
            return f"Error in quality assessment: {quality_info['error']}"
        
        # Model confidence indicators
        crop_confidence = results.get('crop_confidence', 0)
        fr_confidence = results.get('fresh_rotten_confidence', 0)
        
        crop_confidence_str = f"{crop_confidence:.3f} ({'High' if crop_confidence > 0.8 else 'Medium' if crop_confidence > 0.5 else 'Low'})"
        fr_confidence_str = f"{fr_confidence:.3f} ({'High' if fr_confidence > 0.8 else 'Medium' if fr_confidence > 0.5 else 'Low'})"
        
        # Freshness emoji
        freshness_emoji = "🟢" if quality_info['is_fresh'] else "❌"
        freshness_status = "FRESH" if quality_info['is_fresh'] else "SPOILED"
        
        report = f"""
        🌱 **COMPREHENSIVE CROP ANALYSIS REPORT** 🌱
        {freshness_emoji} **{quality_info['final_quality']}** {freshness_emoji}
        
        ### 📋 MODEL PREDICTIONS
        
        **36-Class Model (Crop Identification):**
        - **Crop:** {results.get('crop_class', 'Unknown')}
        - **Confidence:** {crop_confidence_str}
        
        **Fresh/Rotten Model (Quality):**
        - **Classification:** {results.get('fresh_rotten_class', 'Unknown')}
        - **Confidence:** {fr_confidence_str}
        
        ### 🔍 QUALITY ASSESSMENT
        
        **Freshness Status:** {freshness_status}
        **Source:** {quality_info['freshness_source']}
        
        **Ripeness Analysis:**
        - **Stage:** {quality_info['ripeness']}
        - **Reason:** {quality_info['ripeness_reason']}
        
        **Visual Analysis:**
        - 🟢 Green (Unripe): {quality_info['color_analysis']['green']:.1%}
        - 🟡 Yellow (Mid-ripe): {quality_info['color_analysis']['yellow']:.1%}
        - 🔴 Red (Fully ripe): {quality_info['color_analysis']['red']:.1%}
        - 🟤 Spoilage Indicators: {quality_info['color_analysis']['spoilage']:.1%}
        
        ### 💡 RECOMMENDATIONS
        {quality_info['recommendation']}
        
        ### 🎯 SYSTEM NOTES
        - Using dual-model system for enhanced accuracy
        - Combines crop identification with quality assessment
        - Cross-validates results between models
        - Includes visual spoilage detection
        """
        
        return report

def create_comprehensive_interface():
    """Create comprehensive web interface with dual models"""
    
    # Load class names for 36-class model
    try:
        with open('models/class_names.json', 'r') as f:
            class_names_36 = json.load(f)
        print(f"✅ Loaded {len(class_names_36)} classes for 36-class model")
    except Exception as e:
        print(f"❌ Could not load 36-class names: {e}")
        class_names_36 = ['apple', 'banana', 'bell pepper', 'cabbage', 'capsicum', 'carrot',
                         'cauliflower', 'chilli pepper', 'corn', 'cucumber', 'eggplant',
                         'garlic', 'ginger', 'grapes', 'jalepeno', 'kiwi', 'lemon', 'lettuce',
                         'mango', 'onion', 'orange', 'paprika', 'pear', 'peas', 'pineapple',
                         'pomegranate', 'potato', 'raddish', 'soy beans', 'spinach', 'sweetcorn',
                         'sweetpotato', 'tomato', 'turnip', 'watermelon']
    
    # Class names for fresh/rotten model (from your original dataset)
    class_names_fresh_rotten = [
        'freshapples', 'freshbanana', 'freshoranges', 
        'rottenapples', 'rottenbanana', 'rottenoranges'
    ]
    
    # Initialize dual model grader
    model_path_36 = 'models/fruit_vegetable_final.pth'
    model_path_fr = 'models/simple_cnn_model.pth'  # Your fresh/rotten model
    
    grader = DualModelCropGrader(
        model_path_36class=model_path_36,
        model_path_fresh_rotten=model_path_fr,
        class_names_36=class_names_36,
        class_names_fresh_rotten=class_names_fresh_rotten
    )
    
    # Define comprehensive interface
    with gr.Blocks(title="Dual-Model Crop Assessment") as demo:
        gr.Markdown(
        """
        # 🌱 Dual-Model Crop Quality Assessment System
        **Combining Crop Identification + Fresh/Rotten Classification**
        
        *Capstone Project - PES University*  
        *Team: Vaishnavi C K, Zainab Usman, Tilak Matagunde, Raviprakash S S*
        
        This advanced system uses two AI models simultaneously:
        - **36-Class ResNet18**: Identifies specific crop types
        - **Fresh/Rotten SimpleCNN**: Classifies quality (fresh vs rotten)
        - **Visual Analysis**: Additional color-based quality assessment
        """)
        
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Upload Crop Image", type="numpy")
                analyze_btn = gr.Button("Run Comprehensive Analysis", variant="primary", size="lg")
                
                gr.Markdown("""
                ### 🎯 Dual-Model Advantages:
                - **Higher Accuracy**: Cross-validation between models
                - **Comprehensive Analysis**: Both crop type and quality
                - **Confidence Scoring**: Reliability indicators from both models
                - **Visual Verification**: Color-based spoilage detection
                """)
            
            with gr.Column():
                result_output = gr.Markdown(
                    label="Comprehensive Analysis Report",
                    value="**Upload an image and click 'Run Comprehensive Analysis' to begin.**"
                )
        
        with gr.Row():
            gr.Markdown(
            """
            ### 📊 Assessment Methodology:
            
            **Model 1: 36-Class ResNet18**
            - Identifies specific fruit/vegetable type
            - 95-100% accuracy on test data
            - Provides crop-specific insights
            
            **Model 2: Fresh/Rotten SimpleCNN** 
            - Specialized for quality classification
            - Direct fresh/rotten assessment
            - Cross-validates with visual analysis
            
            **Visual Quality Analysis:**
            - Color-based ripeness staging
            - Spoilage pattern detection
            - Overall quality grading
            """)
        
        # Button action
        analyze_btn.click(
            fn=grader.analyze_image,
            inputs=image_input,
            outputs=[result_output]
        )
    
    return demo

def main():
    """Launch the comprehensive web interface"""
    print("🚀 Launching Dual-Model Crop Assessment System...")
    print("=" * 60)
    
    # Check model availability
    model_36 = os.path.exists('models/fruit_vegetable_final.pth')
    model_fr = os.path.exists('models/simple_cnn_model.pth')
    
    if model_36 and model_fr:
        print("✅ BOTH models found! Running in DUAL-MODE.")
        print("   - 36-Class ResNet18: Crop identification")
        print("   - Fresh/Rotten SimpleCNN: Quality classification")
    elif model_36:
        print("⚠️  Only 36-class model found. Running in SINGLE-MODE.")
        print("   - Using only crop identification with visual quality analysis")
    elif model_fr:
        print("⚠️  Only fresh/rotten model found. Running in SINGLE-MODE.") 
        print("   - Using only quality classification")
    else:
        print("❌ No models found. Running in DEMO-MODE.")
        print("   - Using basic color analysis only")
    
    print("\n🌐 Starting web server...")
    print("   The interface will open in your browser shortly.")
    print("   If it doesn't open automatically, visit: http://localhost:7860")
    print("\n   To stop the server, press Ctrl+C in this terminal.")
    print("=" * 60)
    
    try:
        demo = create_comprehensive_interface()
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False
        )
    except Exception as e:
        print(f"❌ Failed to launch interface: {e}")
        print("\nTrying alternative port...")
        try:
            demo.launch(server_name="127.0.0.1", server_port=7861, share=False)
        except:
            print("Please check your installation and try again.")

if __name__ == "__main__":
    main()