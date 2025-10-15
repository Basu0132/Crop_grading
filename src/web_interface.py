# src/web_interface.py
"""
ENHANCED WEB INTERFACE WITH FRESH/ROTTEN CLASSIFICATION
Combines crop identification with quality assessment
"""

import gradio as gr
import torch
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import os
import json

class EnhancedCropGrader:
    def __init__(self, model_path, class_names):
        self.device = 'cpu'
        self.class_names = class_names
        self.model = self.load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Define fresh/rotten mappings based on class names
        self.fresh_keywords = ['fresh', 'good', 'healthy', 'ripe']
        self.rotten_keywords = ['rotten', 'bad', 'spoiled', 'moldy', 'decayed']
        
    def load_model(self, model_path):
        """Load the trained model"""
        try:
            model = models.resnet18(pretrained=False)
            num_ftrs = model.fc.in_features
            model.fc = torch.nn.Linear(num_ftrs, len(self.class_names))
            
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                model.eval()
                model.to(self.device)
                print("✅ Model loaded successfully!")
                return model
            else:
                print("❌ Model file not found. Using demo mode.")
                return None
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return None
            
    def analyze_image(self, image):
        """Analyze uploaded image and provide comprehensive assessment"""
        try:
            if self.model is None:
                return self.demo_analysis(image)
            
            # Convert Gradio image to PIL
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image.astype('uint8'), 'RGB')
            else:
                pil_image = image
            
            # Transform image
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Get prediction
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
            
            predicted_class = self.class_names[predicted_idx.item()]
            confidence = confidence.item()
            
            # Comprehensive quality assessment
            quality_info = self.assess_comprehensive_quality(predicted_class, confidence, pil_image)
            
            # Create detailed result text
            result_text = self.generate_detailed_report(predicted_class, confidence, quality_info)
            
            return result_text
            
        except Exception as e:
            return f"❌ Error processing image: {str(e)}"
    
    def assess_comprehensive_quality(self, predicted_class, confidence, image):
        """Comprehensive quality assessment including fresh/rotten detection"""
        try:
            # Convert to OpenCV for analysis
            img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
            
            # Check if class name indicates fresh/rotten
            is_fresh, freshness_reason = self.detect_freshness_from_classname(predicted_class)
            
            # Color analysis for ripeness
            green_mask = cv2.inRange(hsv, (36, 25, 25), (86, 255, 255))
            yellow_mask = cv2.inRange(hsv, (20, 100, 100), (30, 255, 255))
            red_mask = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
            
            total_pixels = img_cv.shape[0] * img_cv.shape[1]
            green_percent = np.sum(green_mask > 0) / total_pixels
            yellow_percent = np.sum(yellow_mask > 0) / total_pixels
            red_percent = np.sum(red_mask > 0) / total_pixels
            
            # Detect potential spoilage (brown/dark spots)
            brown_mask = cv2.inRange(hsv, (10, 100, 20), (20, 255, 200))
            dark_mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, 50))
            spoilage_percent = (np.sum(brown_mask > 0) + np.sum(dark_mask > 0)) / total_pixels
            
            # Determine ripeness stage
            ripeness, ripeness_reason = self.determine_ripeness(green_percent, yellow_percent, red_percent)
            
            # Final quality assessment combining all factors
            final_quality, recommendation = self.final_quality_assessment(
                is_fresh, spoilage_percent, ripeness, predicted_class, confidence
            )
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'is_fresh': is_fresh,
                'freshness_reason': freshness_reason,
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
                'predicted_class': predicted_class,
                'confidence': confidence,
                'error': str(e)
            }
    
    def detect_freshness_from_classname(self, class_name):
        """Detect freshness based on class name keywords"""
        class_lower = class_name.lower()
        
        for keyword in self.fresh_keywords:
            if keyword in class_lower:
                return True, f"Classified as '{class_name}' - indicates fresh produce"
                
        for keyword in self.rotten_keywords:
            if keyword in class_lower:
                return False, f"Classified as '{class_name}' - indicates spoiled produce"
        
        # If no clear indication, assume fresh but note uncertainty
        return True, f"Class '{class_name}' - freshness not explicitly specified"
    
    def determine_ripeness(self, green, yellow, red):
        """Determine ripeness stage based on color distribution"""
        if red > 0.4:
            return "Fully Ripe", f"High red color ({red:.1%}) indicates full ripeness"
        elif yellow > 0.3:
            return "Mid-Ripe", f"Yellow color ({yellow:.1%}) indicates medium ripeness"
        elif green > 0.4:
            return "Unripe", f"Green color ({green:.1%}) indicates unripe state"
        else:
            return "Mixed Ripeness", "Various color stages detected"
    
    def final_quality_assessment(self, is_fresh, spoilage_percent, ripeness, predicted_class, confidence):
        """Make final quality assessment"""
        
        # Check if it's a pepper for specialized assessment
        is_pepper = any(keyword in predicted_class.lower() 
                       for keyword in ['pepper', 'capsicum', 'chilli'])
        
        if not is_fresh:
            quality = "❌ POOR QUALITY - SPOILED"
            recommendation = "Not suitable for consumption. Discard or compost."
        
        elif spoilage_percent > 0.15:
            quality = "⚠️ QUESTIONABLE QUALITY"
            recommendation = "Signs of spoilage detected. Inspect carefully before use."
            
        elif spoilage_percent > 0.05:
            quality = "🟡 FAIR QUALITY"
            recommendation = "Minor imperfections. Suitable for immediate use or processing."
            
        else:
            if ripeness == "Fully Ripe":
                quality = "🟢 EXCELLENT QUALITY"
                recommendation = "Perfect for fresh consumption and market."
            elif ripeness == "Mid-Ripe":
                quality = "🟡 GOOD QUALITY" 
                recommendation = "Good for current use or short-term storage."
            else:
                quality = "🟢 GOOD QUALITY (UNRIPE)"
                recommendation = "Not fully ripe. Store for ripening or use in cooking."
        
        # Special recommendations for peppers
        if is_pepper:
            if ripeness == "Fully Ripe":
                recommendation += " Perfect for fresh salads and roasting."
            elif ripeness == "Mid-Ripe":
                recommendation += " Great for cooking and stuffing."
            else:
                recommendation += " Ideal for pickling or cooked dishes."
        
        return quality, recommendation
    
    def generate_detailed_report(self, predicted_class, confidence, quality_info):
        """Generate comprehensive report"""
        
        if 'error' in quality_info:
            return f"Error in quality assessment: {quality_info['error']}"
        
        # Determine emoji based on quality
        quality_emoji = "🟢" if quality_info['is_fresh'] else "❌"
        freshness_status = "FRESH" if quality_info['is_fresh'] else "SPOILED"
        
        report = f"""
        🌱 **COMPREHENSIVE CROP QUALITY REPORT** 🌱
        {quality_emoji} **{quality_info['final_quality']}** {quality_emoji}
        
        ### 📋 Basic Information
        **Crop Identified:** {predicted_class}
        **Confidence Level:** {confidence:.3f}
        **Freshness Status:** {freshness_status}
        
        ### 🔍 Detailed Analysis
        
        **Freshness Assessment:**
        - Status: {freshness_status}
        - Reason: {quality_info['freshness_reason']}
        
        **Ripeness Analysis:**
        - Stage: {quality_info['ripeness']}
        - Reason: {quality_info['ripeness_reason']}
        
        **Color Composition:**
        - 🟢 Green (Unripe): {quality_info['color_analysis']['green']:.1%}
        - 🟡 Yellow (Mid-ripe): {quality_info['color_analysis']['yellow']:.1%}
        - 🔴 Red (Fully ripe): {quality_info['color_analysis']['red']:.1%}
        - 🟤 Spoilage Indicators: {quality_info['color_analysis']['spoilage']:.1%}
        
        ### 💡 Recommendations
        {quality_info['recommendation']}
        
        ### 📊 Confidence Notes
        - High confidence (>0.8): Very reliable identification
        - Medium confidence (0.5-0.8): Reasonably reliable  
        - Low confidence (<0.5): May require verification
        
        **Current confidence: {confidence:.3f} - {'High' if confidence > 0.8 else 'Medium' if confidence > 0.5 else 'Low'} reliability**
        """
        
        return report
    
    def demo_analysis(self, image):
        """Provide demo analysis when model is not available"""
        try:
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image.astype('uint8'), 'RGB')
            else:
                pil_image = image
                
            # Basic color analysis
            img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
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
            
            # Determine quality
            if spoilage_percent > 0.15:
                quality = "❌ POOR QUALITY - High spoilage detected"
                recommendation = "Not recommended for consumption"
            elif red_percent > 0.4:
                quality = "🟢 EXCELLENT - Fully ripe"
                recommendation = "Perfect for fresh consumption"
            elif yellow_percent > 0.3:
                quality = "🟡 GOOD - Mid-ripe"
                recommendation = "Good for current use"
            elif green_percent > 0.4:
                quality = "🟢 GOOD - Unripe"
                recommendation = "Needs time to ripen"
            else:
                quality = "⚪ VARIABLE - Mixed characteristics"
                recommendation = "Inspect manually for best assessment"
            
            demo_text = f"""
            🧪 **DEMO MODE - COMPREHENSIVE CROP ANALYSIS** 🧪
            
            **Status:** Running in demonstration mode (color analysis only)
            **Final Quality:** {quality}
            
            **Color Analysis:**
            - 🟢 Green (Unripe): {green_percent:.1%}
            - 🟡 Yellow (Mid-ripe): {yellow_percent:.1%}
            - 🔴 Red (Fully ripe): {red_percent:.1%}
            - 🟤 Spoilage Indicators: {spoilage_percent:.1%}
            
            **Recommendation:** {recommendation}
            
            **Note:** This analysis is based on color characteristics only.
            For full crop identification and accurate fresh/rotten classification,
            please ensure the trained model file is available in the models/ folder.
            """
            
            return demo_text
            
        except Exception as e:
            return f"❌ Error in demo analysis: {str(e)}"

def create_enhanced_interface():
    """Create enhanced web interface"""
    
    # Load class names
    try:
        with open('models/class_names.json', 'r') as f:
            class_names = json.load(f)
        print(f"✅ Loaded {len(class_names)} classes")
    except Exception as e:
        print(f"❌ Could not load class names: {e}")
        # Use the original fruit dataset classes that include fresh/rotten
        class_names = [
            'freshapples', 'freshbanana', 'freshoranges', 
            'rottenapples', 'rottenbanana', 'rottenoranges',
            'bell pepper', 'capsicum', 'tomato', 'cucumber'
        ]
        print("Using default class names with fresh/rotten categories")
    
    # Initialize enhanced grader
    model_path = 'models/fruit_vegetable_final.pth'
    grader = EnhancedCropGrader(model_path, class_names)
    
    # Define enhanced interface
    with gr.Blocks(title="Enhanced Crop Quality Assessment") as demo:
        gr.Markdown(
        """
        # 🌱 Enhanced Crop Quality Assessment System
        **Complete Fresh/Rotten Classification + Quality Grading**
        
        *Capstone Project - PES University*  
        *Team: Vaishnavi C K, Zainab Usman, Tilak Matagunde, Raviprakash S S*
        
        This advanced system combines crop identification with comprehensive quality assessment,
        including fresh/rotten classification and ripeness analysis.
        """)
        
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Upload Crop Image", type="numpy")
                analyze_btn = gr.Button("Analyze Quality & Freshness", variant="primary", size="lg")
                
                gr.Markdown("""
                ### 🎯 System Capabilities:
                - **Crop Identification** (36+ types)
                - **Fresh/Rotten Classification** 
                - **Ripeness Stage Detection**
                - **Spoilage Detection**
                - **Quality Grading**
                - **Harvest Recommendations**
                """)
            
            with gr.Column():
                result_output = gr.Markdown(
                    label="Comprehensive Quality Report",
                    value="**Upload an image and click 'Analyze Quality & Freshness' to begin.**"
                )
        
        with gr.Row():
            gr.Markdown(
            """
            ### 📊 Assessment Criteria:
            
            **Freshness Detection:**
            - Class name analysis (fresh/rotten keywords)
            - Color-based spoilage detection
            - Visual quality indicators
            
            **Ripeness Stages:**
            - 🟢 Green: Unripe (needs time)
            - 🟡 Yellow: Mid-ripe (good for use)  
            - 🔴 Red: Fully ripe (perfect now)
            
            **Quality Grades:**
            - 🟢 EXCELLENT: Perfect for market
            - 🟡 GOOD: Suitable for consumption
            - ⚠️ QUESTIONABLE: Needs inspection
            - ❌ POOR: Not recommended
            """)
        
        # Button action
        analyze_btn.click(
            fn=grader.analyze_image,
            inputs=image_input,
            outputs=[result_output]
        )
    
    return demo

def main():
    """Launch the enhanced web interface"""
    print("🚀 Launching Enhanced Crop Quality Assessment System...")
    print("=" * 60)
    
    # Check if model exists
    model_path = 'models/fruit_vegetable_final.pth'
    if not os.path.exists(model_path):
        print("⚠️  Model file not found. Running in DEMO MODE.")
        print("   To use full fresh/rotten classification, download the trained model")
    else:
        print("✅ Model found. Running in ENHANCED MODE with fresh/rotten classification.")
    
    print("\n🌐 Starting web server...")
    print("   The interface will open in your browser shortly.")
    print("   If it doesn't open automatically, visit: http://localhost:7860")
    print("\n   To stop the server, press Ctrl+C in this terminal.")
    print("=" * 60)
    
    try:
        demo = create_enhanced_interface()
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