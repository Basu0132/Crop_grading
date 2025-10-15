# explore_dataset.py
import os
import matplotlib.pyplot as plt

def analyze_dataset_structure(base_path):
    """Analyze and print dataset structure"""
    for split in ['train', 'test']:
        split_path = os.path.join(base_path, split)
        if os.path.exists(split_path):
            print(f"\n{split.upper()} SET:")
            for class_name in os.listdir(split_path):
                class_path = os.path.join(split_path, class_name)
                if os.path.isdir(class_path):
                    num_images = len([f for f in os.listdir(class_path) 
                                    if f.endswith(('.jpg', '.png', '.jpeg'))])
                    print(f"  {class_name}: {num_images} images")

if __name__ == "__main__":
    # You'll download a small sample locally for testing
    dataset_path = "data\\results\\sample_fruits"  # We'll create this next
    analyze_dataset_structure(dataset_path)
    