import os
import shutil
from pathlib import Path

def verify_dataset_structure():
    """Verify that the dataset is organized correctly"""
    train_dir = "dataset/train"
    val_dir = "dataset/val"
    
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print("Dataset directories not found!")
        print("Please ensure your dataset is organized as follows:")
        print("dataset/")
        print("  train/")
        print("    [disease_class_folders]/")
        print("      *.jpg")
        print("  val/")
        print("    [disease_class_folders]/")
        print("      *.jpg")
        return False
    
    train_classes = os.listdir(train_dir)
    val_classes = os.listdir(val_dir)
    
    if set(train_classes) != set(val_classes):
        print("Warning: Training and validation classes don't match!")
        return False
    
    print(f"Found {len(train_classes)} classes in dataset")
    print("Dataset structure verified successfully!")
    return True

def get_class_distribution():
    """Print the number of images in each class"""
    train_dir = "dataset/train"
    
    if not os.path.exists(train_dir):
        print("Dataset not found!")
        return
    
    print("\nClass distribution:")
    print("-" * 30)
    total_images = 0
    
    for class_name in os.listdir(train_dir):
        class_path = os.path.join(train_dir, class_name)
        if os.path.isdir(class_path):
            num_images = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"{class_name}: {num_images} images")
            total_images += num_images
    
    print("-" * 30)
    print(f"Total images: {total_images}")

if __name__ == "__main__":
    print("Verifying dataset structure...")
    if verify_dataset_structure():
        get_class_distribution()
        print("\nDataset is ready for training!")
        print("Run 'python train_plant_disease_model.py' to start training.")