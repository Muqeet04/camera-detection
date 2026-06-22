import os
import sys
import shutil
import yaml
import torch
from ultralytics import YOLO
import kagglehub

# Append parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config

def download_crowdhuman():
    """Downloads CrowdHuman dataset in YOLO format from Kaggle using kagglehub."""
    print("Downloading CrowdHuman dataset from Kaggle...")
    # This downloads the dataset in YOLO format (images & labels already split)
    path = kagglehub.dataset_download("menhari/crowd-human-crowd-detection")
    print(f"CrowdHuman dataset downloaded to: {path}")
    return path

def train():
    try:
        dataset_path = download_crowdhuman()
    except Exception as e:
        print(f"Kaggle download failed: {e}. Please ensure your Kaggle credentials are set up.")
        return

    # Find the actual dataset root containing train and val folders
    real_dataset_path = dataset_path
    found_paths = False
    for root, dirs, files in os.walk(dataset_path):
        if "train" in dirs and "val" in dirs:
            train_dir = os.path.join(root, "train")
            val_dir = os.path.join(root, "val")
            if os.path.isdir(os.path.join(train_dir, "images")) and os.path.isdir(os.path.join(val_dir, "images")):
                real_dataset_path = root
                found_paths = True
                break

    if found_paths:
        train_images_path = os.path.join(real_dataset_path, "train", "images")
        val_images_path = os.path.join(real_dataset_path, "val", "images")
    else:
        # Fallback to searching any directory containing images/train
        train_images_path = None
        val_images_path = None
        for root, dirs, files in os.walk(dataset_path):
            if "images" in root and "train" in root:
                train_images_path = root
            elif "images" in root and "val" in root:
                val_images_path = root
        
        # Ultimate fallback
        if not train_images_path:
            train_images_path = os.path.join(dataset_path, "images", "train")
        if not val_images_path:
            val_images_path = os.path.join(dataset_path, "images", "val")

    yaml_data = {
        "path": real_dataset_path,
        "train": os.path.relpath(train_images_path, real_dataset_path),
        "val": os.path.relpath(val_images_path, real_dataset_path) if os.path.exists(val_images_path) else os.path.relpath(train_images_path, real_dataset_path),
        "names": {
            0: "person"
        }
    }
    
    yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crowdhuman.yaml")
    print(f"Writing dataset configuration to {yaml_path}...")
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False)

    # Initialize YOLO Model
    # We load the base yolov8n.pt model to transfer-learn from
    model = YOLO("yolov8n.pt")

    # Select device (use GPU if available, CPU if forced or broken)
    device = "cpu"
    if not config.FORCE_CPU and torch.cuda.is_available():
        try:
            # Check GPU capability
            _ = torch.zeros(1).cuda()
            device = 0 # CUDA device 0
        except Exception:
            device = "cpu"
            
    print(f"Starting YOLO fine-tuning on CrowdHuman dataset using device: {device}...")
    
    # Run training
    # We use a small epoch count (e.g. 10 epochs) for demonstration and speed,
    # but the user can increase this to 50 or 100 epochs for full production training.
    try:
        results = model.train(
            data=yaml_path,
            epochs=10,
            imgsz=640,
            batch=16,
            device=device,
            workers=4
        )
        print("YOLO training completed successfully!")
        
        # Locate the best weights
        # Ultralytics saves runs in runs/detect/train/weights/best.pt
        best_weights_src = os.path.join(os.getcwd(), "runs", "detect", "train", "weights", "best.pt")
        best_weights_dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "best_yolo.pt")
        
        if os.path.exists(best_weights_src):
            shutil.copy(best_weights_src, best_weights_dst)
            print(f"SUCCESS: Fine-tuned YOLO weights copied to project root as '{best_weights_dst}'!")
            print("To activate these weights, set YOLO_MODEL_NAME = 'best_yolo.pt' in config.py")
        else:
            print("Warning: Could not find trained weights file. Please search inside 'runs/' directory.")
            
    except Exception as e:
        print(f"Training loop failed: {e}")

if __name__ == "__main__":
    train()
