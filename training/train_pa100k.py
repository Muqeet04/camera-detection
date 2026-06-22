import os
import sys
import numpy as np
import scipy.io as sio
from PIL import Image
import cv2
import torch
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
import kagglehub

# Append parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from models import ModelManager
from classifier import CustomClassifierManager

def download_pa100k():
    """Downloads PA-100K dataset from Kaggle using kagglehub."""
    print("Downloading PA-100K dataset using kagglehub...")
    # Try different Kaggle datasets of PA-100K
    for dataset_slug in ["yuulind/pa-100k", "outdoor-surveillance-cameras-images/pa100k", "anirudhdantuluri/pa100k"]:
        try:
            print(f"Attempting to download {dataset_slug}...")
            path = kagglehub.dataset_download(dataset_slug)
            print(f"PA-100K dataset downloaded successfully to: {path}")
            return path
        except Exception as e:
            print(f"Failed to download {dataset_slug}: {e}")
            
    raise RuntimeError("Failed to download any PA-100K dataset from Kaggle.")

def train():
    try:
        dataset_path = download_pa100k()
    except Exception as e:
        print(f"Kaggle download failed: {e}. Please ensure your Kaggle credentials are set up or download the dataset manually.")
        return
        
    mat_path = os.path.join(dataset_path, "annotation.mat")
    if not os.path.exists(mat_path):
        # Alternate path structure search
        print(f"Mat file not found at {mat_path}. Searching in directory...")
        for root, dirs, files in os.walk(dataset_path):
            if "annotation.mat" in files:
                mat_path = os.path.join(root, "annotation.mat")
                dataset_path = root
                break
                
    if not os.path.exists(mat_path):
        print(f"CRITICAL ERROR: annotation.mat not found inside the downloaded dataset.")
        return

    print(f"Loading annotations from {mat_path}...")
    mat = sio.loadmat(mat_path)
    
    if 'annotation' in mat:
        annotation = mat['annotation']
        # Extract training filenames and labels (nested MATLAB structure format)
        train_images_name = [x[0][0] for x in annotation['train_images_name'][0][0]]
        train_labels = annotation['train_label'][0][0] # Shape: (80000, 26)
    else:
        # Flat MATLAB format (used in yuulind/pa-100k)
        print("Dataset is in flat MATLAB format. Parsing flat structure...")
        raw_names = mat['train_images_name']
        train_images_name = []
        for img in raw_names:
            while isinstance(img, (list, np.ndarray)) and len(img) > 0:
                img = img[0]
            if isinstance(img, bytes):
                img = img.decode('utf-8')
            train_images_name.append(str(img))
            
        train_labels = mat['train_label']
        while len(train_labels.shape) > 2:
            if train_labels.shape[0] == 1:
                train_labels = train_labels[0]
            elif train_labels.shape[-1] == 1:
                train_labels = train_labels[..., 0]
            else:
                break
    
    print(f"Loaded {len(train_images_name)} training samples.")
    
    # Initialize models
    model_manager = ModelManager()
    classifier_manager = CustomClassifierManager()
    
    # We will process 5000 random images to train our classifiers efficiently
    max_images = 5000
    np.random.seed(42)
    indices = np.random.choice(len(train_images_name), min(max_images, len(train_images_name)), replace=False)
    
    # Color mappings: PA-100K attributes:
    # 18: Black, 19: White, 20: Red, 21: Blue, 22: Green, 23: Gray, 24: Orange, 25: Pink
    color_indices = {
        18: "Black",
        19: "White",
        20: "Red",
        21: "Blue",
        22: "Green",
        23: "Grey",
        24: "Orange",
        25: "Pink"
    }
    
    # Activity mapping indices:
    # 11: Backpack, 10: ShoulderBag, 9: HandBag -> "Carrying Bag"
    # 12: Hold objects in front -> "Using Phone" (or "Carrying Bag")
    
    full_embeddings = []
    torso_embeddings = []
    
    genders = []
    age_groups = []
    colors = []
    activities = []
    
    # Find the image directory
    img_dir = os.path.join(dataset_path, "release_data", "release_data")
    if not os.path.exists(img_dir):
        # Look recursively for the release_data directory
        for root, dirs, files in os.walk(dataset_path):
            if len(files) > 1000 and files[0].endswith(".jpg"):
                img_dir = root
                break
                
    print(f"Using image directory: {img_dir}")
    
    print("Extracting CLIP embeddings for PA-100K dataset attributes...")
    for idx in tqdm(indices):
        img_name = train_images_name[idx]
        labels = train_labels[idx] # 26 elements binary array
        
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            continue
            
        try:
            # OpenCV image load (BGR)
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            h, w = img.shape[:2]
            
            # --- Parse Labels ---
            # 1. Gender (Attribute index 0 is Female)
            gender_label = "Female" if labels[0] == 1 else "Male"
            
            # 2. Age (3: Under 18, 2: 18-60, 1: Over 60)
            if labels[3] == 1:
                age_label = "13-19 (Teenager)"
            elif labels[1] == 1:
                age_label = "50+ (Elderly)"
            else:
                age_label = "30-49 (Middle-aged Adult)" # Default/bulk adult category
                
            # 3. Shirt Color (indexes 18 to 25)
            shirt_color = None
            for idx_col, col_name in color_indices.items():
                if labels[idx_col] == 1:
                    shirt_color = col_name
                    break
            if shirt_color is None:
                # If no specific color attribute is true, skip this image for color training
                pass
                
            # 4. Activity
            if labels[11] == 1 or labels[10] == 1 or labels[9] == 1:
                activity_label = "Carrying Bag"
            elif labels[12] == 1:
                activity_label = "Using Phone"
            else:
                # PA-100K images are mostly standing/walking pedestrians
                # Without motion data, we can't distinguish — default to Standing
                activity_label = "Standing"
            
            # --- Extract features ---
            # Full body crop (for Gender, Age, Activity)
            full_emb = model_manager.extract_image_embedding(img)
            if full_emb is not None:
                full_embeddings.append(full_emb)
                genders.append(gender_label)
                age_groups.append(age_label)
                activities.append(activity_label)
                
            # Torso crop (for Shirt Color)
            if shirt_color is not None:
                # Take upper 15% to 50% region representing shirt
                y_start = max(0, int(0.15 * h))
                y_end = int(0.50 * h)
                x_start = max(0, int(0.1 * w))
                x_end = int(0.9 * w)
                torso_crop = img[y_start:y_end, x_start:x_end]
                
                torso_emb = model_manager.extract_image_embedding(torso_crop)
                if torso_emb is not None:
                    torso_embeddings.append(torso_emb)
                    colors.append(shirt_color)
                    
        except Exception as e:
            continue
            
    if not full_embeddings:
        print("No embeddings were successfully extracted. Training aborted.")
        return
        
    X_full = np.array(full_embeddings)
    X_torso = np.array(torso_embeddings)
    print(f"Extracted {len(X_full)} full body embeddings and {len(X_torso)} torso embeddings.")
    
    # Train classifiers
    print("Training Gender Classifier...")
    classifier_manager.train_attribute("gender", X_full, genders)
    
    print("Training Age Classifier...")
    classifier_manager.train_attribute("age", X_full, age_groups)
    
    print("Training Activity Classifier...")
    classifier_manager.train_attribute("activity", X_full, activities)
    
    if len(colors) >= 2:
        print("Training Shirt Color Classifier...")
        classifier_manager.train_attribute("color", X_torso, colors)
        
    # Save all trained weights
    classifier_manager.save_weights()
    print("SUCCESS: Pre-trained weights for all 4 attributes saved to classifier_weights.pkl!")

if __name__ == "__main__":
    train()
