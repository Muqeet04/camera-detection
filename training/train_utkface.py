import os
import sys
import tarfile
import urllib.request
import numpy as np
from PIL import Image
import cv2
import torch
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
import pickle
import kagglehub

# Append parent directory to sys.path so we can import config, models, classifier
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from models import ModelManager
from classifier import CustomClassifierManager

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
UTK_DIR = os.path.join(DATA_DIR, "UTKFace")
TAR_PATH = os.path.join(DATA_DIR, "UTKFace.tar.gz")

def download_and_extract_utkface():
    """Downloads UTKFace dataset from Kaggle using kagglehub."""
    global UTK_DIR
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Check if local UTKFace directory already has images
    if os.path.exists(UTK_DIR) and any(f.endswith('.jpg') for f in os.listdir(UTK_DIR)):
        print("UTKFace dataset already downloaded and extracted.")
        return
        
    print("UTKFace directory not found or empty. Downloading from Kaggle...")
    try:
        # Download from Kaggle
        path = kagglehub.dataset_download("jangedoo/utkface-new")
        print(f"Dataset downloaded to: {path}")
        
        # Find the directory containing the UTKFace images recursively
        target_dir = None
        for root, dirs, files in os.walk(path):
            # Find directory containing many jpg files with utkface naming convention
            jpg_files = [f for f in files if f.endswith(".jpg")]
            if len(jpg_files) > 100:
                # Check if file has the underscore naming pattern
                sample_parts = jpg_files[0].split("_")
                if len(sample_parts) >= 3:
                    target_dir = root
                    break
        
        if target_dir:
            print(f"Found UTKFace image directory at: {target_dir}")
            UTK_DIR = target_dir
        else:
            print("Could not find directory with UTKFace images inside downloaded Kaggle dataset.")
            UTK_DIR = os.path.join(path, "UTKFace")
            
    except Exception as e:
        print(f"Failed downloading from Kaggle: {e}")
        print("Attempting legacy Google Drive fallback...")
        
        # Legacy fallback if Kaggle download fails
        if not os.path.exists(UTK_DIR):
            if not os.path.exists(TAR_PATH):
                url = "https://drive.google.com/uc?export=download&id=0BxYys69jI14kYVM3aVhKS1VhRUk"
                print(f"Downloading from Google Drive: {url}")
                opener = urllib.request.build_opener()
                opener.addheaders = [('User-agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')]
                urllib.request.install_opener(opener)
                try:
                    urllib.request.urlretrieve(url, TAR_PATH)
                    print("Download completed successfully.")
                except Exception as ex:
                    print(f"Failed downloading via python: {ex}. Attempting system wget...")
                    os.system(f'wget --no-check-certificate "{url}" -O "{TAR_PATH}"')
            
            print(f"Extracting {TAR_PATH} to {DATA_DIR}...")
            try:
                with tarfile.open(TAR_PATH, "r:gz") as tar:
                    tar.extractall(path=DATA_DIR)
                print("Extraction completed.")
            except Exception as ex:
                print(f"Extraction failed: {ex}. Trying system tar...")
                os.system(f'tar -xzf "{TAR_PATH}" -C "{DATA_DIR}"')
                
            if os.path.exists(TAR_PATH):
                os.remove(TAR_PATH)

def map_age_to_group(age):
    """Maps exact integer age to project's age group category."""
    if age < 13:
        return "0-12 (Child)"
    elif age < 20:
        return "13-19 (Teenager)"
    elif age < 30:
        return "20-29 (Young Adult)"
    elif age < 50:
        return "30-49 (Middle-aged Adult)"
    else:
        return "50+ (Elderly)"

def train():
    download_and_extract_utkface()
    
    # Initialize models
    model_manager = ModelManager()
    classifier_manager = CustomClassifierManager()
    
    # Collect all image filenames
    all_files = [f for f in os.listdir(UTK_DIR) if f.endswith(".jpg")]
    print(f"Total images available in UTKFace: {len(all_files)}")
    
    # We don't need to encode all 23,000+ files to get a high accuracy linear probe.
    # Processing 6,000 random images is extremely sufficient and keeps feature extraction fast.
    max_images = 6000
    np.random.seed(42)
    selected_files = np.random.choice(all_files, min(max_images, len(all_files)), replace=False)
    
    embeddings = []
    genders = []
    age_groups = []
    
    print("Extracting CLIP embeddings for UTKFace dataset...")
    # Loop over selected files with progress bar
    for filename in tqdm(selected_files):
        # Filename structure: [age]_[gender]_[race]_[date].jpg
        parts = filename.split("_")
        if len(parts) < 3:
            continue
            
        try:
            age = int(parts[0])
            gender_id = int(parts[1])  # 0: Male, 1: Female
        except ValueError:
            continue
            
        gender_label = "Male" if gender_id == 0 else "Female"
        age_label = map_age_to_group(age)
        
        img_path = os.path.join(UTK_DIR, filename)
        
        # Load and extract embedding
        try:
            # OpenCV image load (BGR)
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            emb = model_manager.extract_image_embedding(img)
            if emb is not None:
                embeddings.append(emb)
                genders.append(gender_label)
                age_groups.append(age_label)
        except Exception as e:
            # Skip corrupted images
            continue
            
    if not embeddings:
        print("No embeddings were successfully extracted. Training aborted.")
        return
        
    X = np.array(embeddings)
    print(f"Successfully extracted {len(X)} embeddings of shape {X.shape}")
    
    # Train and update classifiers
    print("Training Gender Classifier...")
    gender_success = classifier_manager.train_attribute("gender", X, genders)
    
    print("Training Age Classifier...")
    age_success = classifier_manager.train_attribute("age", X, age_groups)
    
    if gender_success or age_success:
        classifier_manager.save_weights()
        print("SUCCESS: Pre-trained Gender/Age weights saved to classifier_weights.pkl!")
    else:
        print("FAILED: Model training was unsuccessful.")

if __name__ == "__main__":
    train()
