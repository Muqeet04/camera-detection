# Training in Google Colab

Google Colab provides free GPU runtimes (like the T4 GPU) which can speed up training by 10x-50x compared to running on a standard CPU.

---

## Step 1: Prepare Your Project Zip

To avoid uploading large virtual environments or past training runs, create a zip file containing only the core code files. 

From your terminal in the **project root directory**, run:
```bash
zip -r camera_detection.zip . -x "venv/*" "runs/*" "snapshots/*" "*.db" "*.pt" "*.pkl" "__pycache__/*" "*/__pycache__/*"
```
This will create a lightweight `camera_detection.zip` file containing only the source code.

---

## Step 2: Open Google Colab and Setup GPU
1. Go to [Google Colab](https://colab.research.google.com/).
2. Create a new notebook.
3. Enable GPU acceleration:
   - Click on **Runtime** in the top menu.
   - Select **Change runtime type**.
   - Under **Hardware accelerator**, choose **T4 GPU** (or any available GPU).
   - Click **Save**.

---

## Step 3: Run the Following Cells in Colab

Copy and paste these cells into your Google Colab notebook to run the training process.

### Cell 1: Upload and Unzip Code
```python
# Upload the camera_detection.zip file we created in Step 1
from google.colab import files
uploaded = files.upload()

# Unzip the project
!unzip camera_detection.zip -d /content/camera_detection
%cd /content/camera_detection
```

### Cell 2: Install Dependencies
```python
# Install the exact required dependencies
!pip install -r requirements.txt
```

### Cell 3: Configure to use Colab GPU
```python
# Modify config.py to set FORCE_CPU = False so the models utilize the GPU
with open("config.py", "r") as f:
    lines = f.readlines()

with open("config.py", "w") as f:
    for line in lines:
        if line.strip().startswith("FORCE_CPU ="):
            f.write("FORCE_CPU = False\n")
        else:
            f.write(line)

print("Successfully configured config.py to use GPU!")
```

### Cell 4: Login to Kaggle (For Dataset Download)
```python
# You will be prompted to enter your Kaggle Username and API Key.
# If you don't have one, go to Kaggle -> Settings -> 'Create New Token' to download kaggle.json
import kagglehub
kagglehub.login()
```

### Cell 5: Run YOLO Fine-Tuning (Person Detection)
```python
!python training/train_yolo.py
```

### Cell 6: Run UTKFace Training (Age/Gender Classification)
```python
!python training/train_utkface.py
```

### Cell 7: Run PA-100K Training (Activity/Color Classification)
```python
!python training/train_pa100k.py
```

### Cell 8: Download Trained Weights Back to Your PC
```python
# Zip and download your newly trained weights
!zip trained_weights.zip best_yolo.pt classifier_weights.pkl

from google.colab import files
files.download('trained_weights.zip')
```

---

## Step 4: Apply the Weights Locally

1. Once `trained_weights.zip` is downloaded to your computer, extract it.
2. Move `best_yolo.pt` and `classifier_weights.pkl` to your local project root folder (`/home/muqeet/Desktop/Camera Detection/`).
3. Make sure `YOLO_MODEL_NAME = "best_yolo.pt"` is set in your local `config.py` to use your fine-tuned person detector.
