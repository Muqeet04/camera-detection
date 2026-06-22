import os

# Set FORCE_CPU to True to disable CUDA GPU support completely and run entirely on CPU.
# This prevents CUDA runtime/cuDNN engine compilation errors on mismatched installations.
# Override with environment variable: FORCE_CPU=false to enable GPU.
FORCE_CPU = os.environ.get("FORCE_CPU", "true").lower() != "false"

if FORCE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Project Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots")
DB_PATH = os.path.join(BASE_DIR, "metadata.db")
CLASSIFIER_WEIGHTS_PATH = os.path.join(BASE_DIR, "classifier_weights.pkl")

# Create snapshots directory if it doesn't exist
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Model Selection
YOLO_MODEL_NAME = "best_yolo.pt"  # Lightweight and reliable
YOLO_CONF_THRESHOLD = 0.65  # Filter out low-confidence false detections (like chairs)
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Frame Processing Optimization
# Run CLIP classification every N frames per tracked person to save CPU/GPU cycles
CLIP_INFERENCE_INTERVAL = 10 

# Camera source: 0 for default webcam, or an RTSP stream URL, or path to a local video file
CAMERA_SOURCE = 0

# Base categories and ensembled prompts for zero-shot classification
# These categories will also be used in the dropdowns for the correction UI.
# Ensembling multiple prompts averages out word-choice bias and improves accuracy.

GENDER_MAP = {
    "Male": [
        "a photo of a male or man",
        "a photo of a man",
        "surveillance footage of a man",
        "a portrait of a male"
    ],
    "Female": [
        "a photo of a female or woman",
        "a photo of a woman",
        "surveillance footage of a woman",
        "a portrait of a female"
    ]
}

AGE_MAP = {
    "0-12 (Child)": [
        "a photo of a child",
        "a photo of a young kid",
        "a picture of a little boy or girl",
        "a photo of a toddler"
    ],
    "13-19 (Teenager)": [
        "a photo of a teenager",
        "a photo of a young teen",
        "a picture of a teenage boy or girl",
        "a photo of an adolescent"
    ],
    "20-29 (Young Adult)": [
        "a photo of a young adult",
        "a photo of a person in their twenties",
        "a picture of a young man or young woman",
        "surveillance photo of a young adult"
    ],
    "30-49 (Middle-aged Adult)": [
        "a photo of a middle-aged adult",
        "a photo of a person in their thirties or forties",
        "a picture of a mature adult",
        "surveillance photo of a middle-aged person"
    ],
    "50+ (Elderly)": [
        "a photo of an elderly person",
        "a photo of an old man or old woman",
        "a picture of a senior citizen",
        "a photo of a retired person"
    ]
}

COLOR_MAP = {
    "Black": ["a photo of a black shirt or black top", "a person wearing black clothes on top", "black shirt"],
    "White": ["a photo of a white shirt or white top", "a person wearing white clothes on top", "white shirt"],
    "Red": ["a photo of a red shirt or red top", "a person wearing red clothes on top", "red shirt"],
    "Blue": ["a photo of a blue shirt or blue top", "a person wearing blue clothes on top", "blue shirt"],
    "Green": ["a photo of a green shirt or green top", "a person wearing green clothes on top", "green shirt"],
    "Yellow": ["a photo of a yellow shirt or yellow top", "a person wearing yellow clothes on top", "yellow shirt"],
    "Grey": ["a photo of a grey shirt or grey top", "a person wearing grey clothes on top", "grey shirt"],
    "Brown": ["a photo of a brown shirt or brown top", "a person wearing brown clothes on top", "brown shirt"],
    "Pink": ["a photo of a pink shirt or pink top", "a person wearing pink clothes on top", "pink shirt"],
    "Orange": ["a photo of an orange shirt or orange top", "a person wearing orange clothes on top", "orange shirt"],
    "Purple": ["a photo of a purple shirt or purple top", "a person wearing purple clothes on top", "purple shirt"]
}

ACTIVITY_MAP = {
    "Standing": ["a photo of a person standing still", "a person standing", "surveillance of a standing person"],
    "Walking": ["a photo of a person walking", "a person walking down the street", "surveillance of a walking person"],
    "Running": ["a photo of a person running", "a person jogging or running", "surveillance of a running person"],
    "Sitting": ["a photo of a person sitting down", "a person sitting", "surveillance of a sitting person"],
    "Using Phone": ["a photo of a person looking at or using a phone", "a person holding a phone to their ear", "texting on a smartphone"],
    "Carrying Bag": ["a photo of a person carrying a bag, backpack, or handbag", "a person carrying a backpack", "surveillance of a person with a bag"]
}

# Temporal Activity Recognition parameters
VELOCITY_HISTORY_SIZE = 15          # Number of recent frames to track coordinates for speed computation
VELOCITY_STATIONARY_LIMIT = 0.15    # Normalised velocity (heights/sec) below which person is considered stationary
VELOCITY_RUNNING_LIMIT = 0.8        # Normalised velocity (heights/sec) above which person is considered running


