import torch
from PIL import Image
import numpy as np
from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel
import config

class ModelManager:
    """Handles the initialization and inference for YOLO and CLIP models."""
    def __init__(self):
        # 1. Detect Device
        self.device = "cpu"
        if torch.cuda.is_available():
            try:
                # Run a real compute kernel (matrix multiplication) to verify CUDA capability.
                # "no kernel image is available" will be triggered here.
                x = torch.randn(2, 2).to("cuda")
                y = torch.randn(2, 2).to("cuda")
                _ = torch.matmul(x, y)
                self.device = "cuda"
            except Exception as e:
                print(f"CUDA execution check failed: {e}. Falling back to CPU mode.")
        print(f"Using device: {self.device}")

        # 2. Load YOLO Detection & Tracking Model
        print(f"Loading YOLO Model: {config.YOLO_MODEL_NAME}...")
        self.yolo = YOLO(config.YOLO_MODEL_NAME)
        
        try:
            if self.device == "cuda":
                self.yolo.to(self.device)
        except Exception as e:
            print(f"Failed to place YOLO on CUDA: {e}. Falling back to CPU.")
            self.device = "cpu"
            self.yolo.to("cpu")

        # 3. Load Hugging Face CLIP Model and Processor
        print(f"Loading CLIP Model: {config.CLIP_MODEL_NAME}...")
        try:
            if self.device == "cuda":
                self.clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to(self.device)
            else:
                self.clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to("cpu")
        except Exception as e:
            print(f"Failed to load CLIP on CUDA: {e}. Falling back to CPU.")
            self.device = "cpu"
            self.yolo.to("cpu")
            self.clip_model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to("cpu")

        self.clip_processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
        
        # Set evaluation mode
        self.clip_model.eval()

        # 4. Load Face Detection and Face Age/Gender Classification Models
        print("Loading face detection and classification models...")
        try:
            from huggingface_hub import hf_hub_download
            import os
            
            # Download face detection model from HuggingFace
            fd_model_path = hf_hub_download(repo_id="arnabdhar/YOLOv8-Face-Detection", filename="model.pt")
            self.fd_model = YOLO(fd_model_path)
            
            # Load local age/gender classification models
            self.gd_model = YOLO(os.path.join(config.BASE_DIR, "models", "gender.pt"))
            self.ad_model = YOLO(os.path.join(config.BASE_DIR, "models", "age.pt"))
            
            if self.device == "cuda":
                self.fd_model.to(self.device)
                self.gd_model.to(self.device)
                self.ad_model.to(self.device)
                
            print("Successfully loaded face detection, age, and gender classification models.")
        except Exception as e:
            print(f"Failed to load face detection or classification models: {e}. Fallback to CLIP will be used.")
            self.fd_model = None
            self.gd_model = None
            self.ad_model = None

        # 5. Load Human Action Recognition ViT Model
        print("Loading Human Action Recognition ViT Model...")
        try:
            from transformers import pipeline
            self.activity_pipe = pipeline(
                "image-classification",
                model="rvv-karma/Human-Action-Recognition-VIT-Base-patch16-224"
            )
            print("Successfully loaded Human Action Recognition ViT Model.")
        except Exception as e:
            print(f"Failed to load Human Action Recognition ViT Model: {e}. Fallback to CLIP will be used.")
            self.activity_pipe = None

        # 6. Load U2Net Cloth Segmentation Model
        print("Loading U2Net Cloth Segmentation Model...")
        try:
            import sys
            import os
            sys.path.append(os.path.join(config.BASE_DIR, "cloth-segmentation"))
            from networks import U2NET
            
            self.seg_model = U2NET(in_ch=3, out_ch=4)
            self.seg_model.load_state_dict(
                torch.load(
                    os.path.join(config.BASE_DIR, "cloth-segmentation", "trained_checkpoint", "cloth_segm.pth"),
                    map_location="cpu"
                )
            )
            self.seg_model.eval()
            
            if self.device == "cuda":
                self.seg_model.to(self.device)
                
            print("Successfully loaded U2Net Cloth Segmentation Model.")
        except Exception as e:
            print(f"Failed to load U2Net Cloth Segmentation Model: {e}. Fallback to CLIP will be used.")
            self.seg_model = None


    def get_yolo_model(self):
        return self.yolo

    def compute_text_embeddings(self):
        """Pre-computes text embeddings for all categories/prompts in config.
        
        Returns a dict structure:
        {
            'gender': { 'Male': np.array, 'Female': np.array },
            'age': { ... },
            ...
        }
        """
        print("Pre-computing CLIP text embeddings for prompts...")
        embeddings = {
            "gender": {},
            "age": {},
            "color": {},
            "activity": {}
        }
        
        maps = {
            "gender": config.GENDER_MAP,
            "age": config.AGE_MAP,
            "color": config.COLOR_MAP,
            "activity": config.ACTIVITY_MAP
        }

        with torch.no_grad():
            for attr, category_map in maps.items():
                for category, prompts in category_map.items():
                    # Support prompt ensembling (prompts can be a list or a single string)
                    if isinstance(prompts, list):
                        emb_list = []
                        for prompt in prompts:
                            inputs = self.clip_processor(text=[prompt], return_tensors="pt", padding=True).to(self.device)
                            text_features = self.clip_model.get_text_features(**inputs)
                            if not isinstance(text_features, torch.Tensor):
                                text_features = text_features.pooler_output
                            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                            emb_list.append(text_features)
                        stacked = torch.stack(emb_list)
                        text_features = torch.mean(stacked, dim=0)
                        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    else:
                        inputs = self.clip_processor(text=[prompts], return_tensors="pt", padding=True).to(self.device)
                        text_features = self.clip_model.get_text_features(**inputs)
                        if not isinstance(text_features, torch.Tensor):
                            text_features = text_features.pooler_output
                        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                        
                    embeddings[attr][category] = text_features.cpu().numpy().flatten()
                    
        print("Text embeddings pre-computation completed.")
        return embeddings

    def extract_image_embedding(self, cv2_image):
        """Extracts and normalizes the CLIP image embedding for a cropped frame.
        
        Args:
            cv2_image: Cropped BGR image from OpenCV (numpy array)
            
        Returns:
            1D numpy array representing the 512-dim embedding.
        """
        if cv2_image is None or cv2_image.size == 0:
            return None

        # Convert OpenCV BGR to RGB PIL Image
        rgb_image = cv2_image[:, :, ::-1]
        pil_image = Image.fromarray(rgb_image)

        # Process and extract features
        with torch.no_grad():
            inputs = self.clip_processor(images=pil_image, return_tensors="pt").to(self.device)
            image_features = self.clip_model.get_image_features(**inputs)
            
            # If features are wrapped in BaseModelOutputWithPooling, extract the raw tensor
            if not isinstance(image_features, torch.Tensor):
                image_features = image_features.pooler_output
                
            # Normalize the embedding
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Convert to CPU numpy array
            embedding = image_features.cpu().numpy().flatten()
            
        return embedding
