import cv2
import os
import time
import threading
import sqlite3
import numpy as np
from collections import Counter
import config
import db

class ThreadedVideoStream:
    """A thread-safe class to read video streams (especially RTSP CCTV feeds)
    without buffering latency by running the grabber in a background thread.
    Supports YouTube URLs using cap-from-youtube.
    """
    def __init__(self, source=config.CAMERA_SOURCE):
        self.source = source
        self.cap = self._get_capture(source)
        
        # Set buffer size to 1 for real-time streaming
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.ret = False
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        
    def _get_capture(self, source):
        """Resolves source and returns a cv2.VideoCapture object (supports YouTube via yt-dlp)."""
        if isinstance(source, str) and ("youtube.com" in source or "youtu.be" in source):
            import yt_dlp
            # Add Deno to PATH so yt-dlp can locate it (auto-detect home directory)
            deno_bin = os.path.join(os.path.expanduser("~"), ".deno", "bin")
            if os.path.isdir(deno_bin) and deno_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = deno_bin + ":" + os.environ.get("PATH", "")
            try:
                ydl_opts = {
                    'format': 'best[height<=720]/best',  # Prefer 720p or lower, fallback to best
                    'quiet': True,
                    'no_warnings': True,
                    'remote_components': ['ejs:github'],  # Allow downloading Deno signature solver scripts
                }
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(source, download=False)
                    stream_url = info['url']
                    cap = cv2.VideoCapture(stream_url)
                    if cap is not None and cap.isOpened():
                        return cap
            except Exception as e:
                print(f"Failed to resolve YouTube stream: {e}")
        return cv2.VideoCapture(source)

    def start(self):
        if self.running:
            return self
        self.running = True
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def _update(self):
        while self.running:
            if not self.cap.isOpened():
                print("Camera connection lost. Reconnecting...")
                time.sleep(2)
                self.cap = self._get_capture(self.source)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue
                
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
                
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            # Return a copy of the frame to avoid race conditions during drawing
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return False, None

    def stop(self):
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()


class FrameProcessor:
    """Processes video frames, runs YOLO tracking, extracts crops, and manages
    CLIP predictions and temporal smoothing.
    """
    def __init__(self, model_manager, classifier_manager):
        self.model_manager = model_manager
        self.classifier_manager = classifier_manager
        
        # Initialize the database
        db.init_db()
        
        # Track history: {track_id: { 'predictions': {attr: [votes]}, 'best_bbox_area': float, 'snapshot_saved': bool, 'frames_since_inference': int }}
        self.history = {}

    def get_upper_body_mask(self, person_crop):
        """Returns binary mask of upper body clothing (shirt region) using U2Net."""
        if (not hasattr(self.model_manager, "seg_model") or self.model_manager.seg_model is None 
                or person_crop is None or person_crop.size == 0):
            return None
        try:
            from torchvision import transforms
            from PIL import Image
            import torch
            
            transform = transforms.Compose([
                transforms.Resize((768, 768)),
                transforms.ToTensor(),
                transforms.Normalize([0.5]*3, [0.5]*3),
            ])
            img_pil = Image.fromarray(cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB))
            inp = transform(img_pil).unsqueeze(0).to(self.model_manager.device)
            
            with torch.no_grad():
                out = self.model_manager.seg_model(inp)[0]  # shape: (1, 4, H, W)
                
            # Upper body mask is channel 1
            upper_mask = out[0, 1].cpu().numpy()
            upper_mask = (upper_mask > 0.5).astype(np.uint8) * 255
            return cv2.resize(upper_mask, (person_crop.shape[1], person_crop.shape[0]))
        except Exception as e:
            print(f"Error extracting shirt mask: {e}")
            return None

    def get_dominant_color(self, person_crop, mask):
        """Extract dominant shirt color from masked region using HSV."""
        if mask is None:
            return None
        try:
            shirt_pixels = person_crop[mask > 128]
            if len(shirt_pixels) < 100:
                return None

            # Convert to HSV for robust color naming
            shirt_bgr = shirt_pixels.reshape(-1, 1, 3).astype(np.uint8)
            shirt_hsv = cv2.cvtColor(shirt_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)

            # Use median HSV to avoid noise
            h = np.median(shirt_hsv[:, 0])   # Hue 0-179
            s = np.median(shirt_hsv[:, 1])   # Saturation 0-255
            v = np.median(shirt_hsv[:, 2])   # Value 0-255

            return self.hsv_to_color_name(h, s, v)
        except Exception as e:
            print(f"Error calculating dominant color: {e}")
            return None

    def hsv_to_color_name(self, h, s, v):
        """Map HSV values to human-readable color names matching config."""
        if v < 50:
            return "Black"
        if s < 40:
            if v > 200: 
                return "White"
            return "Grey"
        # Hue ranges (OpenCV: H is 0-179)
        if h < 10 or h > 170: 
            return "Red"
        if 10 <= h < 25:        
            return "Orange"
        if 25 <= h < 35:        
            return "Yellow"
        if 35 <= h < 85:        
            return "Green"
        if 85 <= h < 125:       
            return "Blue"
        if 125 <= h < 145:      
            return "Purple"
        if 145 <= h < 170:      
            return "Pink"
        return "unknown"

    def get_mode_prediction(self, track_id, attribute):
        """Returns the most frequent prediction for a given attribute."""
        if track_id not in self.history or attribute not in self.history[track_id]["predictions"]:
            return None
        votes = self.history[track_id]["predictions"][attribute]
        if not votes:
            return None
        # Return majority vote
        return Counter(votes).most_common(1)[0][0]

    def calculate_track_velocity(self, track_info):
        """Calculates normalized velocity (movement in body heights per second)."""
        history = track_info.get("bbox_history", [])
        if len(history) < 2:
            return 0.0
            
        # We calculate the speed between the oldest and newest records in history
        first = history[0]
        last = history[-1]
        
        dx = last[0] - first[0]
        dy = last[1] - first[1]
        dt = last[3] - first[3]
        
        if dt <= 0:
            return 0.0
            
        pixel_displacement = np.sqrt(dx**2 + dy**2)
        # Normalize displacement by the average height of the person in this window
        avg_height = np.mean([h[2] for h in history])
        if avg_height <= 0:
            return 0.0
            
        height_displacement = pixel_displacement / avg_height
        velocity = height_displacement / dt  # heights per second
        return velocity

    def process_frame(self, frame):
        """Processes a single frame: runs YOLO tracking, runs CLIP inference,
        saves snapshots, updates the database, and returns the annotated frame.
        """
        yolo_model = self.model_manager.get_yolo_model()
        
        # Run tracking (classes=0 is 'person' class in COCO)
        results = yolo_model.track(
            frame, 
            persist=True, 
            classes=[0], 
            conf=config.YOLO_CONF_THRESHOLD, 
            verbose=False, 
            device=self.model_manager.device
        )
        
        annotated_frame = frame.copy()
        
        if not results or len(results) == 0:
            return annotated_frame
            
        result = results[0]
        boxes = result.boxes
        
        # Get active track IDs in this frame
        active_track_ids = []
        
        processed_boxes = []
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                # YOLO tracking might not assign an ID to a person in the first few frames
                if box.id is None:
                    continue
                    
                # Bounding box coordinates
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = xyxy
                
                # Check for duplicate overlapping boxes (IoU > 0.6)
                is_duplicate = False
                for prev_box in processed_boxes:
                    xi1 = max(x1, prev_box[0])
                    yi1 = max(y1, prev_box[1])
                    xi2 = min(x2, prev_box[2])
                    yi2 = min(y2, prev_box[3])
                    
                    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
                    box1_area = (x2 - x1) * (y2 - y1)
                    box2_area = (prev_box[2] - prev_box[0]) * (prev_box[3] - prev_box[1])
                    union_area = box1_area + box2_area - inter_area
                    
                    iou = inter_area / union_area if union_area > 0 else 0.0
                    if iou > 0.6:
                        is_duplicate = True
                        break
                if is_duplicate:
                    continue
                processed_boxes.append(xyxy)
                
                track_id = int(box.id[0].item())
                active_track_ids.append(track_id)
                
                # Calculate bounding box area
                w = x2 - x1
                h = y2 - y1
                bbox_area = w * h
                
                # Initialize history for new track
                if track_id not in self.history:
                    self.history[track_id] = {
                        "predictions": {
                            "gender": [],
                            "age": [],
                            "color": [],
                            "activity": []
                        },
                        "best_bbox_area": 0.0,
                        "snapshot_saved": False,
                        "frames_since_inference": config.CLIP_INFERENCE_INTERVAL,  # Trigger inference immediately
                        "last_seen_time": time.time(),
                        "cached_full_emb": None,
                        "cached_torso_emb": None,
                        "bbox_history": []  # List of tuples: (x_center, y_center, bbox_height, timestamp)
                    }
                
                track_info = self.history[track_id]
                track_info["frames_since_inference"] += 1
                track_info["last_seen_time"] = time.time()
                
                # Append coordinates for temporal activity tracking
                x_center = (x1 + x2) / 2.0
                y_center = (y1 + y2) / 2.0
                track_info["bbox_history"].append((x_center, y_center, h, time.time()))
                
                # Keep history size limited to config.VELOCITY_HISTORY_SIZE
                if len(track_info["bbox_history"]) > config.VELOCITY_HISTORY_SIZE:
                    track_info["bbox_history"].pop(0)
                
                # Crop logic
                # 1. Full Body Crop (Age, Gender, Activity)
                # Expand bounding box slightly to capture full silhouette
                h_pad = int(h * 0.05)
                w_pad = int(w * 0.05)
                y1_pad = max(0, y1 - h_pad)
                y2_pad = min(frame.shape[0], y2 + h_pad)
                x1_pad = max(0, x1 - w_pad)
                x2_pad = min(frame.shape[1], x2 + w_pad)
                full_crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]
                
                # 2. Torso Crop (Shirt Color) - middle-upper body
                y1_torso = max(0, int(y1 + 0.15 * h))
                y2_torso = int(y1 + 0.5 * h)
                x1_torso = max(0, int(x1 + 0.1 * w))
                x2_torso = int(x1 + 0.9 * w)
                torso_crop = frame[y1_torso:y2_torso, x1_torso:x2_torso]
                
                # Run CLIP Inference if interval reached
                if track_info["frames_since_inference"] >= config.CLIP_INFERENCE_INTERVAL:
                    track_info["frames_since_inference"] = 0
                    
                    # Extract full body features
                    full_emb = self.model_manager.extract_image_embedding(full_crop)
                    # Extract torso features
                    torso_emb = self.model_manager.extract_image_embedding(torso_crop)
                    
                    # Cache embeddings for snapshot saving (avoids redundant inference)
                    track_info["cached_full_emb"] = full_emb
                    track_info["cached_torso_emb"] = torso_emb
                    
                    # 1. Try Face-First Classification for Age & Gender
                    face_gender_pred = None
                    face_age_pred = None
                    
                    if (hasattr(self.model_manager, "fd_model") and self.model_manager.fd_model is not None 
                            and full_crop is not None and full_crop.size > 0):
                        try:
                            # Run face detection on full body crop
                            fd_out = self.model_manager.fd_model(full_crop, verbose=False)
                            fd_boxes = fd_out[0].boxes
                            if fd_boxes is not None and len(fd_boxes) > 0:
                                # Get face with highest confidence
                                best_face_idx = int(fd_boxes.conf.argmax().item())
                                if fd_boxes.conf[best_face_idx].item() > 0.55:
                                    fb = fd_boxes.xyxy[best_face_idx].cpu().numpy().astype(int)
                                    # Ensure face coordinates are within crop bounds
                                    f_x1, f_y1, f_x2, f_y2 = fb
                                    f_x1 = max(0, f_x1)
                                    f_y1 = max(0, f_y1)
                                    f_x2 = min(full_crop.shape[1], f_x2)
                                    f_y2 = min(full_crop.shape[0], f_y2)
                                    
                                    face_crop = full_crop[f_y1:f_y2, f_x1:f_x2]
                                    if face_crop.size > 0:
                                        # Run gender face classifier
                                        gd_out = self.model_manager.gd_model(face_crop, verbose=False)
                                        gd_idx = gd_out[0].probs.top1
                                        gd_lbl = gd_out[0].names[gd_idx].lower()
                                        face_gender_pred = "Female" if "female" in gd_lbl else "Male"
                                        
                                        # Run age face classifier
                                        ad_out = self.model_manager.ad_model(face_crop, verbose=False)
                                        ad_idx = ad_out[0].probs.top1
                                        ad_lbl = ad_out[0].names[ad_idx] # Format: '0-12', '13-20', '21-44', '45-64', '65+'
                                        
                                        # Map age class to config age categories
                                        if ad_lbl == '0-12':
                                            face_age_pred = "0-12 (Child)"
                                        elif ad_lbl == '13-20':
                                            face_age_pred = "13-19 (Teenager)"
                                        elif ad_lbl == '21-44':
                                            # Use CLIP to resolve between Young Adult (20-29) and Middle-aged Adult (30-49)
                                            # using the already-extracted full body embedding.
                                            resolved_age = "20-29 (Young Adult)"  # Default fallback
                                            if (full_emb is not None 
                                                    and "age" in self.classifier_manager.text_embeddings 
                                                    and "20-29 (Young Adult)" in self.classifier_manager.text_embeddings["age"] 
                                                    and "30-49 (Middle-aged Adult)" in self.classifier_manager.text_embeddings["age"]):
                                                
                                                flat_emb = full_emb.flatten()
                                                norm_emb = flat_emb / (np.linalg.norm(flat_emb) + 1e-8)
                                                
                                                emb_young = self.classifier_manager.text_embeddings["age"]["20-29 (Young Adult)"].flatten()
                                                emb_middle = self.classifier_manager.text_embeddings["age"]["30-49 (Middle-aged Adult)"].flatten()
                                                
                                                norm_young = emb_young / (np.linalg.norm(emb_young) + 1e-8)
                                                norm_middle = emb_middle / (np.linalg.norm(emb_middle) + 1e-8)
                                                
                                                sim_young = float(np.dot(norm_emb, norm_young))
                                                sim_middle = float(np.dot(norm_emb, norm_middle))
                                                
                                                if sim_middle > sim_young:
                                                    resolved_age = "30-49 (Middle-aged Adult)"
                                            face_age_pred = resolved_age
                                        elif ad_lbl in ['45-64', '65+']:
                                            face_age_pred = "50+ (Elderly)"
                        except Exception as e:
                            print(f"Error during face-based classification: {e}")

                    # 2. Assign predictions with Fallback to CLIP
                    if full_emb is not None:
                        # Use face-based gender prediction if found, else fall back to full body crop with CLIP
                        if face_gender_pred is not None:
                            gender_pred = face_gender_pred
                        else:
                            gender_pred = self.classifier_manager.predict("gender", full_emb, config.GENDER_MAP)
                            
                        # Use face-based age prediction if found, else fall back to full body crop with CLIP
                        if face_age_pred is not None:
                            age_pred = face_age_pred
                        else:
                            age_pred = self.classifier_manager.predict("age", full_emb, config.AGE_MAP)
                            
                        # Determine temporal velocity-based activity first
                        velocity = self.calculate_track_velocity(track_info)
                        temporal_activity = None
                        if len(track_info["bbox_history"]) >= 5:
                            if velocity < config.VELOCITY_STATIONARY_LIMIT:
                                aspect_ratio = w / h
                                temporal_activity = "Sitting" if aspect_ratio > 0.52 else "Standing"
                            elif velocity >= config.VELOCITY_RUNNING_LIMIT:
                                temporal_activity = "Running"
                            else:
                                temporal_activity = "Walking"

                        # 3. Predict Activity using ViT Human Action Recognition Model
                        vit_activity_pred = None
                        if (hasattr(self.model_manager, "activity_pipe") and self.model_manager.activity_pipe is not None 
                                and full_crop is not None and full_crop.size > 0):
                            try:
                                from PIL import Image
                                pil_img = Image.fromarray(cv2.cvtColor(full_crop, cv2.COLOR_BGR2RGB))
                                vit_res = self.model_manager.activity_pipe(pil_img, top_k=1)
                                if vit_res and len(vit_res) > 0:
                                    vit_label = vit_res[0]["label"]
                                    vit_score = vit_res[0]["score"]
                                    if vit_score > 0.4:
                                        # Map ViT actions to standard categories
                                        label_lower = vit_label.lower()
                                        if label_lower in ["calling", "texting"]:
                                            vit_activity_pred = "Using Phone"
                                        elif label_lower == "running":
                                            vit_activity_pred = "Running"
                                        elif label_lower in ["sitting", "sleeping", "using laptop"]:
                                            vit_activity_pred = "Sitting"
                                        elif label_lower in ["cycling", "dancing", "fighting"]:
                                            vit_activity_pred = "Walking"
                                        elif label_lower in ["drinking", "eating", "hugging", "clapping", "laughing", "listening to music"]:
                                            vit_activity_pred = "Standing"
                            except Exception as e:
                                print(f"Error during ViT activity recognition: {e}")

                        # Combine static predictions (with semantic actions like Phone/Bag) with velocity-based motion classifications
                        if vit_activity_pred is not None:
                            static_activity = vit_activity_pred
                        else:
                            static_activity = self.classifier_manager.predict("activity", full_emb, config.ACTIVITY_MAP)

                        if temporal_activity is not None:
                            if static_activity in ["Using Phone", "Carrying Bag"]:
                                activity_pred = static_activity
                            else:
                                activity_pred = temporal_activity
                        else:
                            activity_pred = static_activity
                        
                        track_info["predictions"]["gender"].append(gender_pred)
                        track_info["predictions"]["age"].append(age_pred)
                        track_info["predictions"]["activity"].append(activity_pred)
                        
                    if torso_emb is not None:
                        # 4. Predict Shirt Color using U2Net Segmentation + HSV dominant color
                        u2net_color = None
                        if (hasattr(self.model_manager, "seg_model") and self.model_manager.seg_model is not None 
                                and full_crop is not None and full_crop.size > 0):
                            try:
                                mask = self.get_upper_body_mask(full_crop)
                                u2net_color = self.get_dominant_color(full_crop, mask)
                            except Exception as e:
                                print(f"Error extracting U2Net shirt color: {e}")
                                
                        if u2net_color is not None and u2net_color != "unknown":
                            color_pred = u2net_color
                        else:
                            color_pred = self.classifier_manager.predict("color", torso_emb, config.COLOR_MAP)
                        track_info["predictions"]["color"].append(color_pred)
                
                # Fetch smoothed majority predictions
                gender = self.get_mode_prediction(track_id, "gender") or "Unknown"
                age = self.get_mode_prediction(track_id, "age") or "Unknown"
                color = self.get_mode_prediction(track_id, "color") or "Unknown"
                activity = self.get_mode_prediction(track_id, "activity") or "Unknown"
                
                # Save snapshot if this frame has the largest bounding box area (closest/clearest view)
                if bbox_area > track_info["best_bbox_area"] and full_crop.size > 0:
                    track_info["best_bbox_area"] = bbox_area
                    
                    # Define filename with millisecond timestamp for uniqueness
                    snapshot_filename = f"track_{track_id}_{int(time.time() * 1000)}.jpg"
                    snapshot_path = os.path.join(config.SNAPSHOT_DIR, snapshot_filename)
                    
                    # Save the person crop (not the full frame) for review accuracy
                    cv2.imwrite(snapshot_path, full_crop)
                    
                    # Reuse cached embeddings from the latest CLIP inference pass
                    emb = track_info.get("cached_full_emb")
                    torso_emb_save = track_info.get("cached_torso_emb")
                    
                    # Save or Update Database record
                    # Check if database already has a record for this track_id
                    conn = db.get_connection()
                    try:
                        cursor = conn.cursor()
                        cursor.execute("SELECT id, image_path, is_reviewed FROM detections WHERE track_id = ?", (track_id,))
                        db_row = cursor.fetchone()
                        
                        if db_row is None:
                            # Insert new record
                            db.save_detection(track_id, snapshot_path, gender, age, color, activity, emb, torso_emb_save)
                        else:
                            db_id, old_img_path, is_reviewed = db_row
                            # If the user has not reviewed this detection yet, update with higher quality
                            if not is_reviewed:
                                # Remove the old snapshot file only if it is different from the new path
                                if old_img_path and old_img_path != snapshot_path and os.path.exists(old_img_path):
                                    try:
                                        os.remove(old_img_path)
                                    except Exception as e:
                                        print(f"Error removing old snapshot: {e}")
                                        
                                # Update record
                                emb_blob = None
                                if emb is not None:
                                    emb_blob = sqlite3.Binary(np.array(emb, dtype=np.float32).tobytes())
                                    
                                torso_emb_blob = None
                                if torso_emb_save is not None:
                                    torso_emb_blob = sqlite3.Binary(np.array(torso_emb_save, dtype=np.float32).tobytes())
                                
                                cursor.execute("""
                                    UPDATE detections 
                                    SET image_path = ?, gender_pred = ?, age_pred = ?, color_pred = ?, activity_pred = ?, embedding = ?, torso_embedding = ?
                                    WHERE id = ?
                                """, (snapshot_path, gender, age, color, activity, emb_blob, torso_emb_blob, db_id))
                                conn.commit()
                    finally:
                        conn.close()
                
                # Draw Visual Overlays (Glassmorphism inspired HUD style)
                # Outer Box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 105, 180), 2)  # Pink neon box
                
                # Text Label Card
                label_y = max(15, y1 - 10)
                info_text = f"ID:{track_id} | {gender} | {age} | {color} | {activity}"
                
                # Draw small card background
                (text_w, text_h), baseline = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(annotated_frame, (x1, label_y - text_h - 4), (x1 + text_w + 6, label_y + baseline), (30, 30, 30), cv2.FILLED)
                cv2.putText(annotated_frame, info_text, (x1 + 3, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Cleanup old tracks from history that are not in the current frame to prevent memory leaks
        # Evict tracks not seen for more than 60 seconds
        if len(self.history) > 50:
            now = time.time()
            stale_tracks = [
                tid for tid, info in self.history.items()
                if tid not in active_track_ids and (now - info.get("last_seen_time", 0)) > 60
            ]
            for tid in stale_tracks:
                self.history.pop(tid, None)
                
        return annotated_frame
