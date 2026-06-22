# Hot-reloaded: CPU Force Environment Set
import streamlit as st
import cv2
import os
import time
import numpy as np
from PIL import Image

import config
import db
from models import ModelManager
from classifier import CustomClassifierManager
from tracker import ThreadedVideoStream, FrameProcessor

# Set page configuration with a premium title and layout
st.set_page_config(
    page_title="VigilantAI - CCTV Analytics Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling (Glassmorphism & Dark Mode)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Background gradient */
    .stApp {
        background-color: #0d0e15;
        background-image: radial-gradient(circle at 10% 20%, rgba(90, 50, 150, 0.1) 0%, transparent 40%),
                          radial-gradient(circle at 90% 80%, rgba(255, 105, 180, 0.08) 0%, transparent 45%);
        color: #e2e8f0;
    }
    
    /* Custom headers */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }
    
    /* Neon glow headers */
    .neon-text {
        background: linear-gradient(135deg, #ff69b4, #da70d6, #5a3296);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    /* Glassmorphism card */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(8px);
        margin-bottom: 20px;
    }
    
    /* Interactive gallery grid card */
    .gallery-card {
        background: rgba(255, 255, 255, 0.02);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.04);
        padding: 12px;
        transition: transform 0.2s ease, border-color 0.2s ease;
        cursor: pointer;
    }
    
    .gallery-card:hover {
        transform: translateY(-5px);
        border-color: rgba(255, 105, 180, 0.4);
        background: rgba(255, 255, 255, 0.04);
    }
    
    /* Sidebar premium styling */
    section[data-testid="stSidebar"] {
        background-color: #08090d;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Colored success/error boxes */
    .stAlert {
        border-radius: 12px;
        background-color: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Model Loading & Caching -----------------
@st.cache_resource
def get_managers():
    """Initializes models and precomputes text embeddings. Cached for performance."""
    model_manager = ModelManager()
    classifier_manager = CustomClassifierManager()
    
    # Compute and set initial text embeddings
    text_embeddings = model_manager.compute_text_embeddings()
    classifier_manager.set_text_embeddings(text_embeddings)
    
    return model_manager, classifier_manager

try:
    with st.spinner("Initializing YOLO and CLIP models... (Please wait)"):
        model_manager, classifier_manager = get_managers()
    st.sidebar.success("Models Loaded successfully!")
except Exception as e:
    st.sidebar.error(f"Error loading models: {e}")
    st.stop()

# Initialize frame processor
processor = FrameProcessor(model_manager, classifier_manager)

# ----------------- State & Session variables -----------------
if "run_video" not in st.session_state:
    st.session_state.run_video = False
if "selected_snapshot_id" not in st.session_state:
    st.session_state.selected_snapshot_id = None
if "camera_source" not in st.session_state:
    st.session_state.camera_source = config.CAMERA_SOURCE

# ----------------- Dashboard Layout -----------------

# Header
st.markdown('<h1 class="neon-text" style="font-size: 3rem; margin-bottom: 5px;">🛡️ VigilantAI</h1>', unsafe_allow_html=True)
st.markdown('<p style="color: #a0aec0; font-size: 1.1rem; margin-top: 0px; margin-bottom: 25px;">Real-Time Person Tracking, Attribute Recognition & Human-in-the-Loop Active Learning</p>', unsafe_allow_html=True)

# We automatically stop video if we switch pages
def on_nav_change():
    st.session_state.run_video = False
    st.session_state.selected_snapshot_id = None

# Sidebar Configurations & Navigation
with st.sidebar:
    st.markdown("### 🧭 Navigation")
    app_mode = st.selectbox(
        "Select Section",
        ["📺 Live CCTV Monitor", "📸 Interactive Snapshots", "📂 All Snapshots Archive", "🧠 Active Learning & Relearning"],
        key="selected_page",
        on_change=on_nav_change
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ System Controls")
    
    # Source Input
    src_input = st.text_input("Camera Source (0, RTSP URL, or Video Path)", str(st.session_state.camera_source))
    # Parse source input
    if src_input.isdigit():
        config.CAMERA_SOURCE = int(src_input)
    else:
        config.CAMERA_SOURCE = src_input
    st.session_state.camera_source = config.CAMERA_SOURCE
        
    st.markdown("---")
    st.markdown("### 📊 Active Model Info")
    st.markdown(f"**YOLO Base**: `{config.YOLO_MODEL_NAME}`")
    st.markdown(f"**CLIP Encoder**: `{config.CLIP_MODEL_NAME.split('/')[-1]}`")
    st.markdown(f"**Target Classes**:")
    st.markdown(f"- **Gender**: {', '.join(config.GENDER_MAP.keys())}")
    st.markdown(f"- **Age groups**: {len(config.AGE_MAP)} classes")
    st.markdown(f"- **Shirt colors**: {len(config.COLOR_MAP)} classes")
    st.markdown(f"- **Activities**: {len(config.ACTIVITY_MAP)} classes")
    
    # Check CUDA availability
    if model_manager.device == "cuda":
        st.success("⚡ GPU Acceleration Active (CUDA)")
    else:
        st.warning("⚠️ CPU Mode Active (Inference might be slower)")

# ----------------- PAGE 1: Live Monitor -----------------
if app_mode == "📺 Live CCTV Monitor":
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Live CCTV Feed")
    
    col_ctrl, col_feed = st.columns([1, 4])
    
    with col_ctrl:
        st.write("Start or stop processing the live camera feed.")
        
        # Start/Stop Buttons
        if not st.session_state.run_video:
            if st.button("▶️ Start CCTV Feed", type="primary", use_container_width=True):
                st.session_state.run_video = True
                st.rerun()
        else:
            if st.button("⏹️ Stop CCTV Feed", type="secondary", use_container_width=True):
                st.session_state.run_video = False
                st.rerun()
                
        # Stats display
        st.write("")
        st.write("**Database Stats:**")
        stats = db.get_statistics()
        st.metric("Total Snapshots", stats["total"])
        st.metric("Reviewed", stats["reviewed"])
        st.metric("Model Precision", f"{stats['accuracy']:.1%}")
        
    with col_feed:
        video_placeholder = st.empty()
        
        if st.session_state.run_video:
            # Initialize thread-safe video stream
            video_stream = ThreadedVideoStream(config.CAMERA_SOURCE)
            video_stream.start()
            
            time.sleep(1.0) # Wait for camera buffer to fill
            
            try:
                fps_time = time.time()
                while st.session_state.run_video:
                    ret, frame = video_stream.read()
                    if not ret or frame is None:
                        # Draw placeholder error if stream is disconnected
                        error_img = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(error_img, "Camera Disconnected / Reconnecting...", (50, 240), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)  # RGB Red
                        video_placeholder.image(error_img, channels="RGB")
                        time.sleep(0.1)
                        continue
                    
                    # Run detection, tracking & annotation
                    processed_frame = processor.process_frame(frame)
                    
                    # Calculate actual processed FPS
                    now = time.time()
                    fps = 1.0 / (now - fps_time)
                    fps_time = now
                    cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Show frame in Streamlit
                    processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(processed_frame_rgb, channels="RGB", use_container_width=True)
                    
            except Exception as ex:
                st.error(f"Inference Loop interrupted: {ex}")
            finally:
                video_stream.stop()
        else:
            video_placeholder.info("CCTV Feed is stopped. Click 'Start CCTV Feed' to launch stream processing.")
            
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------- PAGE 2: Snapshot Gallery & Correction -----------------
elif app_mode == "📸 Interactive Snapshots":
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Snapshot Review Gallery")
    st.write("Click on any person's snapshot below to review and correct their recognized attributes.")
    
    # Fetch recent unreviewed snapshots
    snapshots = db.get_unreviewed_detections(limit=32)
    
    if not snapshots:
        st.info("🎉 All saved snapshots have been reviewed! Launch the CCTV stream to log more people.")
    else:
        # Layout: Grid on the left, details card on the right
        col_grid, col_detail = st.columns([3, 2])
        
        with col_grid:
            # Render a 4-column responsive grid of snapshot thumbnails using row-by-row layout
            num_cols = 4
            for i in range(0, len(snapshots), num_cols):
                cols = st.columns(num_cols)
                for j in range(num_cols):
                    if i + j < len(snapshots):
                        snap = snapshots[i + j]
                        with cols[j]:
                            img_path = snap["image_path"]
                            
                            # Check if file exists
                            if os.path.exists(img_path):
                                # Load image
                                img = Image.open(img_path)
                                # Display Image
                                st.image(img, use_container_width=True)
                                
                                # Display Summary card beneath the image
                                st.markdown(f"**ID {snap['track_id']}**")
                                st.caption(f"{snap['gender_pred']}, {snap['age_pred']}")
                                st.caption(f"Color: {snap['color_pred']} | {snap['activity_pred']}")
                                
                                # Save clicked selection in session state
                                if st.button(f"🔍 Inspect #{snap['id']}", key=f"btn_{snap['id']}", use_container_width=True):
                                    st.session_state.selected_snapshot_id = snap["id"]
                                    st.rerun()
                            else:
                                st.caption(f"📷 Image lost: ID {snap['track_id']}")
                        
        with col_detail:
            if st.session_state.selected_snapshot_id:
                # Fetch details for selected snapshot using db helper
                selected_snap = db.get_detection_by_id(st.session_state.selected_snapshot_id)
                
                if selected_snap:
                    st.markdown("### 🔍 Snapshot Details")
                    
                    # Show Image
                    if os.path.exists(selected_snap["image_path"]):
                        st.image(Image.open(selected_snap["image_path"]), use_container_width=True)
                        
                    st.write(f"**Timestamp:** `{selected_snap['timestamp']}`")
                    st.write(f"**Track ID:** `{selected_snap['track_id']}`")
                    
                    # Interactive Form to review and correct predictions
                    with st.form(key=f"correction_form_{selected_snap['id']}"):
                        st.markdown("**Verify and Correct Attributes:**")
                        
                        # Populate options. Pre-select predictions.
                        g_opts = list(config.GENDER_MAP.keys())
                        g_pred = selected_snap["gender_pred"]
                        g_sel = st.selectbox(
                            "Gender", g_opts, 
                            index=g_opts.index(g_pred) if g_pred in g_opts else 0
                        )
                        
                        a_opts = list(config.AGE_MAP.keys())
                        a_pred = selected_snap["age_pred"]
                        a_sel = st.selectbox(
                            "Age Group", a_opts, 
                            index=a_opts.index(a_pred) if a_pred in a_opts else 0
                        )
                        
                        c_opts = list(config.COLOR_MAP.keys())
                        c_pred = selected_snap["color_pred"]
                        c_sel = st.selectbox(
                            "Shirt Color", c_opts, 
                            index=c_opts.index(c_pred) if c_pred in c_opts else 0
                        )
                        
                        act_opts = list(config.ACTIVITY_MAP.keys())
                        act_pred = selected_snap["activity_pred"]
                        act_sel = st.selectbox(
                            "Activity", act_opts, 
                            index=act_opts.index(act_pred) if act_pred in act_opts else 0
                        )
                        
                        # Buttons to submit
                        submit_btn = st.form_submit_button("💾 Save & Verify", type="primary", use_container_width=True)
                        
                        if submit_btn:
                            # Update DB
                            success = db.update_correction(selected_snap["id"], g_sel, a_sel, c_sel, act_sel)
                            if success:
                                st.success("Verification saved successfully!")
                                # Reset selected ID and reload page
                                st.session_state.selected_snapshot_id = None
                                st.rerun()
                            else:
                                st.error("Failed to update database record.")
                                
                    # Option to mark as incorrect without saving specific values (or skip)
                    if st.button("❌ Close Panel", use_container_width=True):
                        st.session_state.selected_snapshot_id = None
                        st.rerun()
            else:
                st.info("Select a snapshot from the gallery to review it.")
                
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------- PAGE 3: All Snapshots Archive -----------------
elif app_mode == "📂 All Snapshots Archive":
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📁 All Snapshots Archive")
    st.write("Browse all saved snapshots, filter by review status, and inspect or edit attribute details.")
    
    # Filters & Pagination controls in a neat row
    col_f1, col_f2, col_f3 = st.columns([2, 1, 1])
    with col_f1:
        status_filter = st.selectbox(
            "Filter by Status", 
            ["All", "Reviewed", "Pending Review", "Corrected / Incorrect"]
        )
    with col_f2:
        limit_val = st.number_input(
            "Results per page", 
            min_value=10, max_value=100, value=24, step=6
        )
    with col_f3:
        # Show mini statistics about current filter
        stats = db.get_statistics()
        st.write("") # padding
        if status_filter == "All":
            st.metric("Total Detections", stats["total"])
        elif status_filter == "Reviewed":
            st.metric("Reviewed", stats["reviewed"])
        elif status_filter == "Pending Review":
            st.metric("Pending Review", stats["total"] - stats["reviewed"])
        elif status_filter == "Corrected / Incorrect":
            st.metric("Corrected Items", stats["incorrect"])
    
    # Pagination controls
    if "archive_page" not in st.session_state:
        st.session_state.archive_page = 0
    
    offset = st.session_state.archive_page * limit_val
            
    # Fetch snapshots matching the filters
    snapshots = db.get_all_detections(limit=limit_val, status_filter=status_filter)
    
    if not snapshots:
        st.info("No snapshots found matching the selected filter.")
    else:
        # Layout: Grid on the left, details card on the right
        col_grid, col_detail = st.columns([3, 2])
        
        with col_grid:
            # Render a 4-column responsive grid
            num_cols = 4
            for i in range(0, len(snapshots), num_cols):
                cols = st.columns(num_cols)
                for j in range(num_cols):
                    if i + j < len(snapshots):
                        snap = snapshots[i + j]
                        with cols[j]:
                            img_path = snap["image_path"]
                            
                            # Check if file exists
                            if os.path.exists(img_path):
                                img = Image.open(img_path)
                                st.image(img, use_container_width=True)
                                
                                # Status badge style based on is_reviewed and is_incorrect
                                if snap["is_reviewed"]:
                                    if snap["is_incorrect"]:
                                        badge_html = '<span style="background-color: #d97706; color: white; padding: 2px 6px; border-radius: 4px; font-size: 0.75rem; font-weight: bold;">Corrected</span>'
                                    else:
                                        badge_html = '<span style="background-color: #059669; color: white; padding: 2px 6px; border-radius: 4px; font-size: 0.75rem; font-weight: bold;">Reviewed</span>'
                                else:
                                    badge_html = '<span style="background-color: #2563eb; color: white; padding: 2px 6px; border-radius: 4px; font-size: 0.75rem; font-weight: bold;">Pending</span>'
                                
                                # Display Info
                                st.markdown(f"**ID {snap['track_id']}** | {badge_html}", unsafe_allow_html=True)
                                
                                # Render the actual attributes displayed
                                if snap["is_reviewed"]:
                                    st.caption(f"Gender: **{snap['gender_true']}**")
                                    st.caption(f"Age: **{snap['age_true']}**")
                                    st.caption(f"Shirt: **{snap['color_true']}**")
                                    st.caption(f"Activity: **{snap['activity_true']}**")
                                else:
                                    st.caption(f"Gender: *{snap['gender_pred']}*")
                                    st.caption(f"Age: *{snap['age_pred']}*")
                                    st.caption(f"Shirt: *{snap['color_pred']}*")
                                    st.caption(f"Activity: *{snap['activity_pred']}*")
                                
                                st.caption(f"⏱️ {snap['timestamp'].split(' ')[1]}")
                                
                                # View Details button
                                if st.button(f"🔍 Inspect #{snap['id']}", key=f"archive_btn_{snap['id']}", use_container_width=True):
                                    st.session_state.selected_snapshot_id = snap["id"]
                                    st.rerun()
                            else:
                                st.caption(f"📷 Image lost: ID {snap['track_id']}")
                                
        with col_detail:
            if st.session_state.selected_snapshot_id:
                # Fetch details for selected snapshot using db helper
                selected_snap = db.get_detection_by_id(st.session_state.selected_snapshot_id)
                
                if selected_snap:
                    st.markdown("### 🔍 Snapshot Details")
                    
                    # Show Image
                    if os.path.exists(selected_snap["image_path"]):
                        st.image(Image.open(selected_snap["image_path"]), use_container_width=True)
                        
                    st.write(f"**Timestamp:** `{selected_snap['timestamp']}`")
                    st.write(f"**Track ID:** `{selected_snap['track_id']}`")
                    
                    # Status text
                    if selected_snap["is_reviewed"]:
                        if selected_snap["is_incorrect"]:
                            st.info("ℹ️ Status: Reviewed & corrected by human.")
                        else:
                            st.success("✅ Status: Reviewed & verified correct.")
                    else:
                        st.warning("⏳ Status: Pending Review.")
                    
                    # Interactive Form to review/modify predictions
                    with st.form(key=f"archive_correction_form_{selected_snap['id']}"):
                        st.markdown("**Edit/Correct Attributes:**")
                        
                        # Populate options. Pre-select verified label if exists, otherwise predicted
                        g_opts = list(config.GENDER_MAP.keys())
                        g_curr = selected_snap["gender_true"] if selected_snap["gender_true"] else selected_snap["gender_pred"]
                        g_sel = st.selectbox(
                            "Gender", g_opts, 
                            index=g_opts.index(g_curr) if g_curr in g_opts else 0
                        )
                        
                        a_opts = list(config.AGE_MAP.keys())
                        a_curr = selected_snap["age_true"] if selected_snap["age_true"] else selected_snap["age_pred"]
                        a_sel = st.selectbox(
                            "Age Group", a_opts, 
                            index=a_opts.index(a_curr) if a_curr in a_opts else 0
                        )
                        
                        c_opts = list(config.COLOR_MAP.keys())
                        c_curr = selected_snap["color_true"] if selected_snap["color_true"] else selected_snap["color_pred"]
                        c_sel = st.selectbox(
                            "Shirt Color", c_opts, 
                            index=c_opts.index(c_curr) if c_curr in c_opts else 0
                        )
                        
                        act_opts = list(config.ACTIVITY_MAP.keys())
                        act_curr = selected_snap["activity_true"] if selected_snap["activity_true"] else selected_snap["activity_pred"]
                        act_sel = st.selectbox(
                            "Activity", act_opts, 
                            index=act_opts.index(act_curr) if act_curr in act_opts else 0
                        )
                        
                        # Buttons to submit
                        submit_btn = st.form_submit_button("💾 Save Changes", type="primary", use_container_width=True)
                        
                        if submit_btn:
                            # Update DB
                            success = db.update_correction(selected_snap["id"], g_sel, a_sel, c_sel, act_sel)
                            if success:
                                st.success("Verification saved successfully!")
                                # Reset selected ID and reload page
                                st.session_state.selected_snapshot_id = None
                                st.rerun()
                            else:
                                st.error("Failed to update database record.")
                                
                    if st.button("❌ Close Panel", use_container_width=True):
                        st.session_state.selected_snapshot_id = None
                        st.rerun()
            else:
                st.info("Select a snapshot from the grid to view detailed predictions and true labels.")
                
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------- PAGE 4: Active Learning / Relearning -----------------
elif app_mode == "🧠 Active Learning & Relearning":
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Model Relearning (Active Learning)")
    st.write("""
        This module utilizes the user-corrected snapshots to retrain/fine-tune 
        classification parameters. When you trigger "Relearn Model", the system fit Logistic 
        Regression classifiers on top of pre-extracted CLIP embeddings. Future detections will immediately 
        apply these fine-tuned boundaries to improve performance.
    """)
    
    stats = db.get_statistics()
    
    col_stats, col_train = st.columns(2)
    
    with col_stats:
        st.markdown("### 📊 Review Progress Metrics")
        st.write(f"**Total logged detections:** `{stats['total']}`")
        st.write(f"**Reviewed by human:** `{stats['reviewed']}`")
        st.write(f"**Total corrected items:** `{stats['incorrect']}`")
        
        # Display progress bar
        reviewed_ratio = stats['reviewed'] / max(1, stats['total'])
        st.progress(reviewed_ratio, text=f"Reviewed: {reviewed_ratio:.1%}")
        
    with col_train:
        st.markdown("### 🧠 Retrain Classifier Model")
        
        # Button to trigger retraining
        if st.button("🚀 Relearn Model (Update Classifier Weights)", type="primary", use_container_width=True):
            # Fetch reviewed data
            reviewed_data = db.get_all_reviewed_detections()
            
            if len(reviewed_data) < 2:
                st.warning("⚠️ Training requires at least 2 reviewed snapshots with embeddings. Go review some snapshots first!")
            else:
                with st.spinner("Training Logistic Regression classifiers on top of CLIP embeddings..."):
                    success = classifier_manager.train_from_db(reviewed_data)
                    
                    if success:
                        st.success("🎉 Relearning complete! Custom classifier weights have been updated and saved to disk.")
                        st.balloons()
                        # Reload weights
                        classifier_manager.load_weights()
                    else:
                        st.error("Training failed. Ensure you have corrected or confirmed at least 2 snapshots with different class labels.")
                        
        st.write("")
        # Reset custom weights button
        if st.button("🔄 Reset to default Zero-Shot CLIP", type="secondary", use_container_width=True):
            classifier_manager.reset_weights()
            st.success("Successfully reset weights! Reverted all models to default zero-shot CLIP similarity.")
            
    st.markdown('</div>', unsafe_allow_html=True)
