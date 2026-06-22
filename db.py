import sqlite3
import numpy as np
import datetime
from config import DB_PATH

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    """Initializes the SQLite database and creates the necessary tables."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id INTEGER,
            timestamp TEXT,
            image_path TEXT,
            gender_pred TEXT,
            gender_true TEXT DEFAULT NULL,
            age_pred TEXT,
            age_true TEXT DEFAULT NULL,
            color_pred TEXT,
            color_true TEXT DEFAULT NULL,
            activity_pred TEXT,
            activity_true TEXT DEFAULT NULL,
            embedding BLOB DEFAULT NULL,
            is_reviewed INTEGER DEFAULT 0,
            is_incorrect INTEGER DEFAULT 0
        )
    """)
    
    # Dynamically migrate database schema to add torso_embedding column if it doesn't exist
    try:
        cursor.execute("ALTER TABLE detections ADD COLUMN torso_embedding BLOB DEFAULT NULL")
        conn.commit()
    except sqlite3.OperationalError:
        # Column already exists
        pass
        
    conn.commit()
    conn.close()

def save_detection(track_id, image_path, gender_pred, age_pred, color_pred, activity_pred, embedding, torso_embedding):
    """Saves a new person detection crop and its predictions into the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Serialize embedding numpy array to binary blob
    embedding_blob = None
    if embedding is not None:
        emb_array = np.array(embedding, dtype=np.float32)
        embedding_blob = sqlite3.Binary(emb_array.tobytes())
        
    # Serialize torso embedding numpy array to binary blob
    torso_embedding_blob = None
    if torso_embedding is not None:
        torso_emb_array = np.array(torso_embedding, dtype=np.float32)
        torso_embedding_blob = sqlite3.Binary(torso_emb_array.tobytes())
        
    cursor.execute("""
        INSERT INTO detections (
            track_id, timestamp, image_path, 
            gender_pred, age_pred, color_pred, activity_pred, 
            embedding, torso_embedding, is_reviewed, is_incorrect
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)
    """, (track_id, timestamp, image_path, gender_pred, age_pred, color_pred, activity_pred, embedding_blob, torso_embedding_blob))
    
    conn.commit()
    conn.close()

def update_correction(detection_id, gender_true, age_true, color_true, activity_true):
    """Updates the database record with user corrected/verified labels."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Fetch the original predicted values to see if they differ from corrections
    cursor.execute("""
        SELECT gender_pred, age_pred, color_pred, activity_pred FROM detections WHERE id = ?
    """, (detection_id,))
    row = cursor.fetchone()
    
    if not row:
        conn.close()
        return False
        
    gender_pred, age_pred, color_pred, activity_pred = row
    
    # Check if there is any mismatch between prediction and user truth
    is_incorrect = int(
        gender_pred != gender_true or
        age_pred != age_true or
        color_pred != color_true or
        activity_pred != activity_true
    )
    
    cursor.execute("""
        UPDATE detections 
        SET gender_true = ?, 
            age_true = ?, 
            color_true = ?, 
            activity_true = ?, 
            is_reviewed = 1,
            is_incorrect = ?
        WHERE id = ?
    """, (gender_true, age_true, color_true, activity_true, is_incorrect, detection_id))
    
    conn.commit()
    conn.close()
    return True

def get_unreviewed_detections(limit=50):
    """Fetches the latest unreviewed detections for the gallery."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, track_id, timestamp, image_path, gender_pred, age_pred, color_pred, activity_pred
        FROM detections 
        WHERE is_reviewed = 0
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    result = [dict(r) for r in rows]
    conn.close()
    return result

def get_all_detections(limit=100, status_filter="All"):
    """Fetches all detections, optionally filtered by review status."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    query = """
        SELECT id, track_id, timestamp, image_path, 
               gender_pred, gender_true, 
               age_pred, age_true, 
               color_pred, color_true, 
               activity_pred, activity_true,
               is_reviewed, is_incorrect
        FROM detections
    """
    
    if status_filter == "Reviewed":
        query += " WHERE is_reviewed = 1"
    elif status_filter == "Pending Review":
        query += " WHERE is_reviewed = 0"
    elif status_filter == "Corrected / Incorrect":
        query += " WHERE is_reviewed = 1 AND is_incorrect = 1"
        
    query += " ORDER BY id DESC LIMIT ?"
    
    cursor.execute(query, (limit,))
    rows = cursor.fetchall()
    result = [dict(r) for r in rows]
    conn.close()
    return result

def get_detection_by_id(detection_id):
    """Fetches a single detection by its ID with all fields."""
    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, track_id, timestamp, image_path, 
               gender_pred, gender_true, 
               age_pred, age_true, 
               color_pred, color_true, 
               activity_pred, activity_true,
               is_reviewed, is_incorrect
        FROM detections WHERE id = ?
    """, (detection_id,))
    row = cursor.fetchone()
    result = dict(row) if row else None
    conn.close()
    return result

def get_all_reviewed_detections():
    """Fetches all reviewed detections to train/relearn model weights."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, gender_true, age_true, color_true, activity_true, embedding, torso_embedding 
        FROM detections 
        WHERE is_reviewed = 1 AND embedding IS NOT NULL
    """)
    rows = cursor.fetchall()
    
    data = []
    for row in rows:
        det_id, g_true, a_true, c_true, act_true, emb_blob, torso_emb_blob = row
        # Deserialize numpy arrays from blobs
        emb = np.frombuffer(emb_blob, dtype=np.float32) if emb_blob is not None else None
        torso_emb = np.frombuffer(torso_emb_blob, dtype=np.float32) if torso_emb_blob is not None else None
        data.append({
            "id": det_id,
            "gender": g_true,
            "age": a_true,
            "color": c_true,
            "activity": act_true,
            "embedding": emb,
            "torso_embedding": torso_emb
        })
    conn.close()
    return data

def get_statistics():
    """Returns database stats for Streamlit dashboard."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT 
            COUNT(*) AS total,
            SUM(CASE WHEN is_reviewed = 1 THEN 1 ELSE 0 END) AS reviewed,
            SUM(CASE WHEN is_reviewed = 1 AND is_incorrect = 1 THEN 1 ELSE 0 END) AS incorrect
        FROM detections
    """)
    row = cursor.fetchone()
    total, reviewed, incorrect = row[0] or 0, row[1] or 0, row[2] or 0
    
    conn.close()
    return {
        "total": total,
        "reviewed": reviewed,
        "incorrect": incorrect,
        "accuracy": (reviewed - incorrect) / reviewed if reviewed > 0 else 1.0
    }
