import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from config import CLASSIFIER_WEIGHTS_PATH

class CustomClassifierManager:
    """Manages custom classification heads (Logistic Regression) on top of CLIP features.
    
    Falls back to zero-shot cosine similarity against text embeddings if no trained model exists.
    """
    def __init__(self):
        self.models = {}  # Format: {attribute_name: sklearn_model}
        self.classes = {} # Format: {attribute_name: list_of_classes}
        self.text_embeddings = {} # Format: {attribute_name: {category: numpy_array}}
        self.load_weights()

    def set_text_embeddings(self, text_embeddings):
        """Sets the zero-shot text embeddings calculated by CLIP."""
        self.text_embeddings = text_embeddings

    def load_weights(self):
        """Loads trained logistic regression models from disk if they exist."""
        if os.path.exists(CLASSIFIER_WEIGHTS_PATH):
            try:
                with open(CLASSIFIER_WEIGHTS_PATH, "rb") as f:
                    data = pickle.load(f)
                    self.models = data.get("models", {})
                    self.classes = data.get("classes", {})
                print("Loaded custom trained classifier weights from disk.")
            except Exception as e:
                print(f"Error loading custom classifier weights: {e}. Falling back to zero-shot.")

    def save_weights(self):
        """Saves current trained models to disk."""
        try:
            with open(CLASSIFIER_WEIGHTS_PATH, "wb") as f:
                pickle.dump({
                    "models": self.models,
                    "classes": self.classes
                }, f)
            print("Saved custom trained classifier weights to disk.")
        except Exception as e:
            print(f"Failed to save custom classifier weights: {e}")

    def reset_weights(self):
        """Deletes custom weights, resetting all attributes to zero-shot CLIP classification."""
        self.models = {}
        self.classes = {}
        if os.path.exists(CLASSIFIER_WEIGHTS_PATH):
            try:
                os.remove(CLASSIFIER_WEIGHTS_PATH)
            except Exception as e:
                print(f"Error deleting weights file: {e}")
        print("Reset classifier weights. Reverted to zero-shot CLIP.")

    def train_attribute(self, attribute_name, X, y):
        """Trains a Logistic Regression model for a specific attribute.
        
        Args:
            attribute_name: 'gender', 'age', 'color', or 'activity'
            X: 2D numpy array of shape (N, 512) - CLIP image embeddings
            y: list of target category labels (strings)
        """
        unique_classes, class_counts = np.unique(y, return_counts=True)
        
        # Logistic Regression requires at least 2 classes to fit
        if len(unique_classes) < 2:
            print(f"Skipping training for '{attribute_name}': Requires at least 2 distinct corrected classes, found {len(unique_classes)}")
            return False

        # Dynamically use Cross Validation if we have enough samples
        # Need at least cv=3 folds, meaning min 3 samples per class to ensure stratification is possible
        use_cv = len(y) >= 15 and all(count >= 3 for count in class_counts)
        
        if use_cv:
            from sklearn.linear_model import LogisticRegressionCV
            try:
                clf = LogisticRegressionCV(
                    Cs=[0.01, 0.1, 1.0, 10.0],
                    cv=3,
                    max_iter=1000,
                    solver='lbfgs',
                    class_weight='balanced',
                    random_state=42
                )
                clf.fit(X, y)
                print(f"Trained '{attribute_name}' classifier using LogisticRegressionCV. Chosen C: {clf.C_[0]}")
            except Exception as e:
                print(f"LogisticRegressionCV failed: {e}. Falling back to default LogisticRegression.")
                use_cv = False

        if not use_cv:
            clf = LogisticRegression(C=0.1, max_iter=1000, solver='lbfgs', class_weight='balanced')
            clf.fit(X, y)
            print(f"Trained '{attribute_name}' classifier using default LogisticRegression(C=0.1)")
        
        self.models[attribute_name] = clf
        self.classes[attribute_name] = list(clf.classes_)
        return True

    def train_from_db(self, reviewed_data):
        """Trains custom classifiers for all attributes using reviewed database data."""
        if not reviewed_data:
            print("No reviewed data available for training.")
            return False

        trained_any = False
        
        # 1. Gather full-body embeddings and labels for gender, age, and activity
        X_full = []
        genders = []
        ages = []
        activities = []
        
        # 2. Gather torso embeddings and labels for shirt color
        X_torso = []
        colors = []
        
        for item in reviewed_data:
            if item.get("embedding") is not None:
                X_full.append(item["embedding"])
                genders.append(item["gender"])
                ages.append(item["age"])
                activities.append(item["activity"])
                
            if item.get("torso_embedding") is not None:
                X_torso.append(item["torso_embedding"])
                colors.append(item["color"])
                
        # Fit classifiers using the respective correct embedding type
        if X_full:
            X_full = np.array(X_full)
            if self.train_attribute("gender", X_full, genders):
                trained_any = True
            if self.train_attribute("age", X_full, ages):
                trained_any = True
            if self.train_attribute("activity", X_full, activities):
                trained_any = True
                    
        if X_torso:
            X_torso = np.array(X_torso)
            if self.train_attribute("color", X_torso, colors):
                trained_any = True

        if trained_any:
            self.save_weights()
            return True
        return False

    def predict(self, attribute_name, image_embedding, categories_map):
        """Predicts the category for a given image embedding and attribute.
        
        Args:
            attribute_name: 'gender', 'age', 'color', or 'activity'
            image_embedding: 1D numpy array of shape (512,)
            categories_map: dict mapping category names to text prompts (from config)
            
        Returns:
            The predicted category label (string)
        """
        # Ensure image_embedding is flat and has shape (1, 512)
        emb = np.array(image_embedding).reshape(1, -1)
        
        # 1. Use Custom Trained Classifier if available
        if attribute_name in self.models:
            clf = self.models[attribute_name]
            # Verify that the model classes correspond to the current categories map
            # (In case the config was modified after training)
            if all(cls in categories_map for cls in clf.classes_):
                try:
                    return clf.predict(emb)[0]
                except Exception as e:
                    print(f"Error in custom model prediction for {attribute_name}: {e}. Falling back to zero-shot.")

        # 2. Fallback to Zero-Shot CLIP Similarity
        if attribute_name in self.text_embeddings and self.text_embeddings[attribute_name]:
            best_cat = None
            max_sim = -1.0
            
            # Flatten image embedding
            flat_emb = image_embedding.flatten()
            norm_emb = flat_emb / (np.linalg.norm(flat_emb) + 1e-8)
            
            for cat, text_emb in self.text_embeddings[attribute_name].items():
                # Flatten text embedding
                flat_text_emb = text_emb.flatten()
                norm_text_emb = flat_text_emb / (np.linalg.norm(flat_text_emb) + 1e-8)
                
                # Compute cosine similarity
                sim = float(np.dot(norm_emb, norm_text_emb))
                if sim > max_sim:
                    max_sim = sim
                    best_cat = cat
            return best_cat
            
        # 3. Simple text-matching fallback if CLIP text embeddings are not set yet
        return list(categories_map.keys())[0]
