from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow import keras
import json
from resemblyzer import VoiceEncoder, preprocess_wav
from scipy.spatial.distance import cosine
from pathlib import Path

# -------------------------------
# App Setup
# -------------------------------
app = Flask(__name__)
CORS(app)

UPLOAD_DIR = "uploads"
VOICE_DB_DIR = "voice_database"
VOICE_EMBEDDINGS_PATH = "voice_embeddings.json"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VOICE_DB_DIR, exist_ok=True)

TARGET_SR = 16000
N_MFCC = 40

# Sound classification labels
LABELS = [
    "air_conditioner","car_horn","children_playing","dog_bark",
    "drilling","engine_idling","gun_shot","jackhammer",
    "siren","street_music"
]

# -------------------------------
# Load Sound Classification Model
# -------------------------------
model = None
model_path_options = [
    "yamnet_finetuned_sound_classifier.h5",
    "audio_classification",
    "audio_classification/model.weights.h5",
    "model.h5",
    "audio_model.h5",
    "sound_model.h5",
    "best_model.h5",
]

for path in model_path_options:
    if os.path.exists(path):
        try:
            if os.path.isdir(path):
                config_path = os.path.join(path, "config.json")
                weights_path = os.path.join(path, "model.weights.h5")
                if os.path.exists(config_path) and os.path.exists(weights_path):
                    model = keras.models.model_from_json(open(config_path).read())
                    model.load_weights(weights_path)
                else:
                    model = keras.models.load_model(path)
            else:
                model = keras.models.load_model(path)
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            print(f"✅ Sound model loaded: {path}")
            break
        except Exception as e:
            print(f"⚠️ Could not load model from {path}: {e}")
            continue

# -------------------------------
# Voice Recognition Setup (Enhanced)
# -------------------------------
encoder = VoiceEncoder()
voice_db = {}  # Changed from voice_embeddings to voice_db for clarity

# Configurable thresholds
VOICE_RECOGNITION_THRESHOLD = 0.60  # Minimum confidence for positive ID
HIGH_CONFIDENCE_THRESHOLD = 0.75    # Threshold for high confidence match

def load_voice_database():
    """Load enrolled voice embeddings from JSON file"""
    global voice_db
    if os.path.exists(VOICE_EMBEDDINGS_PATH):
        try:
            with open(VOICE_EMBEDDINGS_PATH, 'r') as f:
                data = json.load(f)
                voice_db = {name: np.array(embedding) for name, embedding in data.items()}
            print(f"✅ Loaded {len(voice_db)} voice profiles: {list(voice_db.keys())}")
        except Exception as e:
            print(f"⚠️ Error loading voice database: {e}")
            voice_db = {}
    else:
        print("ℹ️ No existing voice database found. Starting fresh.")

def save_voice_database():
    """Save voice embeddings to JSON file"""
    try:
        data = {name: embedding.tolist() for name, embedding in voice_db.items()}
        with open(VOICE_EMBEDDINGS_PATH, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"💾 Voice database saved: {len(voice_db)} profiles")
    except Exception as e:
        print(f"⚠️ Error saving voice database: {e}")

def compute_voice_similarity(embedding1, embedding2):
    """
    Compute similarity between two voice embeddings
    Returns: similarity score (0-1, higher is more similar)
    """
    similarity = 1 - cosine(embedding1, embedding2)
    return float(similarity)  # Convert to Python float for JSON serialization

def identify_voice(embedding, threshold=VOICE_RECOGNITION_THRESHOLD):
    """
    Identify a voice from an embedding
    Returns: (best_match, confidence, all_scores)
    """
    if not voice_db:
        return None, 0.0, {}
    
    # Compare with all enrolled voices - convert to Python float immediately
    scores = {
        name: float(compute_voice_similarity(embedding, vec))
        for name, vec in voice_db.items()
    }
    
    # Find best match
    best_match = max(scores, key=scores.get)
    confidence = float(scores[best_match])
    
    # Check if confidence meets threshold
    if confidence < threshold:
        return None, confidence, scores
    
    return best_match, confidence, scores

# Load existing voice database on startup
load_voice_database()

# -------------------------------
# Feature Extraction
# -------------------------------
def extract_sound_features(path):
    """Extract MFCC features for sound classification"""
    y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) < sr * 0.1:
        raise ValueError("Audio too short (min 0.1s)")
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    return np.mean(mfcc.T, axis=0)

# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def index():
    return jsonify({
        "status": "Sound Recognition Engine with Dynamic Voice ID",
        "version": "2.0",
        "sound_model_loaded": model is not None,
        "sound_labels": LABELS if model else [],
        "voice_recognition": {
            "enabled": True,
            "enrolled_count": len(voice_db),
            "enrolled_names": list(voice_db.keys()),
            "recognition_threshold": VOICE_RECOGNITION_THRESHOLD,
            "high_confidence_threshold": HIGH_CONFIDENCE_THRESHOLD
        }
    })

@app.route("/predict", methods=["POST"])
def predict():
    """Classify environmental sounds"""
    if not model:
        return jsonify({"error": "Sound classification model not loaded"}), 500
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    filepath = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
    file.save(filepath)
    
    try:
        feats = extract_sound_features(filepath)
        feats_input = np.expand_dims(feats, axis=0)
        preds = model.predict(feats_input, verbose=0)[0]
        best_idx = int(np.argmax(preds))
        predicted_label = LABELS[best_idx]
        confidence = float(preds[best_idx])
        all_predictions = {LABELS[i]: float(preds[i]) for i in range(len(LABELS))}
        
        return jsonify({
            "predicted": predicted_label,
            "confidence": round(confidence, 4),
            "all_predictions": all_predictions
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

# -------------------------------
# Voice Recognition Routes (Enhanced)
# -------------------------------
@app.route("/enroll", methods=["POST"])
def enroll_voice():
    """
    Enroll a new voice into the database
    Requires: file (audio), name (string)
    """
    if "file" not in request.files or "name" not in request.form:
        return jsonify({"error": "Both 'file' and 'name' are required"}), 400

    file = request.files["file"]
    name = request.form["name"].strip()
    
    if not name:
        return jsonify({"error": "Name cannot be empty"}), 400
    
    # Check if name already exists
    if name in voice_db:
        return jsonify({
            "error": f"Voice profile '{name}' already exists",
            "suggestion": "Use a different name or delete the existing profile first"
        }), 400

    filepath = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
    file.save(filepath)
    
    try:
        # Generate voice embedding
        wav = preprocess_wav(filepath)
        embedding = encoder.embed_utterance(wav)
        
        # Store in database
        voice_db[name] = embedding
        save_voice_database()
        
        return jsonify({
            "status": "success",
            "message": f"Voice successfully enrolled for '{name}'",
            "enrolled_count": len(voice_db),
            "enrolled_names": list(voice_db.keys()),
            "embedding_dimension": len(embedding),
            "embedding_stats": {
                "mean": float(np.mean(embedding)),
                "std": float(np.std(embedding)),
                "min": float(np.min(embedding)),
                "max": float(np.max(embedding))
            }
        })
    except Exception as e:
        return jsonify({"error": f"Enrollment failed: {str(e)}"}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

@app.route("/identify", methods=["POST"])
def identify():
    """
    Identify a speaker from an audio sample
    Requires: file (audio)
    Optional: threshold (float, 0-1)
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    if not voice_db:
        return jsonify({
            "error": "No voices enrolled yet",
            "message": "Please enroll at least one voice using the /enroll endpoint"
        }), 400

    file = request.files["file"]
    custom_threshold = request.form.get("threshold", VOICE_RECOGNITION_THRESHOLD)
    try:
        custom_threshold = float(custom_threshold)
    except:
        custom_threshold = VOICE_RECOGNITION_THRESHOLD

    filepath = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
    file.save(filepath)
    
    try:
        # Generate embedding for unknown voice
        wav = preprocess_wav(filepath)
        embedding = encoder.embed_utterance(wav)
        
        # Identify using similarity comparison (returns Python floats)
        best_match, confidence, all_scores = identify_voice(embedding, custom_threshold)
        
        # Determine confidence level
        if confidence >= HIGH_CONFIDENCE_THRESHOLD:
            confidence_level = "high"
        elif confidence >= VOICE_RECOGNITION_THRESHOLD:
            confidence_level = "medium"
        else:
            confidence_level = "low"
        
        # Build response (all values are already Python floats)
        if best_match is None:
            return jsonify({
                "status": "unknown",
                "message": "Voice not recognized",
                "identified_as": None,
                "confidence": round(confidence, 4),
                "confidence_level": confidence_level,
                "all_scores": {name: round(score, 4) for name, score in all_scores.items()},
                "threshold_used": custom_threshold,
                "enrolled_count": len(voice_db)
            })
        else:
            return jsonify({
                "status": "success",
                "message": f"Voice recognized as '{best_match}'",
                "identified_as": best_match,
                "confidence": round(confidence, 4),
                "confidence_level": confidence_level,
                "all_scores": {name: round(score, 4) for name, score in all_scores.items()},
                "threshold_used": custom_threshold,
                "enrolled_count": len(voice_db)
            })
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Identification failed: {str(e)}"}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

@app.route("/verify", methods=["POST"])
def verify():
    """
    Verify if an audio sample matches a specific claimed identity
    Requires: file (audio), name (string)
    Optional: threshold (float, 0-1)
    """
    if "file" not in request.files or "name" not in request.form:
        return jsonify({"error": "Both 'file' and 'name' are required"}), 400
    
    file = request.files["file"]
    claimed_name = request.form["name"].strip()
    custom_threshold = request.form.get("threshold", VOICE_RECOGNITION_THRESHOLD)
    
    try:
        custom_threshold = float(custom_threshold)
    except:
        custom_threshold = VOICE_RECOGNITION_THRESHOLD
    
    if claimed_name not in voice_db:
        return jsonify({
            "error": f"Voice profile '{claimed_name}' not found",
            "enrolled_names": list(voice_db.keys())
        }), 404

    filepath = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
    file.save(filepath)
    
    try:
        # Generate embedding
        wav = preprocess_wav(filepath)
        embedding = encoder.embed_utterance(wav)
        
        # Compare with claimed identity
        similarity = compute_voice_similarity(embedding, voice_db[claimed_name])
        verified = similarity >= custom_threshold
        
        return jsonify({
            "status": "verified" if verified else "rejected",
            "message": f"Voice {'matches' if verified else 'does not match'} '{claimed_name}'",
            "claimed_identity": claimed_name,
            "similarity": round(float(similarity), 4),
            "verified": verified,
            "threshold_used": float(custom_threshold)
        })
        
    except Exception as e:
        return jsonify({"error": f"Verification failed: {str(e)}"}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

# -------------------------------
# Voice Database Management
# -------------------------------
@app.route("/voices", methods=["GET"])
def list_voices():
    """List all enrolled voices"""
    return jsonify({
        "enrolled_count": len(voice_db),
        "enrolled_names": list(voice_db.keys()),
        "thresholds": {
            "recognition": VOICE_RECOGNITION_THRESHOLD,
            "high_confidence": HIGH_CONFIDENCE_THRESHOLD
        }
    })

@app.route("/voices/<name>", methods=["GET"])
def get_voice_info(name):
    """Get information about a specific enrolled voice"""
    if name not in voice_db:
        return jsonify({"error": f"Voice '{name}' not found"}), 404
    
    embedding = voice_db[name]
    return jsonify({
        "name": name,
        "embedding_dimension": len(embedding),
        "embedding_stats": {
            "mean": float(np.mean(embedding)),
            "std": float(np.std(embedding)),
            "min": float(np.min(embedding)),
            "max": float(np.max(embedding))
        }
    })

@app.route("/voices/<name>", methods=["DELETE"])
def delete_voice(name):
    """Delete a specific voice profile"""
    if name not in voice_db:
        return jsonify({"error": f"Voice '{name}' not found"}), 404
    
    del voice_db[name]
    save_voice_database()
    
    return jsonify({
        "status": "success",
        "message": f"Voice profile '{name}' deleted",
        "enrolled_count": len(voice_db),
        "enrolled_names": list(voice_db.keys())
    })

@app.route("/voices/clear", methods=["POST"])
def clear_voices():
    """Clear all enrolled voices"""
    global voice_db
    count = len(voice_db)
    voice_db = {}
    
    if os.path.exists(VOICE_EMBEDDINGS_PATH):
        os.remove(VOICE_EMBEDDINGS_PATH)
    
    return jsonify({
        "status": "success",
        "message": f"All voices cleared ({count} profiles removed)",
        "enrolled_count": 0
    })

@app.route("/voices/compare", methods=["POST"])
def compare_voices():
    """
    Compare two enrolled voices to see how similar they are
    Requires: name1, name2 (strings)
    """
    name1 = request.form.get("name1", "").strip()
    name2 = request.form.get("name2", "").strip()
    
    if not name1 or not name2:
        return jsonify({"error": "Both name1 and name2 are required"}), 400
    
    if name1 not in voice_db:
        return jsonify({"error": f"Voice '{name1}' not found"}), 404
    if name2 not in voice_db:
        return jsonify({"error": f"Voice '{name2}' not found"}), 404
    
    similarity = compute_voice_similarity(voice_db[name1], voice_db[name2])
    
    return jsonify({
        "name1": name1,
        "name2": name2,
        "similarity": round(float(similarity), 4),
        "interpretation": (
            "Very similar" if similarity > 0.8 else
            "Similar" if similarity > 0.6 else
            "Somewhat similar" if similarity > 0.4 else
            "Different"
        )
    })

# -------------------------------
# Start Server
# -------------------------------
if __name__ == "__main__":
    print("="*60)
    print("🎙️ SOUND RECOGNITION ENGINE v2.0")
    print("   (Enhanced Voice ID with Cosine Similarity)")
    print("="*60)
    print(f"📊 Sound Classification: {'ENABLED ✓' if model else 'DISABLED ✗'}")
    if model:
        print(f"   Labels: {', '.join(LABELS)}")
    print(f"🎤 Voice Recognition: ENABLED ✓")
    print(f"   Enrolled Voices: {len(voice_db)}")
    if voice_db:
        print(f"   Names: {', '.join(voice_db.keys())}")
    print(f"   Recognition Threshold: {VOICE_RECOGNITION_THRESHOLD}")
    print(f"   High Confidence Threshold: {HIGH_CONFIDENCE_THRESHOLD}")
    print("="*60)
    print("📍 Endpoints:")
    print("   GET  /                    - API status")
    print("   POST /predict             - Classify sounds")
    print("   POST /enroll              - Enroll new voice")
    print("   POST /identify            - Identify speaker")
    print("   POST /verify              - Verify claimed identity")
    print("   GET  /voices              - List all voices")
    print("   GET  /voices/<name>       - Get voice info")
    print("   DELETE /voices/<name>     - Delete voice")
    print("   POST /voices/clear        - Clear all voices")
    print("   POST /voices/compare      - Compare two voices")
    print("="*60)
    app.run(host="0.0.0.0", port=5001, debug=True)