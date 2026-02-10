import os
import librosa
import numpy as np
import tensorflow as tf
import whisper
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Setup folder for temporary audio storage
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ============================================
# 1. LOAD AI MODELS
# ============================================
print("🧠 Loading AI Models... Please wait.")

# Load your CNN model (Human vs AI)
MODEL_PATH = 'voice_authenticator_final.h5'
model = tf.keras.models.load_model(MODEL_PATH)

# Load Whisper (Base) for Language Detection
# We use the 'base' model for a good balance of speed and accuracy
whisper_model = whisper.load_model("small")

print("✅ System Ready! Best used with .WAV files.")

# ============================================
# 2. THE PROCESSING PIPELINE
# ============================================

def process_voice_data(file_path):
    try:
        # A. Language Detection (Whisper)
        # We load as 16k mono array - Whisper's preferred format
        audio_whisper, _ = librosa.load(file_path, sr=16000)
        
        # Whisper processes the raw array (Bypasses FFmpeg requirement)
        audio_whisper = whisper.pad_or_trim(audio_whisper)
        mel = whisper.log_mel_spectrogram(audio_whisper).to(whisper_model.device)
        
        _, probs = whisper_model.detect_language(mel)
        detected_lang = max(probs, key=probs.get).upper()

        # B. AI Classification (Your CNN Model)
        # Load at 22050Hz to match your training data
        audio_cnn, _ = librosa.load(file_path, sr=22050, duration=3)
        audio_cnn = librosa.util.fix_length(audio_cnn, size=22050 * 3)
        
        # Extract MFCC Features
        mfcc = librosa.feature.mfcc(y=audio_cnn, sr=22050, n_mfcc=40)
        
        # Standardize/Normalize
        mfcc_norm = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)
        
        return detected_lang, mfcc_norm

    except Exception as e:
        print(f"Processing Error: {e}")
        return None, None

# ============================================
# 3. WEB ROUTES
# ============================================

@app.route('/')
def home():
    return render_template('project.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'audio_file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['audio_file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    # Save the file
    filename = secure_filename(file.filename)
    temp_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(temp_path)

    try:
        # Run the detection pipeline
        language, features = process_voice_data(temp_path)
        
        if features is None:
            return jsonify({"error": "Could not process audio. Use a valid .wav file."}), 400

        # CNN Model Prediction
        # Reshape to: (1, 40, 129, 1)
        input_tensor = features[np.newaxis, ..., np.newaxis]
        prediction = float(model.predict(input_tensor, verbose=0)[0][0])
        
        # Logic: 0 = Human, 1 = AI
        is_ai = prediction > 0.5
        classification = "AI_GENERATED" if is_ai else "HUMAN"
        confidence = prediction if is_ai else (1 - prediction)

        return jsonify({
            "status": "success",
            "classification": classification,
            "confidenceScore": round(confidence * 100, 2),
            "language": language,
            "explanation": f"Detected {language} language. Analysis suggests {classification} patterns."
        })

    except Exception as e:
        return jsonify({"error": f"Server Error: {str(e)}"}), 500
    finally:
        # Clean up the file
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    app.run(debug=True)