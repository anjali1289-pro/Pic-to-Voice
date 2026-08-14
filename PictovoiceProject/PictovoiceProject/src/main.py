# main.py
# Usage: python main.py

import os
import pickle
import threading
import time
import webbrowser

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

import numpy as np

from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model

import generate_caption as gencap
from text_to_speech import tts_save


# ================================
# PATH SETUP
# ================================
BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE)

MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
AUDIO_DIR = os.path.join(FRONTEND_DIR, "static_audio")
UPLOADS_DIR = os.path.join(PROJECT_ROOT, "dataset", "uploads")

for d in (AUDIO_DIR, UPLOADS_DIR):
    os.makedirs(d, exist_ok=True)

# Flask app
app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "gif"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ================================
# LOAD RESNET50 FOR FEATURE EXTRACTION
# ================================
print("\nLoading ResNet50 feature extractor...")
resnet = ResNet50(weights="imagenet", include_top=True)
resnet_feat_model = Model(inputs=resnet.input, outputs=resnet.get_layer("avg_pool").output)
print("ResNet50 loaded.\n")


# ================================
# ROUTES
# ================================
@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No file part 'image'"}), 400

    f = request.files["image"]
    if f.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not allowed_file(f.filename):
        return jsonify({"error": "File type not allowed"}), 400

    filename = secure_filename(f.filename)
    save_path = os.path.join(UPLOADS_DIR, filename)
    f.save(save_path)

    # ================================
    # FEATURE EXTRACTION
    # ================================
    try:
        img = load_img(save_path, target_size=(224, 224))
        arr = img_to_array(img)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        feat = resnet_feat_model.predict(arr, verbose=0).flatten()
    except Exception as e:
        return jsonify({"error": "Feature extraction failed: " + str(e)}), 500

    # ================================
    # CAPTION GENERATION
    # ================================
    try:
        caption = gencap.caption_image_file(save_path, resnet_feature=feat)
    except Exception as e:
        caption = None

    if not caption or caption.strip() == "":
        caption = "Unable to generate caption."

    # ================================
    # TEXT TO SPEECH
    # ================================
    audio_filename = filename.rsplit(".", 1)[0] + ".wav"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)

    try:
        tts_save(caption, audio_path)
        audio_url = "/static_audio/" + audio_filename
    except Exception:
        audio_url = None

    return jsonify({
        "caption": caption,
        "audio_file": audio_url
    })


# ================================
# AUTO-OPEN BROWSER
# ================================
def open_browser():
    time.sleep(1)
    webbrowser.open("http://127.0.0.1:5000")


# ================================
# MAIN
# ================================
if __name__ == "__main__":
    threading.Thread(target=open_browser).start()
    app.run(host="0.0.0.0", port=5000, debug=True)
