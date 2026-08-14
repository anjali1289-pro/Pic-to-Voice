import os
import uuid
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
from gtts import gTTS
from transformers import BlipProcessor, BlipForConditionalGeneration

# Explicitly set static folder for audio serving
app = Flask(__name__, static_folder='static')
CORS(app)

# Setup directories
UPLOAD_FOLDER = 'uploads'
STATIC_AUDIO = os.path.join('static', 'audio')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_AUDIO, exist_ok=True)

# Load AI Models
print("Loading AI models... please wait.")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    img_id = str(uuid.uuid4())
    img_path = os.path.join(UPLOAD_FOLDER, f"{img_id}.jpg")
    file.save(img_path)

    try:
        # Generate Caption
        raw_image = Image.open(img_path).convert('RGB')
        inputs = processor(raw_image, return_tensors="pt")
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)

        # Generate Speech
        audio_filename = f"{img_id}.mp3"
        audio_path = os.path.join(STATIC_AUDIO, audio_filename)
        tts = gTTS(text=caption, lang='en')
        tts.save(audio_path)

        os.remove(img_path)

        return jsonify({
            "caption": caption.capitalize(),
            # This path matches the folder structure
            "audio_file": f"/static/audio/{audio_filename}"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# This ensures the browser can actually download the file
@app.route('/static/<path:path>')
def send_static(path):
    return send_from_directory('static', path)

if __name__ == '__main__':
    app.run(debug=True, port=5000)