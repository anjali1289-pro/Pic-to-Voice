# extract_features.py
# Usage: python extract_features.py
import os
import pickle
from tqdm import tqdm
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model

# Paths (adjust if your project root is different)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(BASE, "dataset", "Flickr8k_Dataset")
OUT_PATH = os.path.join(BASE, "features", "encoded_resnet50.pkl")

def extract():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    # load ResNet50 + remove top
    base_model = ResNet50(weights="imagenet", include_top=True)
    model = Model(inputs=base_model.input, outputs=base_model.get_layer("avg_pool").output)
    features = {}
    files = sorted(os.listdir(IMAGES_DIR))
    for img_name in tqdm(files, desc="Images"):
        img_path = os.path.join(IMAGES_DIR, img_name)
        try:
            img = load_img(img_path, target_size=(224, 224))
            arr = img_to_array(img)
            arr = np.expand_dims(arr, axis=0)
            arr = preprocess_input(arr)
            feat = model.predict(arr, verbose=0)
            features[img_name] = feat.flatten()
        except Exception as e:
            print("skip", img_name, e)
            continue

    with open(OUT_PATH, "wb") as f:
        pickle.dump(features, f)
    print("Saved features to", OUT_PATH)

if __name__ == "__main__":
    extract()
