# create_sequences.py
# Usage: python create_sequences.py
import os
import pickle
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPTIONS_FILE = os.path.join(BASE, "dataset", "captions.txt")
FEATURES_FILE = os.path.join(BASE, "features", "encoded_resnet50.pkl")
TOKENIZER_PATH = os.path.join(BASE, "model", "tokenizer.pkl")

def load_captions(captions_path):
    captions = {}
    with open(captions_path, "r", encoding="utf8") as f:
        for line in f:
            img, cap = line.strip().split("\t")
            captions.setdefault(img, []).append(cap)
    return captions

def build_tokenizer(captions, num_words=8000):
    all_caps = []
    for caps in captions.values():
        all_caps.extend(["startseq " + c + " endseq" for c in caps])
    tokenizer = Tokenizer(num_words=num_words, oov_token="unk")
    tokenizer.fit_on_texts(all_caps)
    return tokenizer

def main():
    os.makedirs(os.path.join(BASE, "model"), exist_ok=True)
    captions = load_captions(CAPTIONS_FILE)
    tokenizer = build_tokenizer(captions, num_words=8000)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    print("Saved tokenizer to", TOKENIZER_PATH)

    # compute max_length for padding
    texts = ["startseq " + c + " endseq" for caps in captions.values() for c in caps]
    sequences = tokenizer.texts_to_sequences(texts)
    max_length = max(len(s) for s in sequences)
    print("Max caption length:", max_length)

if __name__ == "__main__":
    main()
