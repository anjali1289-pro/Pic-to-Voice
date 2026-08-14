# train_model.py
"""
Training script that saves the FULL model (model.save) and resumes exactly by loading with load_model.
Usage:
  python train_model.py --batch_size 64 --epochs 30
"""
# --- FIX FOR OLD PICKLED TOKENIZER USING keras.src ---
import sys
try:
    import keras
    sys.modules.setdefault("keras.src", keras)
    if hasattr(keras, "preprocessing"):
        sys.modules.setdefault("keras.src.preprocessing", keras.preprocessing)
        if hasattr(keras.preprocessing, "text"):
            sys.modules.setdefault("keras.src.preprocessing.text", keras.preprocessing.text)
except Exception:
    pass
# ------------------------------------------------------

import os
import pickle
import argparse
import numpy as np
from math import ceil

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (Input, Dense, LSTM, Embedding, Dropout, add,
                                     GlobalAveragePooling1D, MultiHeadAttention)
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, EarlyStopping

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PATH = os.path.join(BASE, "features", "encoded_resnet50.pkl")
CAPTIONS_PATH = os.path.join(BASE, "dataset", "captions.txt")
TOKENIZER_PATH = os.path.join(BASE, "model", "tokenizer.pkl")
MODEL_OUT = os.path.join(BASE, "model", "caption_model.h5")
LOG_CSV = os.path.join(BASE, "model", "training_log.csv")

DEFAULTS = {
    "embed_dim": 256,
    "lstm_units": 256,
    "vocab_size": 8000,
    "batch_size": 64,
    "epochs": 20,
    "max_length": None,
}

def load_features(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def load_captions(path):
    captions = {}
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            img, cap = parts
            captions.setdefault(img, []).append(cap)
    return captions

def compute_max_length(tokenizer, captions):
    max_len = 0
    for caps in captions.values():
        for c in caps:
            seq = tokenizer.texts_to_sequences(["startseq " + c + " endseq"])[0]
            if len(seq) > max_len:
                max_len = len(seq)
    return max_len

def data_generator(features_map, captions_map, tokenizer, max_length, image_list, batch_size):
    image_names = list(image_list)
    while True:
        np.random.shuffle(image_names)
        X1_batch, X2_batch, y_batch = [], [], []
        for img_name in image_names:
            if img_name not in features_map:
                continue
            feats = features_map[img_name]
            desc_list = captions_map.get(img_name, [])
            for desc in desc_list:
                seq = tokenizer.texts_to_sequences(["startseq " + desc + " endseq"])[0]
                for i in range(1, len(seq)):
                    in_seq, out_word = seq[:i], seq[i]
                    in_seq_padded = pad_sequences([in_seq], maxlen=max_length)[0]
                    X1_batch.append(feats)
                    X2_batch.append(in_seq_padded)
                    y_batch.append(out_word)
                    if len(X1_batch) >= batch_size:
                        yield [np.array(X1_batch, dtype=np.float32), np.array(X2_batch, dtype=np.int32)], np.array(y_batch, dtype=np.int32)
                        X1_batch, X2_batch, y_batch = [], [], []
        if X1_batch:
            yield [np.array(X1_batch, dtype=np.float32), np.array(X2_batch, dtype=np.int32)], np.array(y_batch, dtype=np.int32)

def build_model(vocab_size, max_length, embed_dim=256, lstm_units=256):
    inputs1 = Input(shape=(2048,), name="image_input")
    fe = Dropout(0.5)(inputs1)
    fe = Dense(embed_dim, activation="relu", name="image_dense")(fe)

    inputs2 = Input(shape=(max_length,), name="seq_input")
    se = Embedding(vocab_size, embed_dim, mask_zero=True, name="embed")(inputs2)
    se = Dropout(0.5)(se)
    se = LSTM(lstm_units, return_sequences=True, name="lstm_seq")(se)

    att = MultiHeadAttention(num_heads=4, key_dim=embed_dim, name="mha")(se, se)
    att_pool = GlobalAveragePooling1D(name="att_pool")(att)
    att_proj = Dense(embed_dim, activation="relu", name="att_proj")(att_pool)

    merged = add([fe, att_proj])
    merged = Dense(lstm_units, activation="relu", name="decoder_fc")(merged)
    outputs = Dense(vocab_size, activation="softmax", name="predictions")(merged)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(optimizer=Adam(), loss="sparse_categorical_crossentropy", metrics=["sparse_categorical_accuracy"])
    return model

def main(args):
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    print("Loading tokenizer...")
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    actual_vocab = min(args.vocab_size, len(tokenizer.word_index) + 1)
    print("Vocab size:", actual_vocab)

    print("Loading captions and features...")
    captions = load_captions(CAPTIONS_PATH)
    features = load_features(FEATURES_PATH)
    print("Captions:", len(captions))
    print("Features:", len(features))

    image_names = sorted(list(captions.keys()))
    if args.max_images:
        image_names = image_names[:args.max_images]
        print(f"Quick-run: using first {len(image_names)} images")

    if args.max_length is None:
        max_length = compute_max_length(tokenizer, captions)
    else:
        max_length = args.max_length
    print("Max caption length:", max_length)

    model = None
    if os.path.exists(MODEL_OUT):
        try:
            print("Found existing full model at", MODEL_OUT, "-- loading to resume...")
            model = load_model(MODEL_OUT)
            print("Loaded model. Ready to resume.")
        except Exception as e:
            print("Warning: could not load existing model. Will build new. Error:", e)
            model = None

    if model is None:
        model = build_model(actual_vocab, max_length, embed_dim=args.embed_dim, lstm_units=args.lstm_units)
        print("Built new model.")

    model.summary()

    total_samples = 0
    for img in image_names:
        for d in captions.get(img, []):
            seq = tokenizer.texts_to_sequences(["startseq " + d + " endseq"])[0]
            total_samples += max(0, len(seq) - 1)
    print("Total training samples (approx):", total_samples)

    steps_per_epoch = max(1, ceil(total_samples / args.batch_size))
    print("Steps per epoch:", steps_per_epoch)

    generator = data_generator(features, captions, tokenizer, max_length, image_names, args.batch_size)

    checkpoint = ModelCheckpoint(MODEL_OUT, monitor="loss", verbose=1, save_best_only=True, mode="min", save_weights_only=False)
    csv_logger = CSVLogger(LOG_CSV, append=True)
    early = EarlyStopping(monitor="loss", patience=6)

    model.fit(generator,
              epochs=args.epochs,
              steps_per_epoch=steps_per_epoch,
              callbacks=[checkpoint, csv_logger, early],
              verbose=1)
    print("Training finished. Model saved to", MODEL_OUT)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed_dim", type=int, default=DEFAULTS["embed_dim"])
    parser.add_argument("--lstm_units", type=int, default=DEFAULTS["lstm_units"])
    parser.add_argument("--vocab_size", type=int, default=DEFAULTS["vocab_size"])
    parser.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--max_length", type=int, default=DEFAULTS["max_length"])
    parser.add_argument("--max_images", type=int, default=0, help="limit number of images (0 => all)")
    args = parser.parse_args()

    if args.max_images <= 0:
        args.max_images = None

    main(args)
