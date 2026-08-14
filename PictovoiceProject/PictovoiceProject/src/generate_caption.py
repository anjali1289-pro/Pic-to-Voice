# generate_caption.py
"""
Generate captions from a trained caption_model.h5 + tokenizer.pkl

- Uses beam search (better than greedy).
- Expects a 2048-d ResNet feature vector from main.py.
"""

# --- FIX for old pickled keras tokenizer (keras.src vs keras) ---
import sys
try:
    import keras
    sys.modules.setdefault("keras.src", keras)
    if hasattr(keras, "preprocessing"):
        sys.modules.setdefault("keras.src.preprocessing", keras.preprocessing)
        if hasattr(keras.preprocessing, "text"):
            sys.modules.setdefault("keras.src.preprocessing.text", keras.preprocessing.text)
except Exception:
    # if anything fails we just continue; normal imports still work
    pass
# ----------------------------------------------------------------

import os
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE)
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "caption_model.h5")
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "model", "tokenizer.pkl")

# ---------- lazy load model + tokenizer ----------
_model = None
_tokenizer = None
_index_word = None
_MAX_LEN = 34   # max caption length used during training (approx)

def _load_model_and_tokenizer():
    global _model, _tokenizer, _index_word
    if _model is None:
        print("Loading caption model from:", MODEL_PATH)
        _model = load_model(MODEL_PATH, compile=False)
    if _tokenizer is None:
        print("Loading tokenizer from:", TOKENIZER_PATH)
        with open(TOKENIZER_PATH, "rb") as f:
            _tokenizer = pickle.load(f)
        _index_word = {v: k for k, v in _tokenizer.word_index.items()}

# ---------- BEAM SEARCH DECODER ----------
def _beam_search(feature_vec, beam_width=5, max_length=_MAX_LEN):
    """
    feature_vec: numpy array shape (2048,)
    returns: caption string without startseq/endseq
    """
    _load_model_and_tokenizer()
    model = _model
    tokenizer = _tokenizer
    index_word = _index_word

    # each item: (sequence_words_list, score)
    sequences = [(["startseq"], 0.0)]

    for _ in range(max_length):
        all_candidates = []
        for seq, score in sequences:
            # if already finished, keep as is
            if seq[-1] == "endseq":
                all_candidates.append((seq, score))
                continue

            # encode current sequence
            seq_encoded = tokenizer.texts_to_sequences([" ".join(seq)])[0]
            seq_encoded = pad_sequences([seq_encoded], maxlen=max_length)

            # predict next-word distribution
            yhat = model.predict(
                [feature_vec.reshape(1, -1), seq_encoded],
                verbose=0
            )[0]

            # work in log space to avoid underflow
            log_probs = np.log(yhat + 1e-10)

            # pick top-k candidates
            top_idxs = np.argsort(log_probs)[-beam_width:]
            for idx in top_idxs:
                word = index_word.get(idx)
                if not word:
                    continue
                new_seq = seq + [word]
                new_score = score - log_probs[idx]  # lower is better
                all_candidates.append((new_seq, new_score))

        # keep best beams
        ordered = sorted(all_candidates, key=lambda tup: tup[1])
        sequences = ordered[:beam_width]

    # best sequence is first
    best_seq = sequences[0][0]
    # remove startseq/endseq
    best_seq = [w for w in best_seq if w not in ("startseq", "endseq")]
    return " ".join(best_seq) if best_seq else "a photo"

# ---------- PUBLIC FUNCTION CALLED FROM main.py ----------
def caption_image_file(image_path, resnet_feature=None, beam_width=5):
    """
    image_path: not used directly here (kept for compatibility)
    resnet_feature: REQUIRED 2048-d numpy array from ResNet avg_pool layer
    """
    if resnet_feature is None:
        # main.py MUST pass this (and it does in our pipeline)
        raise ValueError("resnet_feature must be provided in current pipeline.")

    caption = _beam_search(np.array(resnet_feature), beam_width=beam_width)
    return caption
