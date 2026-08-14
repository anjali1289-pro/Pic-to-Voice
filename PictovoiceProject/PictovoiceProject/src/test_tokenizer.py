# test_tokenizer.py
# Place this file in pictovoiceproject/src and run: python test_tokenizer.py

import sys, os, pickle, traceback

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tokfile = os.path.join(BASE, "model", "tokenizer.pkl")
print("Tokenizer path:", tokfile)

if not os.path.exists(tokfile):
    print("Tokenizer file NOT FOUND at:", tokfile)
    sys.exit(1)

# try to alias keras.src -> keras
try:
    import keras
    sys.modules.setdefault("keras.src", keras)
    if hasattr(keras, "preprocessing"):
        sys.modules.setdefault("keras.src.preprocessing", keras.preprocessing)
        if hasattr(keras.preprocessing, "text"):
            sys.modules.setdefault("keras.src.preprocessing.text", keras.preprocessing.text)
    print("Installed keras.src aliases")
except Exception as e:
    print("Could not set aliases:", e)

# Attempt to unpickle with normal and latin1 encodings
def attempt_load(desc, loader):
    print("\n---", desc)
    try:
        with open(tokfile, "rb") as f:
            tok = loader(f)
        print("SUCCESS:", type(tok), "vocab-size approx:", getattr(tok, "word_index", {}) and (len(tok.word_index)+1))
        return True
    except Exception:
        print("FAILED - traceback:")
        traceback.print_exc()
        return False

attempt_load("pickle.load normal", lambda f: pickle.load(f))
attempt_load("pickle.load with encoding='latin1'", lambda f: pickle.load(f, encoding='latin1'))

print("\nTEST COMPLETE")
