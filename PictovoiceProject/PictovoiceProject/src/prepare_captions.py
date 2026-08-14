# prepare_captions.py
# Usage: python prepare_captions.py
import os
import re
import string

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT_DIR = os.path.join(BASE, "dataset", "Flickr8k_text")
OUT_CAP_FILE = os.path.join(BASE, "dataset", "captions.txt")

def clean_caption(c):
    c = c.lower()
    c = c.replace("-", " ")
    c = re.sub(r"[^a-z\s']", " ", c)
    c = re.sub(r"\s+", " ", c).strip()
    return c

def build():
    token_file = os.path.join(TEXT_DIR, "Flickr8k.token.txt")
    if not os.path.exists(token_file):
        raise FileNotFoundError("Flickr8k.token.txt not found in dataset/Flickr8k_text")
    captions = {}
    with open(token_file, "r", encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            img_and_id, caption = line.split("\t")
            img_name = img_and_id.split("#")[0]
            cap = clean_caption(caption)
            captions.setdefault(img_name, []).append(cap)

    os.makedirs(os.path.dirname(OUT_CAP_FILE), exist_ok=True)
    with open(OUT_CAP_FILE, "w", encoding="utf8") as out:
        for img, caps in captions.items():
            for c in caps:
                out.write(f"{img}\t{c}\n")
    print("Wrote captions to", OUT_CAP_FILE)

if __name__ == "__main__":
    build()
