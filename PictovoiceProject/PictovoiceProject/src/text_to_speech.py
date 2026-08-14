# text_to_speech.py
import pyttsx3
import os
import time

def tts_save(text, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    engine = pyttsx3.init()
    try:
        rate = engine.getProperty("rate")
        engine.setProperty("rate", int(rate * 0.9))
    except Exception:
        pass
    try:
        if os.path.exists(out_path):
            os.remove(out_path)
    except Exception:
        pass
    engine.save_to_file(text, out_path)
    engine.runAndWait()
    time.sleep(0.1)
    if not os.path.exists(out_path):
        raise RuntimeError("TTS failed to produce audio at: "+out_path)
    return out_path
