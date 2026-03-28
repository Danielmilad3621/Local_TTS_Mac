"""Quick TTS test script — generates speech from text."""
from TTS.api import TTS
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fast, lightweight English model (downloads ~100 MB on first run)
tts = TTS(model_name="tts_models/en/ljspeech/vits", progress_bar=True)

text = "Hello! This is a test of the text to speech system running locally on your MacBook."
out_path = os.path.join(OUTPUT_DIR, "test_output.wav")

tts.tts_to_file(text=text, file_path=out_path)
print(f"\nAudio saved to: {out_path}")
print("Play it with:  afplay output/test_output.wav")
