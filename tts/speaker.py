from pathlib import Path

import sounddevice as sd

from kokoro_onnx import Kokoro
from pathlib import Path

import sounddevice as sd

from kokoro_onnx import Kokoro
import random

class Speaker:

    def __init__(self):

        root = Path(__file__).resolve().parent.parent

        model = root / "voices" / "kokoro-v1.0.onnx"

        voices = root / "voices" / "voices-v1.0.bin"

        print("Loading Kokoro...")

        self.tts = Kokoro(
            model_path=str(model),
            voices_path=str(voices),
        )

        self.voice = "am_michael"

        print("Speaker Ready!")

    def speak(self, text):

        if not text:
            return

        self.play_audio(self.synthesize(text))

    def synthesize(self, text):
        """Generate audio without playing it; safe to call from the TTS worker."""
        if not text:
            return None
        return self.tts.create(
            text=text,
            voice=self.voice,
            speed=1.0,
            lang="en-us",
        )

    def play_audio(self, audio):
        """Play one already-generated audio item."""
        if audio is None:
            return
        samples, sample_rate = audio
        sd.play(samples, sample_rate)
        sd.wait()

    def stop_audio(self):
        sd.stop()


    print("Speaker module loaded")
