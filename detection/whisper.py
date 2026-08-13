import time
from faster_whisper import WhisperModel


class SpeechToText:

    def __init__(self):

        print("Loading Faster Whisper...")

        self.model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
        )

        print("Whisper Ready!")

    def transcribe(self, audio_file):

        start = time.time()

        segments, info = self.model.transcribe(
            audio_file,
            language="en",      # English + Hindi -> English
            beam_size=1,
            vad_filter=True,
        )

        text = " ".join(segment.text.strip() for segment in segments)

        end = time.time()

        print(f"\nWhisper : {(end-start):.2f} sec")
        print(f"Language: {info.language}")

        return text