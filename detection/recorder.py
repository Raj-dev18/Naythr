import numpy as np
import soundfile as sf


class VoiceRecorder:

    def __init__(
        self,
        sample_rate=16000,
        silence_threshold=500,
        silence_chunks=15,
        output_file="command.wav",
    ):

        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.silence_chunks = silence_chunks
        self.output_file = output_file

        self.recording = False
        self.speech_started = False

        self.frames = []

        self.silent = 0

    def start(self):

        self.recording = True
        self.speech_started = False

        self.frames = []
        self.silent = 0

        print("\n🎙 Waiting for speech...")

    def feed(self, chunk):

        if not self.recording:
            return None

        audio = chunk.flatten()

        rms = np.sqrt(np.mean(audio.astype(np.float32) ** 2))

        print(f"\rRMS {rms:.0f}", end="")

        # --------------------------------------------------
        # Waiting for the user to start talking
        # --------------------------------------------------

        if not self.speech_started:

            if rms > self.silence_threshold:

                self.speech_started = True

                print("\nSpeech detected!")

            else:
                return None

        # --------------------------------------------------
        # We are recording now
        # --------------------------------------------------

        self.frames.append(audio.copy())

        if rms < self.silence_threshold:

            self.silent += 1

        else:

            self.silent = 0

        if self.silent >= self.silence_chunks:

            self.recording = False

            audio = np.concatenate(self.frames)

            sf.write(
                self.output_file,
                audio,
                self.sample_rate,
            )

            print("\nSaved:", self.output_file)

            return self.output_file

        return None