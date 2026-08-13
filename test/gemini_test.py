import asyncio
import os

import sounddevice as sd

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"

INPUT_RATE = 16000
OUTPUT_RATE = 24000

CHANNELS = 1
CHUNK_SIZE = 1600


async def main():

    config = {
        "response_modalities": ["AUDIO"],
        "input_audio_transcription": {},
        "output_audio_transcription": {},
    }

    async with client.aio.live.connect(
        model=MODEL,
        config=config
    ) as session:

        print("Connected!")
        print("Speak into your microphone.")
        print("Press Ctrl+C to stop.")

        # -----------------------------
        # SPEAKER
        # -----------------------------

        speaker = sd.RawOutputStream(
            samplerate=OUTPUT_RATE,
            channels=1,
            dtype="int16",
            blocksize=0
        )

        speaker.start()

        # -----------------------------
        # MICROPHONE
        # -----------------------------

        loop = asyncio.get_running_loop()

        def mic_callback(indata, frames, time, status):

            if status:
                print("Mic:", status)

            audio = indata.copy().tobytes()

            asyncio.run_coroutine_threadsafe(
                session.send_realtime_input(
                    audio=types.Blob(
                        data=audio,
                        mime_type="audio/pcm;rate=16000"
                    )
                ),
                loop
            )

        microphone = sd.InputStream(
            samplerate=INPUT_RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK_SIZE,
            callback=mic_callback
        )

        microphone.start()

        # -----------------------------
        # RECEIVE GEMINI
        # -----------------------------

        try:

            async for response in session.receive():

                if not response.server_content:
                    continue

                content = response.server_content

                # What you said
                if content.input_transcription:

                    print(
                        "You:",
                        content.input_transcription.text
                    )

                # What Gemini said
                if content.output_transcription:

                    print(
                        "Gemini:",
                        content.output_transcription.text
                    )

                # Gemini's audio
                if content.model_turn:

                    for part in content.model_turn.parts:

                        if part.inline_data:

                            audio = part.inline_data.data

                            # PLAY AUDIO
                            speaker.write(audio)

        finally:

            microphone.stop()
            microphone.close()

            speaker.stop()
            speaker.close()


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nStopped.")