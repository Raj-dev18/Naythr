import asyncio
import os
import cv2
import sounddevice as sd

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.1-flash-live-preview"

CAMERA_URL = "http://192.168.1.4:8080/video"

INPUT_RATE = 16000
OUTPUT_RATE = 24000
CHUNK_SIZE = 1600


async def main():

    config = {
        "response_modalities": ["AUDIO"],

        "input_audio_transcription": {},
        "output_audio_transcription": {},

        "realtime_input_config": {
            "automatic_activity_detection": {
                "disabled": False,
                "silence_duration_ms": 300,
            }
        }
    }

    async with client.aio.live.connect(
        model=MODEL,
        config=config
    ) as session:

        print("Connected to Gemini Live")

        # ==========================================
        # CAMERA
        # ==========================================

        camera = cv2.VideoCapture(CAMERA_URL)

        if not camera.isOpened():
            print("Could not open camera!")
            return

        print("Camera connected!")

        # ==========================================
        # AUDIO QUEUE
        # ==========================================

        audio_queue = asyncio.Queue()

        # ==========================================
        # SPEAKER
        # ==========================================

        speaker = sd.RawOutputStream(
            samplerate=OUTPUT_RATE,
            channels=1,
            dtype="int16",
            blocksize=0
        )

        speaker.start()

        # ==========================================
        # MICROPHONE
        # ==========================================

        loop = asyncio.get_running_loop()

        def mic_callback(indata, frames, time, status):

            if status:
                print("Mic:", status)

            audio = indata.copy().tobytes()
            print("🎤 mic", len(audio))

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

        # ==========================================
        # CAMERA TASK
        # ==========================================

        async def send_camera():

            while True:

                ret, frame = camera.read()

                if not ret:
                    await asyncio.sleep(1)
                    continue

                success, encoded = cv2.imencode(
                    ".jpg",
                    frame
                )

                if success:

                    await session.send_realtime_input(
                        video=types.Blob(
                            data=encoded.tobytes(),
                            mime_type="image/jpeg"
                        )
                    )

                await asyncio.sleep(1)

        # ==========================================
        # SPEAKER TASK
        # ==========================================

        async def play_audio():

            while True:

                audio = await audio_queue.get()

                # IMPORTANT:
                # speaker.write() is blocking,
                # so don't block the asyncio loop.
                await asyncio.to_thread(
                    speaker.write,
                    audio
                )

                audio_queue.task_done()

        # ==========================================
        # RECEIVE GEMINI
        # ==========================================

        async def receive():

            async for response in session.receive():

                if not response.server_content:
                    continue

                content = response.server_content

                # --------------------------
                # USER TRANSCRIPTION
                # --------------------------

                if content.input_transcription:

                    print(
                        "You:",
                        content.input_transcription.text
                    )

                # --------------------------
                # GEMINI TRANSCRIPTION
                # --------------------------

                if content.output_transcription:

                    print(
                        "Gemini:",
                        content.output_transcription.text
                    )

                # --------------------------
                # GEMINI AUDIO
                # --------------------------

                if content.model_turn:

                    for part in content.model_turn.parts:

                        if part.inline_data:

                            await audio_queue.put(
                                part.inline_data.data
                            )

        # ==========================================
        # RUN EVERYTHING
        # ==========================================

        try:

            await asyncio.gather(
                send_camera(),
                receive(),
                play_audio()
            )

        finally:

            microphone.stop()
            microphone.close()

            speaker.stop()
            speaker.close()

            camera.release()


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nStopped.")