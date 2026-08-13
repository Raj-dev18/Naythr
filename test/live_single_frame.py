import asyncio
import os
import cv2
import sounddevice as sd

from dotenv import load_dotenv
from google import genai
from google.genai import types


# =========================================================
# CONFIG
# =========================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"

CAMERA_URL = "http://192.168.217.232:8080/video"

INPUT_RATE = 16000
OUTPUT_RATE = 24000

MIC_BLOCK_SIZE = 1600


# =========================================================
# MAIN
# =========================================================

async def main():

    config = {
        "response_modalities": ["AUDIO"],

        "input_audio_transcription": {},
        "output_audio_transcription": {},

        "realtime_input_config": {
            "automatic_activity_detection": {
                "disabled": False
            }
        },

        "system_instruction": """
You are a real-time visual assistant.

You receive an image when the user asks something that may
require visual context.

Use the image together with the user's spoken request.

Be concise and conversational.
Do not describe everything in the image unless asked.
Prioritize useful information relevant to the user's question.
"""
    }

    async with client.aio.live.connect(
        model=MODEL,
        config=config
    ) as session:

        print("Connected to Gemini Live")

        # =================================================
        # CAMERA
        #
        # Camera runs LOCALLY.
        # Frames are NOT sent to Gemini continuously.
        # =================================================

        camera = cv2.VideoCapture(CAMERA_URL)

        if not camera.isOpened():
            print("Could not open IP camera")
            return

        print("Camera connected!")

        latest_frame = None

        # -------------------------------------------------
        # Local camera reader
        # -------------------------------------------------

        async def camera_reader():

            nonlocal latest_frame

            while True:

                ret, frame = camera.read()

                if ret:
                    latest_frame = frame

                await asyncio.sleep(0.05)   # ~20 FPS locally

        # =================================================
        # SPEAKER
        # =================================================

        speaker = sd.RawOutputStream(
            samplerate=OUTPUT_RATE,
            channels=1,
            dtype="int16",
            blocksize=0
        )

        speaker.start()

        # =================================================
        # AUDIO QUEUE
        # =================================================

        audio_queue = asyncio.Queue()

        async def play_audio():

            while True:

                audio = await audio_queue.get()

                await asyncio.to_thread(
                    speaker.write,
                    audio
                )

                audio_queue.task_done()

        # =================================================
        # MICROPHONE
        # =================================================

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
            blocksize=MIC_BLOCK_SIZE,
            callback=mic_callback
        )

        microphone.start()

        # =================================================
        # SEND ONE CAMERA FRAME
        # =================================================

        frame_lock = asyncio.Lock()

        async def send_one_frame():

            nonlocal latest_frame

            async with frame_lock:

                if latest_frame is None:
                    print("No camera frame available")
                    return

                frame = latest_frame.copy()

            success, encoded = cv2.imencode(
                ".jpg",
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    70
                ]
            )

            if not success:
                print("Failed to encode camera frame")
                return

            await session.send_realtime_input(
                video=types.Blob(
                    data=encoded.tobytes(),
                    mime_type="image/jpeg"
                )
            )

            print("📷 Sent ONE camera frame")

        # =================================================
        # RECEIVE GEMINI
        # =================================================

        frame_sent_for_turn = False

        async def receive():

            nonlocal frame_sent_for_turn

            async for response in session.receive():

                if not response.server_content:
                    continue

                content = response.server_content

                # -----------------------------------------
                # USER SPEECH TRANSCRIPTION
                # -----------------------------------------

                if content.input_transcription:

                    text = content.input_transcription.text

                    print("You:", text)

                    # -------------------------------------
                    # IMPORTANT:
                    #
                    # One image for this conversational turn
                    # -------------------------------------

                    if not frame_sent_for_turn:

                        await send_one_frame()

                        frame_sent_for_turn = True

                # -----------------------------------------
                # GEMINI TRANSCRIPTION
                # -----------------------------------------

                if content.output_transcription:

                    print(
                        "Gemini:",
                        content.output_transcription.text
                    )

                # -----------------------------------------
                # GEMINI AUDIO
                # -----------------------------------------

                if content.model_turn:

                    for part in content.model_turn.parts:

                        if part.inline_data:

                            await audio_queue.put(
                                part.inline_data.data
                            )

                # -----------------------------------------
                # TURN FINISHED
                #
                # Next user turn gets a fresh frame.
                # -----------------------------------------

                if content.turn_complete:

                    frame_sent_for_turn = False

                    print("--- waiting for next turn ---")

        # =================================================
        # RUN EVERYTHING
        # =================================================

        try:

            await asyncio.gather(
                camera_reader(),
                receive(),
                play_audio()
            )

        finally:

            microphone.stop()
            microphone.close()

            speaker.stop()
            speaker.close()

            camera.release()


# =========================================================
# START
# =========================================================

if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\nStopped.")