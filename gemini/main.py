import sys
import os
import cv2
import time
import atexit
import random
from PIL import Image

# Add parent directory to path to use existing modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from detection.audio_stream import AudioStream
from detection.wake_word import WakeWordDetector
from detection.recorder import VoiceRecorder
from detection.whisper import SpeechToText
from camera.ip_camera import IPCamera
from response.router import IntentRouter, Intent
from tts.speaker import Speaker
from speech_pipeline import SpeechPipeline
from config import GEMINI_API_KEY

from google import genai
from google.genai import types

CAMERA_URL = "http://192.168.217.232:8080/video"

def main():
    if not GEMINI_API_KEY:
        print("Please set GEMINI_API_KEY in .env or config")
        return

    client = genai.Client(api_key=GEMINI_API_KEY)

    print("Initializing Camera...")
    camera = IPCamera(CAMERA_URL)
    camera.start()

    print("Initializing Speaker and Speech Pipeline...")
    speaker = Speaker()
    speech = SpeechPipeline(speaker)
    atexit.register(speech.shutdown)

    print("Initializing Voice Pipeline...")
    stream = AudioStream()
    wake = WakeWordDetector()
    recorder = VoiceRecorder()
    whisper = SpeechToText()
    router = IntentRouter()

    stream.start()

    general_sys_prompt = """You are a real-time environmental awareness assistant for a visually impaired user.
Keep all responses extremely short, concise, and functional (1-2 lines maximum).
Only provide a more detailed explanation (up to 3 lines) if the user explicitly asks for it.
Do not give flowery descriptions. Be direct. You will receive an image frame from the user's camera with every query to provide context. Base your answers on what you see in the image if relevant."""

    general_chat = client.chats.create(
        model="gemini-3.1-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=general_sys_prompt
        )
    )
    
    state = "LISTENING"
    around_me_session = False
    around_me_chat = None

    print("\n" + "="*60)
    print("Gemini Voice Assistant Ready!")
    print("Say a wake word to start.")
    print("="*60 + "\n")

    while True:
        chunk = stream.get_chunk()
        
        # ========================================================
        # LISTENING
        # ========================================================
        if state == "LISTENING":
            if wake.detect(chunk):
                speech.stop() # Interrupts any playing TTS immediately
                recorder.start()
                state = "RECORDING"

        # ========================================================
        # RECORDING
        # ========================================================
        elif state == "RECORDING":
            file = recorder.feed(chunk)
            if file:
                state = "TRANSCRIBING"

        # ========================================================
        # TRANSCRIBING & PROCESSING
        # ========================================================
        elif state == "TRANSCRIBING":
            print("\nTranscribing...\n")
            w_start = time.time()
            text = whisper.transcribe(file)
            print(f"Whisper time: {time.time() - w_start:.2f}s")
            
            # Empty transcription filter
            if not text or not text.strip():
                state = "LISTENING"
                continue
            
            intent = router.route(text)

            print("=" * 60)
            print(f"Transcribed: {text}")
            print(f"Intent (original): {intent}")
            print("=" * 60)

            # Cancel intent check
            if intent == Intent.CANCEL:
                print("Cancelled.")
                speech.stop() # Ensure it's stopped
                state = "LISTENING"
                if around_me_session:
                    print("Ending Around Me session.")
                    around_me_session = False
                    around_me_chat = None
                continue

            # Capture frame for ALL queries (general, read, translate, around me)
            frame = camera.get_frame()
            pil_image = None
            if frame is not None:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)

            # Around me session loop (intercepts everything except CANCEL)
            if around_me_session:
                # Session closure trigger
                if "that's it" in text.lower() or "thats it" in text.lower():
                    print("Trigger received: 'thats it'. Closing Around Me session.")
                    speech.sentences.put("Got it, closing session.")
                    around_me_session = False
                    around_me_chat = None
                    state = "LISTENING"
                    continue
                
                # Filler response with 1s delay (bypassing parser so it speaks immediately)
                time.sleep(1.0)
                speech.sentences.put(random.choice(["Scanning the area.", "Let me look around.", "Checking your surroundings.", "Give me a sec, taking a look."]))
                
                print("\n[Around Me Session] Thinking...\n")
                contents = []
                if pil_image is not None:
                    contents.append(pil_image)
                
                # Send the native audio
                try:
                    with open(file, "rb") as f:
                        audio_bytes = f.read()
                    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
                    contents.append(audio_part)
                except Exception as e:
                    print(f"Error loading audio file: {e}")
                    contents.append(text) # Fallback to text
                
                try:
                    gem_start = time.time()
                    response_stream = around_me_chat.send_message_stream(contents)
                    first_chunk = True
                    for chunk_resp in response_stream:
                        if first_chunk:
                            print(f"Gemini TTFT: {time.time() - gem_start:.2f}s")
                            first_chunk = False
                        if chunk_resp.text:
                            print(chunk_resp.text, end="", flush=True)
                            safe_text = chunk_resp.text.replace(",", ".")
                            speech.push_text(safe_text)
                    speech.finish_response()
                    print()
                except Exception as e:
                    print(f"Error calling Gemini: {e}")
                
                state = "LISTENING"
                continue

            # Add after-message responses for new sessions to hide latency (bypass parser)
            time.sleep(1.0)
            if intent == Intent.AROUND_ME:
                speech.sentences.put(random.choice(["Scanning the area.", "Let me look around.", "Checking your surroundings.", "Give me a sec, taking a look."]))
            elif intent == Intent.READ:
                speech.sentences.put(random.choice(["Let me read that.", "Looking at the text.", "Just a sec, reading."]))
            elif intent == Intent.TRANSLATE:
                speech.sentences.put(random.choice(["Translating for you.", "Give me a second to translate.", "Working on the translation."]))
            elif intent == Intent.GENERAL:
                speech.sentences.put(random.choice(["Give me a sec.", "Thinking.", "Let me see.", "Working on it.", "Hold on."]))

            # Around me initialization
            if intent == Intent.AROUND_ME:
                print("Starting Around Me session...")
                around_me_session = True
                
                around_me_sys_prompt = """You are a real-time environmental awareness assistant for a visually impaired user. 
Keep responses extremely brief, conversational, and functional (1-2 lines maximum). 
Focus strictly on layout, obstacles, and key objects.
Example output: 'There is a wardrobe in front of you, the path is clear, and the door is closed.'
Do not give flowery descriptions. Do not list small items on tables. Do not mention colors unless explicitly asked.
Only provide a more detailed explanation (up to 3 lines max) if the user explicitly asks for it."""

                # Native Audio Dialog model configuration
                around_me_chat = client.chats.create(
                    model="gemini-2.5-flash",
                    config=types.GenerateContentConfig(
                        system_instruction=around_me_sys_prompt
                    )
                )
                
                print("\n[Around Me Session] Processing first input...\n")
                contents = []
                if pil_image is not None:
                    contents.append(pil_image)
                    
                try:
                    with open(file, "rb") as f:
                        audio_bytes = f.read()
                    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")
                    contents.append(audio_part)
                except Exception as e:
                    print(f"Error loading audio file: {e}")
                    contents.append(text)
                
                try:
                    gem_start = time.time()
                    response_stream = around_me_chat.send_message_stream(contents)
                    first_chunk = True
                    for chunk_resp in response_stream:
                        if first_chunk:
                            print(f"Gemini TTFT: {time.time() - gem_start:.2f}s")
                            first_chunk = False
                        if chunk_resp.text:
                            print(chunk_resp.text, end="", flush=True)
                            safe_text = chunk_resp.text.replace(",", ".")
                            speech.push_text(safe_text)
                    speech.finish_response()
                    print()
                except Exception as e:
                    print(f"Error calling Gemini: {e}")
                
                state = "LISTENING"
                continue

            # TRANSLATE intent handled separately with native audio using Live API
            if intent == Intent.TRANSLATE:
                print("\nTranslating with Gemini Live API...\n")
                
                async def run_translation():
                    gem_start = time.time()
                    audio_data = bytearray()
                    try:
                        async with client.aio.live.connect(
                            model="gemini-2.5-flash-native-audio-preview-12-2025",
                            config=types.LiveConnectConfig(
                                response_modalities=["AUDIO"],
                                speech_config=types.SpeechConfig(
                                    voice_config=types.VoiceConfig(
                                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                            voice_name="Puck"
                                        )
                                    )
                                ),
                                system_instruction="""You are a translation assistant.
Translate the user's speech into the requested language, or Spanish if none is specified.
Output only the translated speech.
Do not explain anything.
Do not answer the user."""
                            ),
                        ) as session:
                            
                            if pil_image is not None:
                                print("Sending camera frame to Live translation...")
                                await session.send_realtime_input(media=pil_image)

                            import soundfile as sf
                            data, samplerate = sf.read(file, dtype='int16')
                            audio_bytes = data.tobytes()
                                
                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=audio_bytes,
                                    mime_type=f"audio/pcm;rate={samplerate}"
                                )
                            )
                            await session.send_realtime_input(audio_stream_end=True)
                            
                            print(f"Gemini Live TTFT: {time.time() - gem_start:.2f}s")
                            
                            async for response in session.receive():
                                server_content = response.server_content
                                if server_content and server_content.model_turn:
                                    for part in server_content.model_turn.parts:
                                        if part.inline_data and part.inline_data.data:
                                            audio_data.extend(part.inline_data.data)
                                if server_content and server_content.turn_complete:
                                    break
                                    
                        if audio_data:
                            import numpy as np
                            data = np.frombuffer(audio_data, dtype=np.int16)
                            samplerate = 24000
                            speech.audio.put(("translation", (data, samplerate)))
                        else:
                            print("No audio returned for translation.")
                    except Exception as e:
                        print(f"Error in Live Translation: {e}")

                import asyncio
                asyncio.run(run_translation())
                
                state = "LISTENING"
                continue

            # Default: GENERAL, READ
            print("\nThinking (General Context)...\n")
            
            contents = [text]
            if pil_image is not None:
                print("Adding current camera frame to context...")
                contents.append(pil_image)

            try:
                # Stream the response
                gem_start = time.time()
                response_stream = general_chat.send_message_stream(contents)
                first_chunk = True
                for chunk_resp in response_stream:
                    if first_chunk:
                        print(f"Gemini TTFT: {time.time() - gem_start:.2f}s")
                        first_chunk = False
                    if chunk_resp.text:
                        print(chunk_resp.text, end="", flush=True)
                        # Avoid Kokoro 510 limit by splitting on commas
                        safe_text = chunk_resp.text.replace(",", ".")
                        speech.push_text(safe_text)
                speech.finish_response()
                print()
            except Exception as e:
                print(f"Error calling Gemini: {e}")

            state = "LISTENING"

if __name__ == "__main__":
    main()
