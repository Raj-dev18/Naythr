import atexit

from detection.audio_stream import AudioStream
from detection.wake_word import WakeWordDetector
from detection.recorder import VoiceRecorder
from detection.whisper import SpeechToText

from camera.ip_camera import IPCamera

from response.router import IntentRouter, Intent
from response.general import GeneralAssistant
from response.read import ReadSkill
from response.around_me import execute as around_me
from config import DEBUG_SPOKEN, DEBUG_GENERAL_CALLED, DEBUG_READ_CALLED, DEBUG_QWEN_CALLED

from tts.speaker import Speaker
from speech_pipeline import SpeechPipeline
# ------------------------------------------------------------
# Camera
# ------------------------------------------------------------

CAMERA_URL = "http://192.168.1.4:8080/video"

camera = IPCamera(CAMERA_URL)

camera.start()

#---------------------Speaker -------------------------------

speaker = Speaker()
speech = SpeechPipeline(speaker)
atexit.register(speech.shutdown)
# ------------------------------------------------------------
# Voice Pipeline
# ------------------------------------------------------------

stream = AudioStream()

wake = WakeWordDetector()

recorder = VoiceRecorder()

whisper = SpeechToText()

router = IntentRouter()

general = GeneralAssistant()

reader = ReadSkill(camera)


stream.start()

state = "LISTENING"


while True:

    chunk = stream.get_chunk()

    # ========================================================
    # LISTENING
    # ========================================================

    if state == "LISTENING":

        if wake.detect(chunk):

            speaker.acknowledge()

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
    # TRANSCRIBING
    # ========================================================

    elif state == "TRANSCRIBING":

        print("\nTranscribing...\n")

        text = whisper.transcribe(file)

        intent = router.route(text)

        print("=" * 60)
        print(text)
        print(intent)
        print("=" * 60)

        response = None

        # ====================================================
        # CANCEL
        # ====================================================

        if intent == Intent.CANCEL:

            print("Cancelled.")

            state = "LISTENING"

            continue

        # ====================================================
        # GENERAL
        # ====================================================

        elif intent == Intent.GENERAL:

            print("\nMarcus is thinking...\n")

            if DEBUG_SPOKEN: speaker.speak(DEBUG_GENERAL_CALLED)
            print("\nStreaming response...\n")
            for chunk in general.stream(text):
                print(chunk, end="", flush=True)
                speech.push_text(chunk)
            speech.finish_response()
            print()
            state = "LISTENING"
            continue

        # ====================================================
        # READ
        # ====================================================

        elif intent == Intent.READ:

            print("\nReading image...\n")

            if DEBUG_SPOKEN: speaker.speak(DEBUG_READ_CALLED)
            response = reader.execute()

        # ====================================================
        # TRANSLATE
        # ====================================================

        elif intent == Intent.TRANSLATE:

            response = "[Translate module coming next]"

        # ====================================================
        # AROUND ME
        # ====================================================

        elif intent == Intent.AROUND_ME:

            if DEBUG_SPOKEN: speaker.speak(DEBUG_QWEN_CALLED)
            response = around_me()

        print("\n" + "=" * 60)
        print(response.text)
        speech.push_text(response.text)
        speech.finish_response()
        print("=" * 60 + "\n")

        state = "LISTENING"
