import os
from google import genai
from google.genai import types
from config import GEMINI_API_KEY

def test_api(model_name):
    client = genai.Client(api_key=GEMINI_API_KEY)
    print(f"Testing model: {model_name}")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=["Translate 'Hello world' to Spanish and speak it."],
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"]
            )
        )
        audio_found = False
        for part in response.candidates[0].content.parts:
            if part.inline_data and part.inline_data.mime_type.startswith("audio/"):
                audio_found = True
                print(f"✅ Success! Audio returned. Length: {len(part.inline_data.data)} bytes")
                break
        if not audio_found:
            print(f"⚠️ Success, but no audio inline_data found.")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_api("gemini-2.0-flash")
    test_api("gemini-2.5-flash")
    test_api("gemini-2.0-flash-exp")
    test_api("gemini-3.5-live-translate-preview")
