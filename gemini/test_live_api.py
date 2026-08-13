import os
import asyncio
from google import genai
from google.genai import types
from config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

async def test_live():
    print("Connecting to live API...")
    async with client.aio.live.connect(
        model="gemini-2.5-flash-native-audio-preview-12-2025",
        config=types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction="""
            You are a translation assistant.
            Translate the user's speech into Hindi.
            Output only the translated speech.
            Do not explain anything.
            Do not answer the user.
            """
        ),
    ) as session:
        print("Connected! Sending audio...")
        with open("command.wav", "rb") as f:
            audio_bytes = f.read()
            
        await session.send(
            input=types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
            end_of_turn=True
        )
        
        print("Receiving...")
        audio_data = bytearray()
        async for response in session.receive():
            server_content = response.server_content
            if server_content and server_content.model_turn:
                for part in server_content.model_turn.parts:
                    if part.inline_data and part.inline_data.data:
                        audio_data.extend(part.inline_data.data)
            if server_content and server_content.turn_complete:
                print("Turn complete!")
                break
        print(f"Received {len(audio_data)} bytes of audio.")

if __name__ == "__main__":
    asyncio.run(test_live())
