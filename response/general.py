from google import genai
from google.genai import types
from response.response import SkillResponse, Source
from config import GEMINI_API_KEY, GEMINI_ENABLED, GEMINI_GENERAL_MODEL


class GeneralAssistant:

    def __init__(self):

        if GEMINI_ENABLED and not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY environment variable not found."
            )

        self.client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_ENABLED else None

    def execute(self, query):

        if not GEMINI_ENABLED:
            return SkillResponse(False, "Gemini is disabled.", Source.GEMINI)

        try:

            response = self.client.models.generate_content(
                model=GEMINI_GENERAL_MODEL,
                contents=query,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are Marcus, a smart wearable assistant for visually impaired users. "
                        "Answer naturally. Keep responses under 3 sentences unless the user asks for more."
                    ),
                    temperature=0.4,
                ),
            )

            return SkillResponse(
            success=True,
            text=response.text,
            source=Source.GEMINI,
            )

        except Exception as e:

            print(e)

            return SkillResponse(False, "I'm having trouble reaching Gemini right now.", Source.GEMINI)

    def stream(self, query):
        """Yield Gemini text chunks as they arrive from the network."""
        if not GEMINI_ENABLED:
            yield "Gemini is disabled."
            return
        try:
            response = self.client.models.generate_content_stream(
                model=GEMINI_GENERAL_MODEL,
                contents=query,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are Marcus, a smart wearable assistant for visually impaired users. "
                        "Answer naturally. Keep responses under 3 sentences unless the user asks for more."
                    ),
                    temperature=0.4,
                ),
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            print(e)
            yield "I'm having trouble reaching Gemini right now."
