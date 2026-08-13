import os
import cv2
from PIL import Image

from google import genai
from google.genai import types

from response.response import SkillResponse, Source
from config import GEMINI_API_KEY, GEMINI_ENABLED, GEMINI_READ_MODEL


class ReadSkill:

    def __init__(self, camera):

        self.camera = camera

        self.client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_ENABLED else None

        self.fallback_image = "test_images/read.jpg"

    def execute(self):

        if not GEMINI_ENABLED:
            return SkillResponse(False, "Gemini image reading is disabled.", Source.GEMINI)

        using_fallback = False

        frame = self.camera.get_frame()

        if frame is None:

            using_fallback = True

            print("⚠ Camera unavailable. Using fallback image.")

            image = Image.open(self.fallback_image)

        else:

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            image = Image.fromarray(frame)

        prompt = """
You are Marcus.

Your only job is to read the visible text.

Rules:

-just tell what the entire thing is about 
-like this is a page it contains this 
-give something small on that topic 

No readable text found.

Do not describe objects.
Do not describe the room.
Only return the text.
"""

        try:

            response = self.client.models.generate_content(
                model=GEMINI_READ_MODEL,
                contents=[
                    image,
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0,
                ),
            )

            return SkillResponse(

                success=True,

                text=response.text,

                source=Source.FALLBACK if using_fallback else Source.CAMERA

            )

        except Exception as e:

            print(e)

            return SkillResponse(

                success=False,

                text="I couldn't read the image.",

                source=Source.GEMINI

            )
