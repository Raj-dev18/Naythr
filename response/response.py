from dataclasses import dataclass
from typing import Optional
from enum import Enum

@dataclass
class SkillResponse:

    success: bool

    text: str

    source: str

    should_speak: bool = True

    interrupt: bool = False

    metadata: Optional[dict] = None

  


class Source(Enum):

    GEMINI = "gemini"

    QWEN = "qwen"

    CAMERA = "camera"

    FALLBACK = "fallback"

    USER = "user"

    SYSTEM = "system"