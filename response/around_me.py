from response.response import SkillResponse, Source
from config import QWEN_ENABLED

LATEST_QWEN_RESPONSE = """
You are in a bedroom.
A bed is on your right.
A wardrobe is in front of you.
The walking path is clear.
"""


def execute():
    if not QWEN_ENABLED:
        return SkillResponse(False, "Qwen is disabled.", Source.QWEN)
    return SkillResponse(False, "Qwen around-me integration is not configured yet.", Source.QWEN)

    #if QWEN_ENABLED:
        #return get_latest_qwen_response()

    #return LATEST_QWEN_RESPONSE
