"""Runtime configuration loaded from environment variables and .env."""
import os
from pathlib import Path


def _load_dotenv():
    env_file = Path(__file__).with_name(".env")
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv()


def env_bool(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


GEMINI_ENABLED = env_bool("GEMINI_ENABLED", True)
QWEN_ENABLED = env_bool("QWEN_ENABLED", False)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_GENERAL_MODEL = os.getenv("GEMINI_GENERAL_MODEL", "gemini-2.5-flash")
GEMINI_READ_MODEL = os.getenv("GEMINI_READ_MODEL", GEMINI_GENERAL_MODEL)
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen-vl-max")

# Spoken messages are useful on a device where terminal output is inconvenient.
DEBUG_SPOKEN = env_bool("DEBUG_SPOKEN", False)
DEBUG_GENERAL_CALLED = os.getenv("DEBUG_GENERAL_CALLED", "General function called")
DEBUG_READ_CALLED = os.getenv("DEBUG_READ_CALLED", "Read function called")
DEBUG_QWEN_CALLED = os.getenv("DEBUG_QWEN_CALLED", "Qwen function called")
