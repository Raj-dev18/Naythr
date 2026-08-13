# ==========================
# Wake Word
# ==========================

WAKEWORD = "hey_mycroft"

WAKEWORD_THRESHOLD = 0.5

COOLDOWN_SECONDS = 2.0

# OpenWakeWord requires 1280 samples
WAKEWORD_CHUNK_SIZE = 1280

# ==========================
# Audio
# ==========================

SAMPLE_RATE = 16000

CHANNELS = 1

RECORDER_BLOCK_SIZE = 1024

MAX_RECORD_SECONDS = 8

SILENCE_THRESHOLD = 300

SILENCE_TIMEOUT = 1.2

OUTPUT_FILE = "command.wav"