"""Concurrent sentence-to-speech pipeline.

LLM text is fed into ``push_text`` as soon as chunks arrive. The parser only
queues complete sentences; TTS and playback never run on the LLM thread.
"""
import queue
import re
import threading


_STOP = object()


class SentenceParser:
    _boundary = re.compile(r"(?<=[.!?])(?:[\"'”)]*)\s+")

    def __init__(self, on_sentence):
        self._buffer = ""
        self._on_sentence = on_sentence

    def push(self, text):
        self._buffer += text or ""
        parts = self._boundary.split(self._buffer)
        self._buffer = parts.pop()
        for sentence in parts:
            sentence = sentence.strip()
            if sentence:
                self._on_sentence(sentence)

    def flush(self):
        sentence = self._buffer.strip()
        self._buffer = ""
        if sentence:
            self._on_sentence(sentence)


class SpeechPipeline:
    def __init__(self, speaker):
        self.speaker = speaker
        self.sentences = queue.Queue()
        self.audio = queue.Queue()
        self._closed = threading.Event()
        self._parser = SentenceParser(self.sentences.put)
        self._tts_thread = threading.Thread(target=self._tts_worker, name="tts-worker", daemon=True)
        self._playback_thread = threading.Thread(target=self._playback_worker, name="playback-worker", daemon=True)
        self._tts_thread.start()
        self._playback_thread.start()

    def push_text(self, text):
        """Accept an LLM chunk without waiting for TTS or playback."""
        if not self._closed.is_set():
            self._parser.push(text)

    def finish_response(self):
        self._parser.flush()

    def _tts_worker(self):
        while True:
            item = self.sentences.get()
            try:
                if item is _STOP:
                    self.audio.put(_STOP)
                    return
                self.audio.put((item, self.speaker.synthesize(item)))
            finally:
                self.sentences.task_done()

    def _playback_worker(self):
        while True:
            item = self.audio.get()
            try:
                if item is _STOP:
                    return
                _, audio = item
                self.speaker.play_audio(audio)
            finally:
                self.audio.task_done()

    def wait_until_empty(self):
        """Wait for queued speech only; does not hold any worker lock."""
        self.sentences.join()
        self.audio.join()

    def stop(self):
        """Clear queues and stop playback."""
        with self.sentences.mutex:
            self.sentences.queue.clear()
        with self.audio.mutex:
            self.audio.queue.clear()
        self._parser._buffer = ""
        self.speaker.stop_audio()

    def shutdown(self, wait=True):
        if self._closed.is_set():
            return
        self._closed.set()
        self.finish_response()
        self.sentences.put(_STOP)
        if wait:
            self._tts_thread.join()
            self._playback_thread.join()
