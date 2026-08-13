import queue

import numpy as np
import sounddevice as sd


class AudioStream:

    def __init__(
        self,
        sample_rate=16000,
        channels=1,
        chunk_size=1280,
    ):

        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size

        self.queue = queue.Queue()

        self.stream = None

    def _callback(self, indata, frames, time, status):

        if status:
            print(status)

        self.queue.put(indata.copy())

    def start(self):

        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=np.int16,
            blocksize=self.chunk_size,
            callback=self._callback,
        )

        self.stream.start()

        print("🎤 Audio Stream Started")

    def stop(self):

        if self.stream is not None:

            self.stream.stop()
            self.stream.close()

    def get_chunk(self):

        return self.queue.get()