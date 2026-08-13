import cv2
import threading
import time


class IPCamera:

    def __init__(self, url):

        self.url = url

        self.cap = None

        self.thread = None

        self.running = False

        self.latest_frame = None

        self.lock = threading.Lock()

    def start(self):

        self.cap = cv2.VideoCapture(self.url)

        if not self.cap.isOpened():

            print("❌ Could not connect to IP Camera.")

            return False

        self.running = True

        self.thread = threading.Thread(
            target=self._update,
            daemon=True,
        )

        self.thread.start()

        print("📷 IP Camera Started")

        return True

    def _update(self):

        while self.running:

            success, frame = self.cap.read()

            if success:

                with self.lock:

                    self.latest_frame = frame.copy()

            else:

                time.sleep(0.1)

    def get_frame(self):

        with self.lock:

            if self.latest_frame is None:

                return None

            return self.latest_frame.copy()

    def stop(self):

        self.running = False

        if self.cap is not None:

            self.cap.release()

def get_jpeg(self, quality=90):

    frame = self.get_frame()

    if frame is None:
        return None

    encode_param = [
        int(cv2.IMWRITE_JPEG_QUALITY),
        quality,
    ]

    success, buffer = cv2.imencode(
        ".jpg",
        frame,
        encode_param,
    )

    if not success:
        return None

    return buffer.tobytes()


def save_frame(self, path):

    frame = self.get_frame()

    if frame is None:
        return False

    cv2.imwrite(path, frame)

    return True