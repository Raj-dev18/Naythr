from openwakeword.model import Model


class WakeWordDetector:

    def __init__(self):

        print("Loading wake word model...")

        self.model = Model(
    inference_framework="onnx"
    )

        self.threshold = 0.5

        self.cooldown = 0

        print("Wake word ready!")

    def detect(self, chunk):

        chunk = chunk.flatten()

        prediction = self.model.predict(chunk)

        score = prediction["hey_mycroft"]

        if score > 0.1:
            print(f"\rWake Score: {score:.3f}", end="")

        # still cooling down
        if self.cooldown > 0:
            self.cooldown -= 1
            return False

        if score >= self.threshold:

            self.cooldown = 40

            return True

        return False