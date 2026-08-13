from enum import Enum


class Intent(Enum):

    AROUND_ME = "around_me"

    READ = "read"

    TRANSLATE = "translate"

    CANCEL = "cancel"

    GENERAL = "general"


class IntentRouter:

    def __init__(self):

        self.around_keywords = [
            "around me",
            "look around",
            "surroundings",
            "what do you see",
            "where am i",
        ]

        self.read_keywords = [
            "read",
            "read this",
            "what is written",
            "what's written",
        ]

        self.translate_keywords = [
            "translate",
            "translate this",
        ]

        self.cancel_keywords = [
            "forget that",
            "never mind",
            "cancel",
            "stop",
        ]

    def route(self, text):

        query = text.lower()

        for keyword in self.around_keywords:

            if keyword in query:

                return Intent.AROUND_ME

        for keyword in self.read_keywords:

            if keyword in query:

                return Intent.READ

        for keyword in self.translate_keywords:

            if keyword in query:

                return Intent.TRANSLATE

        for keyword in self.cancel_keywords:

            if keyword in query:

                return Intent.CANCEL

        return Intent.GENERAL