GEMINI_ENABLED = False

TEST_IMAGE = "test_images/translate.jpg"


def execute():

    if GEMINI_ENABLED:

        return translate_camera_frame()

    return translate_test_image(TEST_IMAGE)