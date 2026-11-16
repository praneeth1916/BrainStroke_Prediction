# import json
# import os
# from io import BytesIO

# import numpy as np
# from PIL import Image


# BASE_DIR = os.path.dirname(__file__)

# MODELS_DIR = os.path.abspath(
#     os.path.join(BASE_DIR, "../models")
# )

# CONFIG_PATH = os.path.join(
#     MODELS_DIR,
#     "deployment_config.json"
# )


# with open(
#     CONFIG_PATH,
#     "r",
#     encoding="utf-8"
# ) as config_file:

#     config = json.load(config_file)


# IMAGE_SIZE = tuple(
#     config["image_size"]
# )


# def process_image(
#     image_bytes: bytes
# ) -> np.ndarray:

#     try:

#         # ----------------------------------------------------
#         # 1. Decode image using PIL
#         # ----------------------------------------------------

#         image = Image.open(
#             BytesIO(image_bytes)
#         )

#         # ----------------------------------------------------
#         # 2. Convert to RGB
#         # ----------------------------------------------------

#         image = image.convert(
#             "RGB"
#         )

#         # ----------------------------------------------------
#         # 3. Resize exactly like the Colab pipeline
#         #
#         # Colab:
#         #
#         # image.load_img(
#         #     image_name,
#         #     target_size=(300, 300),
#         #     color_mode="rgb"
#         # )
#         #
#         # Keras load_img defaults to nearest interpolation.
#         # ----------------------------------------------------

#         image = image.resize(
#             IMAGE_SIZE,
#             Image.Resampling.NEAREST
#         )

#         # ----------------------------------------------------
#         # 4. Convert to NumPy
#         #
#         # IMPORTANT:
#         # Do NOT divide by 255.
#         #
#         # Colab sends pixel values in the range 0-255.
#         # ----------------------------------------------------

#         img_array = np.asarray(
#             image,
#             dtype=np.float32
#         )

#         # ----------------------------------------------------
#         # 5. Add batch dimension
#         # ----------------------------------------------------

#         img_array = np.expand_dims(
#             img_array,
#             axis=0
#         )

#         return img_array

#     except Exception as error:

#         raise ValueError(
#             "Invalid image file or format"
#         ) from error



import json
import os
from io import BytesIO

import numpy as np
from PIL import Image


BASE_DIR = os.path.dirname(__file__)

MODELS_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "../models")
)

CONFIG_PATH = os.path.join(
    MODELS_DIR,
    "deployment_config.json"
)

with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
    config = json.load(config_file)

IMAGE_SIZE = tuple(config["image_size"])
RESIZE_METHOD = getattr(
    Image.Resampling,
    config["resize_method"].upper(),
)


def process_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(
        BytesIO(image_bytes)
    )
    image = image.convert("RGB")
    image = image.resize(
        IMAGE_SIZE,
        RESIZE_METHOD,
    )

    img_array = np.asarray(
        image,
        dtype=np.float32
    )

    img_array = np.expand_dims(
        img_array,
        axis=0,
    )

    return img_array