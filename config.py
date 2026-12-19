
import os

PROJECT_NAME = "SMART FARMER 360"

API_VERSION = "1.0.0"

MAX_IMAGE_SIZE = 10 * 1024 * 1024

SUPPORTED_IMAGE_TYPES = [
    "image/jpeg",
    "image/png",
    "image/webp"
]

SUPPORTED_CROPS = [
    "paddy",
    "black_gram",
    "tomato",
    "brinjal",
    "snake_gourd",
    "bottle_gourd",
    "okra",
    "groundnut"
]

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "models/crop_disease_model.keras"
)

DEFAULT_LANGUAGE = "ta"

AI_MODEL_LOADED = False
