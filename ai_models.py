
import io
import json
import numpy as np
import onnxruntime as ort

from PIL import Image, ImageOps
from functools import lru_cache
from huggingface_hub import hf_hub_download

RICE_REPO = "Raiyan465/kom-bish-rice-leaf"
PLANT_REPO = "KumarjitC/plantulus-doctor"

CROP_ALIASES = {
    "paddy": ["rice", "paddy"],
    "black_gram": ["black gram", "urad"],
    "tomato": ["tomato"],
    "brinjal": ["brinjal", "eggplant"],
    "snake_gourd": ["snake gourd"],
    "bottle_gourd": ["bottle gourd"],
    "okra": ["okra", "lady's finger"],
    "groundnut": ["groundnut", "peanut"]
}


def prepare_image(data):
    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image).convert("RGB")

    width, height = image.size
    scale = 256 / min(width, height)

    image = image.resize((
        round(width * scale),
        round(height * scale)
    ), Image.Resampling.BICUBIC)

    width, height = image.size
    left = (width - 256) // 2
    top = (height - 256) // 2

    image = image.crop((
        left, top, left + 256, top + 256
    ))

    return image


def crop_center(image, size=224):
    width, height = image.size
    left = (width - size) // 2
    top = (height - size) // 2

    return image.crop((
        left, top, left + size, top + size
    ))


def softmax(values):
    values = values - np.max(values)
    exp = np.exp(values)
    return exp / np.sum(exp)


@lru_cache(maxsize=1)
def load_rice():
    model_path = hf_hub_download(
        RICE_REPO, "model.onnx"
    )

    labels_path = hf_hub_download(
        RICE_REPO, "labels.json"
    )

    with open(labels_path, encoding="utf-8") as f:
        config = json.load(f)

    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )

    return session, config


def predict_rice(data):
    session, config = load_rice()

    image = crop_center(prepare_image(data))

    pixels = np.asarray(
        image, dtype=np.float32
    ) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    pixels = (pixels - mean) / std
    pixels = np.transpose(pixels, (2, 0, 1))
    pixels = np.expand_dims(pixels, axis=0)

    output = session.run(
        ["logits"],
        {"input": pixels}
    )[0][0]

    probabilities = softmax(
        output / config["temperature"]
    )

    order = np.argsort(probabilities)[::-1]

    first = int(order[0])
    second = int(order[1])

    confidence = float(probabilities[first])
    margin = confidence - float(probabilities[second])

    label = config["classes"][first]

    accepted = (
        confidence >= config["threshold"]
        and margin >= config["margin"]
    )

    if label == "blast":
        accepted = accepted and (
            confidence >= config["blast_threshold"]
        )

    if label == "bacterial_leaf_blight":
        accepted = accepted and (
            confidence >= config["blb_threshold"]
        )

    if label == "other":
        accepted = False

    return {
        "model": "Kom Bish Rice Classifier",
        "crop": "paddy",
        "prediction": label if accepted else None,
        "confidence": round(confidence * 100, 2),
        "status": "prediction" if accepted else "refer_to_expert"
    }


@lru_cache(maxsize=1)
def load_general():
    from ai_edge_litert.interpreter import Interpreter

    model_path = hf_hub_download(
        PLANT_REPO,
        "plantulus_doctor_fp16.tflite"
    )

    classes_path = hf_hub_download(
        PLANT_REPO,
        "classes.json"
    )

    info_path = hf_hub_download(
        PLANT_REPO,
        "class_info.json"
    )

    with open(classes_path, encoding="utf-8") as f:
        classes = json.load(f)

    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)

    interpreter = Interpreter(
        model_path=model_path
    )

    interpreter.allocate_tensors()

    return interpreter, classes, info


def predict_general(data, crop):
    interpreter, classes, info = load_general()

    aliases = CROP_ALIASES[crop]

    image = crop_center(
        prepare_image(data), 256
    )

    image = crop_center(image, 224)

    pixels = np.asarray(
        image, dtype=np.float32
    )

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(
        input_details[0]["index"],
        np.expand_dims(pixels, axis=0)
    )

    interpreter.invoke()

    output = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    if len(output) != len(classes):
        raise RuntimeError("Model class mismatch")

    supported = []

    for i, label in enumerate(classes):
        details = (
            info[i] if isinstance(info, list)
            else info.get(label, {})
        )

        plant = str(
            details.get("plant", "")
        ).lower()

        if any(alias in plant for alias in aliases):
            supported.append(i)

    if not supported:
        return {
            "model": "Plantulus Doctor",
            "crop": crop,
            "prediction": None,
            "status": "unsupported_crop",
            "message": "No verified crop classes in this model."
        }

    best = max(
        supported,
        key=lambda i: float(output[i])
    )

    confidence = float(output[best])

    if confidence < 0.75:
        return {
            "model": "Plantulus Doctor",
            "crop": crop,
            "prediction": None,
            "confidence": round(confidence * 100, 2),
            "status": "refer_to_expert"
        }

    details = (
        info[best] if isinstance(info, list)
        else info.get(classes[best], {})
    )

    return {
        "model": "Plantulus Doctor",
        "crop": crop,
        "prediction": details.get(
            "display_name", classes[best]
        ),
        "confidence": round(confidence * 100, 2),
        "status": "candidate_prediction",
        "message": "Expert confirmation required."
    }


def predict_crop(data, crop):
    crop = crop.lower().strip()

    if crop not in CROP_ALIASES:
        raise ValueError("Unsupported crop")

    if crop == "paddy":
        return predict_rice(data)

    return predict_general(data, crop)
    
