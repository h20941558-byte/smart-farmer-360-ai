
import io
import json
import os
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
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


def load_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def resize_shorter(image, size=256):
    width, height = image.size
    scale = size / min(width, height)

    new_size = (
        round(width * scale),
        round(height * scale)
    )

    return image.resize(new_size, Image.Resampling.BICUBIC)


def center_crop(image, size):
    width, height = image.size

    left = (width - size) // 2
    top = (height - size) // 2

    return image.crop((
        left,
        top,
        left + size,
        top + size
    ))


def softmax(values):
    values = values - np.max(values)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values)


@lru_cache(maxsize=1)
def load_rice_model():
    model_path = hf_hub_download(
        repo_id=RICE_REPO,
        filename="model.onnx"
    )

    labels_path = hf_hub_download(
        repo_id=RICE_REPO,
        filename="labels.json"
    )

    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )

    return session, labels


def predict_rice(image):
    session, config = load_rice_model()

    image = resize_shorter(image, 256)
    image = center_crop(image, 224)

    pixels = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    mean = np.array(config["mean"], dtype=np.float32)
    std = np.array(config["std"], dtype=np.float32)

    pixels = (pixels - mean) / std
    pixels = np.transpose(pixels, (2, 0, 1))
    pixels = np.expand_dims(pixels, axis=0)

    output = session.run(
        [config["onnx_output"]],
        {config["onnx_input"]: pixels}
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
        "status": "prediction" if accepted else "refer_to_expert",
        "message": (
            "Prediction passed model thresholds."
            if accepted else
            "Uncertain result. Consult an agriculture expert."
        )
    }


@lru_cache(maxsize=1)
def load_plant_model():
    model_path = hf_hub_download(
        repo_id=PLANT_REPO,
        filename="plantulus_doctor_fp16.tflite"
    )

    classes_path = hf_hub_download(
        repo_id=PLANT_REPO,
        filename="classes.json"
    )

    info_path = hf_hub_download(
        repo_id=PLANT_REPO,
        filename="class_info.json"
    )

    with open(classes_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    with open(info_path, "r", encoding="utf-8") as f:
        class_info = json.load(f)

    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    return interpreter, classes, class_info


def get_class_details(class_info, label, index):
    if isinstance(class_info, list):
        if index < len(class_info):
            return class_info[index]
        return {}

    if isinstance(class_info, dict):
        return class_info.get(label, {})

    return {}


def predict_general_plant(image, crop):
    interpreter, classes, class_info = load_plant_model()

    aliases = CROP_ALIASES.get(crop, [])

    supported = []

    for index, label in enumerate(classes):
        details = get_class_details(
            class_info,
            label,
            index
        )

        plant = str(details.get("plant", "")).lower()

        if any(alias in plant for alias in aliases):
            supported.append(index)

    if not supported:
        return {
            "model": "Plantulus Doctor",
            "crop": crop,
            "prediction": None,
            "status": "unsupported_crop",
            "message": "This model has no verified classes for this crop."
        }

    image = resize_shorter(image, 256)
    image = center_crop(image, 256)
    image = center_crop(image, 224)

    pixels = np.asarray(
        image,
        dtype=np.float32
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

    probabilities = np.asarray(output).flatten()

    if len(probabilities) != len(classes):
        raise RuntimeError("Model output and class labels mismatch.")

    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index])

    if best_index not in supported or confidence < 0.75:
        return {
            "model": "Plantulus Doctor",
            "crop": crop,
            "prediction": None,
            "confidence": round(confidence * 100, 2),
            "status": "refer_to_expert",
            "message": "Uncertain or unsupported result."
        }

    details = get_class_details(
        class_info,
        classes[best_index],
        best_index
    )

    return {
        "model": "Plantulus Doctor",
        "crop": crop,
        "prediction": details.get(
            "display_name",
            classes[best_index]
        ),
        "confidence": round(confidence * 100, 2),
        "status": "candidate_prediction",
        "message": "Pretrained model result. Expert confirmation required."
    }


def predict_crop(image_bytes, crop):
    crop = crop.lower().strip()

    if crop not in CROP_ALIASES:
        raise ValueError("Unsupported crop name.")

    image = load_image(image_bytes)

    if crop == "paddy":
        return predict_rice(image)

    return predict_general_plant(image, crop)
  
