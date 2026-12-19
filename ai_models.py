
import io
import json
import numpy as np
import onnxruntime as ort

from PIL import Image, ImageOps
from functools import lru_cache
from huggingface_hub import hf_hub_download

RICE_REPO = "Raiyan465/kom-bish-rice-leaf"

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

# Official model-card calibration settings
TEMPERATURE = 0.6396
CONFIDENCE_THRESHOLD = 0.91
MARGIN_THRESHOLD = 0.20
BLAST_THRESHOLD = 0.999
BLB_THRESHOLD = 0.955

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


def prepare_image(data):
    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image).convert("RGB")

    width, height = image.size

    scale = 256 / min(width, height)

    image = image.resize(
        (
            round(width * scale),
            round(height * scale)
        ),
        Image.Resampling.BICUBIC
    )

    width, height = image.size

    left = (width - 224) // 2
    top = (height - 224) // 2

    return image.crop(
        (left, top, left + 224, top + 224)
    )


def preprocess_rice(data):
    image = prepare_image(data)

    pixels = np.asarray(
        image,
        dtype=np.float32
    )

    pixels = pixels / 255.0
    pixels = (pixels - MEAN) / STD

    # NHWC to NCHW
    pixels = np.transpose(
        pixels,
        (2, 0, 1)
    )

    return np.expand_dims(pixels, axis=0)


def softmax(values):
    values = np.asarray(values, dtype=np.float64)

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

    with open(labels_path, encoding="utf-8") as f:
        config = json.load(f)

    classes = config.get("classes")

    if not isinstance(classes, list) or len(classes) != 4:
        raise RuntimeError(
            "Rice model labels are missing or invalid."
        )

    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )

    inputs = session.get_inputs()
    outputs = session.get_outputs()

    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(
            "Unexpected ONNX model input/output count."
        )

    input_name = inputs[0].name
    output_name = outputs[0].name

    if input_name != "input" or output_name != "logits":
        raise RuntimeError(
            "ONNX tensor names do not match model documentation."
        )

    return session, classes, input_name, output_name


def predict_rice(data):

    session, classes, input_name, output_name = (
        load_rice_model()
    )

    pixels = preprocess_rice(data)

    output = session.run(
        [output_name],
        {input_name: pixels}
    )[0]

    logits = np.asarray(output).reshape(-1)

    if len(logits) != len(classes):
        raise RuntimeError(
            "Model output does not match class labels."
        )

    probabilities = softmax(
        logits / TEMPERATURE
    )

    order = np.argsort(probabilities)[::-1]

    first = int(order[0])
    second = int(order[1])

    label = str(classes[first])

    confidence = float(probabilities[first])

    margin = confidence - float(probabilities[second])

    accepted = (
        confidence >= CONFIDENCE_THRESHOLD
        and margin >= MARGIN_THRESHOLD
    )

    if label == "blast":
        accepted = accepted and (
            confidence >= BLAST_THRESHOLD
        )

    if label == "bacterial_leaf_blight":
        accepted = accepted and (
            confidence >= BLB_THRESHOLD
        )

    if label == "other":
        accepted = False

    return {
        "model": "Kom Bish Rice Classifier",
        "crop": "paddy",
        "prediction": label if accepted else None,
        "top_class": label,
        "confidence": round(confidence * 100, 2),
        "margin": round(margin * 100, 2),
        "status": (
            "prediction"
            if accepted
            else "refer_to_expert"
        ),
        "message": (
            "Expert confirmation required."
            if accepted
            else "Uncertain result. Consult an agriculture expert."
        )
    }


def predict_crop(data, crop):

    crop = crop.lower().strip()

    if crop not in SUPPORTED_CROPS:
        raise ValueError("Unsupported crop")

    if crop == "paddy":
        return predict_rice(data)

    return {
        "model": None,
        "crop": crop,
        "prediction": None,
        "status": "unsupported_crop",
        "message": (
            "A verified disease model is not connected "
            "for this crop yet."
        )
    }
    
    
