
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

app = FastAPI(
    title="SMART FARMER 360 AI",
    description="AI Crop Disease Detection API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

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

CROP_NAMES = {
    "paddy": "நெல்",
    "black_gram": "உளுந்து",
    "tomato": "தக்காளி",
    "brinjal": "கத்திரிக்காய்",
    "snake_gourd": "புடலங்காய்",
    "bottle_gourd": "சுரைக்காய்",
    "okra": "வெண்டைக்காய்",
    "groundnut": "வேர்க்கடலை"
}


@app.get("/")
def home():
    return {
        "project": "SMART FARMER 360",
        "status": "Backend running",
        "api_version": "2.0.0",
        "ai_status": "Awaiting model verification",
        "supported_crops": SUPPORTED_CROPS,
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


async def read_valid_image(file):
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Upload JPG, PNG or WEBP image only."
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Image file is empty."
        )

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB."
        )

    try:
        image = Image.open(io.BytesIO(content))
        image.verify()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    return content


@app.post("/validate-image")
async def validate_image(file: UploadFile = File(...)):
    content = await read_valid_image(file)

    return {
        "valid": True,
        "message": "Image uploaded successfully.",
        "size_bytes": len(content),
        "next_step": "Use POST /predict for model testing."
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    crop: str = Form(...),
    language: str = Form("ta")
):
    crop = crop.lower().strip()
    language = language.lower().strip()

    if crop not in SUPPORTED_CROPS:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unsupported crop.",
                "supported_crops": SUPPORTED_CROPS
            }
        )

    if language not in ["ta", "en"]:
        language = "ta"

    content = await read_valid_image(file)

    try:
        from ai_models import predict_crop

        result = predict_crop(content, crop)

        if result.get("status") == "unsupported_crop":
            return {
                "success": False,
                "crop": crop,
                "crop_tamil": CROP_NAMES[crop],
                "status": "unsupported_crop",
                "message": (
                    "இந்த பயிருக்கான சரிபார்க்கப்பட்ட AI model "
                    "இன்னும் இணைக்கப்படவில்லை."
                    if language == "ta"
                    else "No verified AI model is available for this crop yet."
                )
            }

        if result.get("status") == "refer_to_expert":
            return {
                "success": False,
                "crop": crop,
                "crop_tamil": CROP_NAMES[crop],
                "status": "refer_to_expert",
                "message": (
                    "நோயை உறுதியாகக் கண்டறிய முடியவில்லை. "
                    "வேளாண்மை நிபுணரை அணுகவும்."
                    if language == "ta"
                    else "Unable to identify the disease reliably. Consult an agriculture expert."
                ),
                "model_result": result
            }

        return {
            "success": True,
            "crop": crop,
            "crop_tamil": CROP_NAMES[crop],
            "language": language,
            "status": result.get("status"),
            "prediction": result.get("prediction"),
            "confidence": result.get("confidence"),
            "model": result.get("model"),
            "message": (
                "AI மாதிரி வழங்கிய முடிவு. "
                "வேளாண்மை நிபுணரிடம் உறுதிப்படுத்தவும்."
                if language == "ta"
                else "AI model result. Please confirm with an agriculture expert."
            )
        }

    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=f"AI dependencies unavailable: {str(e)}"
        )

    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "AI model could not complete prediction.",
                "error": str(e)
            }
        )
        
