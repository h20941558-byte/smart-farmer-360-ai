
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

app = FastAPI(
    title="SMART FARMER 360 AI",
    description="Crop Disease Detection API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

SUPPORTED_CROPS = [
    "Paddy",
    "Black Gram",
    "Tomato",
    "Brinjal",
    "Snake Gourd",
    "Bottle Gourd",
    "Okra",
    "Groundnut"
]

@app.get("/")
def home():
    return {
        "project": "SMART FARMER 360",
        "status": "Backend running",
        "ai_status": "Model not connected yet",
        "supported_crops": SUPPORTED_CROPS
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/validate-image")
async def validate_image(file: UploadFile = File(...)):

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

    return {
        "valid": True,
        "message": "Image uploaded successfully.",
        "ai_status": "Model not connected yet",
        "next_step": "Connect trained crop disease model"
    }
  
