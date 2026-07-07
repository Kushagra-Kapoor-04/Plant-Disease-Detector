import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import List

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model import build_model, get_device
from src.predict import predict_image

app = FastAPI(
    title="Plant Disease Detector",
    description="Identifies plant diseases from leaf images using ResNet18",
    version="1.0.0",
)

device = get_device()
MODELS_DIR = Path("models")
CLASSES_FILE = MODELS_DIR / "classes.json"

try:
    with open(CLASSES_FILE, encoding="utf-8") as file_handle:
        classes = json.load(file_handle)
    model = build_model(num_classes=len(classes), freeze_layers=False, pretrained=False)
    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pth", map_location=device))
    model = model.to(device)
    model.eval()
    print(f"Model loaded. {len(classes)} classes.")
except FileNotFoundError:
    model = None
    classes = None
    print("Warning: Run python main.py first to train the model.")


class Prediction(BaseModel):
    class_name: str
    probability: float


class PredictionResponse(BaseModel):
    top_predictions: List[Prediction]
    is_diseased: bool
    crop_type: str


@app.get("/")
def root():
    return {
        "status": "running",
        "model": "ResNet18 Plant Disease Detector",
        "classes": len(classes) if classes else 0,
        "usage": "POST /predict with image file",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run python main.py first.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    tmp_file = NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = tmp_file.name
    tmp_file.close()

    try:
        with open(tmp_path, "wb") as temp_handle:
            shutil.copyfileobj(file.file, temp_handle)

        results = predict_image(model, tmp_path, classes, device)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    top_class = results[0]["class"]
    crop_type = top_class.split("___")[0].replace("_", " ")
    is_diseased = "healthy" not in top_class.lower()

    return PredictionResponse(
        top_predictions=[
            Prediction(class_name=item["class"], probability=item["probability"])
            for item in results
        ],
        is_diseased=is_diseased,
        crop_type=crop_type,
    )
