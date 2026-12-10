from __future__ import annotations

import os
import io
import socket
import logging
import json
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field
from PIL import Image
from transformers import pipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

APP_TITLE = "Food Recognition Service"
# Default zero-shot classification model (e.g. CLIP)
MODEL_ID = os.getenv("FOOD_MODEL_ID", "openai/clip-vit-base-patch32")

# Controlled list of food components for GoutWatcher
CONTROLLED_LABELS = [
    "pasta", "rice", "potatoes", "meat", "chicken", "fish", "beef", "pork",
    "beans", "lentils", "vegetables", "salad", "sauce", "bread", "egg",
    "cheese", "fruit", "peas", "ham", "bacon", "sausage", "tofu", "mushrooms",
    "shrimp", "noodles", "corn", "broccoli", "carrot", "tomato", "spinach"
]

# --- GlitchTip (Sentry-kompat): Errors + Traces -----------------------------
# Nur aktiv, wenn SENTRY_DSN gesetzt ist (siehe .env.example / docker-compose).
# Ohne DSN bzw. ohne installiertes sentry-sdk verhält sich der Service wie bisher.
try:
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
except ImportError:
    sentry_sdk = None  # type: ignore[assignment]

if sentry_sdk is not None and (_sentry_dsn := os.getenv("SENTRY_DSN")):
    sentry_sdk.init(
        dsn=_sentry_dsn,
        environment=os.getenv("SENTRY_ENVIRONMENT", "dev"),
        release=os.getenv("SENTRY_RELEASE"),
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.1")),
        integrations=[FastApiIntegration()],
        send_default_pii=False,
    )
    sentry_sdk.set_tag("service", "food-recognition-service")
    if os.getenv("SENTRY_SEND_TEST_EVENT"):
        sentry_sdk.capture_message("food-recognition-service: GlitchTip test event")

app = FastAPI(title=APP_TITLE)

# Load zero-shot classification model once at startup. device=-1 => CPU
logger.info("Loading food recognition zero-shot model: %s", MODEL_ID)
try:
    classifier = pipeline("zero-shot-image-classification", model=MODEL_ID, device=-1)
except Exception as e:
    logger.error("Failed to load classifier model: %s", str(e))
    classifier = None

class FoodItem(BaseModel):
    label: str
    confidence: float

class FoodRecognitionMetadata(BaseModel):
    label_set_used: List[str]
    number_of_labels: int
    threshold: float

class FoodRecognitionResponse(BaseModel):
    detected_items: List[FoodItem]
    metadata: FoodRecognitionMetadata
    confirmation_required: bool = False
    hostname: str = Field(default_factory=socket.gethostname)
    datetime: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "food-recognition",
        "model": MODEL_ID,
        "controlled_labels_count": len(CONTROLLED_LABELS),
        "hostname": socket.gethostname(),
        "datetime": datetime.utcnow().isoformat()
    }

@app.post("/v1/detect", response_model=FoodRecognitionResponse)
async def detect_food(
    file: UploadFile = File(...),
    labels: Optional[str] = Form(None, description="JSON list of labels to use for detection")
):
    logger.info("Food detection request received for file: %s", file.filename)
    
    # Parse custom labels if provided
    active_labels = CONTROLLED_LABELS
    if labels:
        try:
            custom_labels = json.loads(labels)
            if isinstance(custom_labels, list) and all(isinstance(l, str) for l in custom_labels):
                active_labels = custom_labels
                logger.info("Using custom label set with %d items", len(active_labels))
            else:
                raise ValueError("Labels must be a list of strings")
        except Exception as e:
            logger.warning("Failed to parse custom labels, falling back to default: %s", str(e))

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    if not classifier:
        raise HTTPException(status_code=503, detail="Classification model not available")
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Zero-shot classification against active labels
        results = classifier(image, candidate_labels=active_labels)
        
        # results is a list of dicts: {"score": 0.99, "label": "pasta"}
        # Filter items with a reasonable confidence threshold
        detection_threshold = 0.05
        detected_items = [
            FoodItem(label=res["label"], confidence=round(float(res["score"]), 3))
            for res in results if res["score"] > detection_threshold
        ]
        
        # Sort by confidence
        detected_items.sort(key=lambda x: x.confidence, reverse=True)
        
        # Limit to items above a slightly higher threshold for final output
        final_threshold = 0.1
        final_items = [item for item in detected_items if item.confidence > final_threshold]
        if not final_items and detected_items:
             final_items = [detected_items[0]]

        # Determine if confirmation is required (e.g., if no very high confidence items)
        confirmation_required = True
        if final_items:
            max_confidence = max(item.confidence for item in final_items)
            if max_confidence > 0.8:
                confirmation_required = False
        
        # Final fallback
        if not final_items:
            final_items = [FoodItem(label="unknown food", confidence=0.0)]
            confirmation_required = True

        return FoodRecognitionResponse(
            detected_items=final_items,
            metadata=FoodRecognitionMetadata(
                label_set_used=active_labels,
                number_of_labels=len(active_labels),
                threshold=final_threshold
            ),
            confirmation_required=confirmation_required
        )
        
    except Exception as e:
        logger.error("Food detection failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")
