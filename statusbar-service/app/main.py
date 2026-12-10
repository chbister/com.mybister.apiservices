from __future__ import annotations

import os
import io
import socket
import logging
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image, ImageDraw, ImageFont

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

APP_TITLE = "Status Bar Editing Service"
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
    sentry_sdk.set_tag("service", "statusbar-service")
    if os.getenv("SENTRY_SEND_TEST_EVENT"):
        sentry_sdk.capture_message("statusbar-service: GlitchTip test event")

app = FastAPI(title=APP_TITLE)

class HealthResponse(BaseModel):
    status: str
    service: str
    endpoints: dict[str, str]
    hostname: str = Field(default_factory=socket.gethostname)
    datetime: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

@app.get("/health", response_model=HealthResponse)
def health():
    endpoints = {route.name: route.path for route in app.routes if hasattr(route, "name") and route.name}
    return HealthResponse(
        status="UP", 
        service="statusbar",
        endpoints=endpoints
    )

def draw_status_bar(image: Image.Image, time_str: str, platform: str) -> Image.Image:
    width, height = image.size
    draw = ImageDraw.Draw(image)
    
    # Assume status bar height based on common mobile aspect ratios
    # Usually around 3-5% of the height
    sb_height = int(height * 0.04)
    if platform.lower() == "ios":
         sb_height = int(height * 0.05)
    
    # Simple background clearing (overwriting the status bar area)
    # Ideally, we should sample the background color, but for now, let's assume black or white
    # Or just use the pixel at (0, sb_height + 1) to guess the background color?
    # Better: most screenshots have a solid color or a continuation of the app theme.
    # Let's sample a pixel from the status bar area (e.g., top-left)
    bg_color = image.getpixel((0, 0))
    draw.rectangle([0, 0, width, sb_height], fill=bg_color)
    
    # Determine text color based on background brightness
    if isinstance(bg_color, int):
        brightness = bg_color
    else:
        brightness = sum(bg_color[:3]) / 3
    
    text_color = "white" if brightness < 128 else "black"
    
    try:
        # Try to use a default font
        font_size = int(sb_height * 0.6)
        font = ImageFont.load_default()
        # In a real scenario, we would bundle specific fonts for iOS/Android
    except Exception:
        font = None

    # Draw Time (Left for iOS, Center for some Android, Right for others)
    # Let's follow a common pattern: Left for iOS, Left/Center for Android.
    # We'll use a simple approximation for now.
    
    padding = int(width * 0.05)
    
    if platform.lower() == "ios":
        # Time on the left
        draw.text((padding, sb_height // 4), time_str, fill=text_color, font=font)
        
        # Indicators on the right
        # Battery, WiFi, Cellular
        # Drawing simple shapes to represent indicators
        
        # Battery (outline + fill)
        batt_w, batt_h = int(sb_height * 0.8), int(sb_height * 0.4)
        batt_x, batt_y = width - padding - batt_w, sb_height // 3
        draw.rectangle([batt_x, batt_y, batt_x + batt_w, batt_y + batt_h], outline=text_color, width=1)
        draw.rectangle([batt_x + 2, batt_y + 2, batt_x + batt_w - 2, batt_y + batt_h - 2], fill=text_color) # Full battery
        
        # WiFi (arcs/lines)
        wifi_x, wifi_y = batt_x - int(sb_height * 0.8), sb_height // 3
        draw.arc([wifi_x, wifi_y, wifi_x + batt_h, wifi_y + batt_h], 180, 0, fill=text_color)
        
        # Cellular
        cell_x = wifi_x - int(sb_height * 0.6)
        for i in range(4):
            h = int(batt_h * (i + 1) / 4)
            draw.rectangle([cell_x + i*4, batt_y + batt_h - h, cell_x + i*4 + 2, batt_y + batt_h], fill=text_color)

    else: # Default Android
        # Time on the right or left, let's put it on the left
        draw.text((padding, sb_height // 4), time_str, fill=text_color, font=font)
        
        # Indicators on the right
        batt_w, batt_h = int(sb_height * 0.4), int(sb_height * 0.7)
        batt_x, batt_y = width - padding - batt_w, sb_height // 5
        draw.rectangle([batt_x, batt_y, batt_x + batt_w, batt_y + batt_h], outline=text_color, width=1)
        draw.rectangle([batt_x + 1, batt_y + 1, batt_x + batt_w - 1, batt_y + batt_h - 1], fill=text_color)
        
        wifi_x = batt_x - int(sb_height * 0.8)
        # Simple triangle for wifi
        draw.polygon([(wifi_x, batt_y + batt_h), (wifi_x + batt_h, batt_y + batt_h), (wifi_x + batt_h/2, batt_y)], fill=text_color)
        
        cell_x = wifi_x - int(sb_height * 0.6)
        for i in range(4):
            h = int(batt_h * (i + 1) / 4)
            draw.rectangle([cell_x + i*4, batt_y + batt_h - h, cell_x + i*4 + 2, batt_y + batt_h], fill=text_color)

    return image

@app.post("/v1/statusbar/edit")
async def edit_statusbar(
    image: UploadFile = File(...),
    time: str = Form("09:41"),
    platform: str = Form("ios")
):
    logger.info("Status bar edit request received for file: %s, time: %s, platform: %s", image.filename, time, platform)
    
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        contents = await image.read()
        img = Image.open(io.BytesIO(contents))
        
        # Process image
        modified_img = draw_status_bar(img, time, platform)
        
        # Save to buffer
        img_byte_arr = io.BytesIO()
        # Preserve original format if possible, default to PNG
        fmt = img.format if img.format else 'PNG'
        modified_img.save(img_byte_arr, format=fmt)
        img_byte_arr.seek(0)
        
        return StreamingResponse(img_byte_arr, media_type=f"image/{fmt.lower()}")
        
    except Exception as e:
        logger.error("Status bar editing failed: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
