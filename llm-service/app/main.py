from __future__ import annotations

import os
import socket
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import pipeline

APP_TITLE = "LLM Service (CPU)"
MODEL_ID = os.getenv("LLM_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_PROMPT_CHARS = 8000
DEFAULT_MAX_TOKENS = 200
DEFAULT_TEMPERATURE = 0.7

# --- GlitchTip (Sentry-kompat): Errors + Traces -----------------------------
# Nur aktiv, wenn SENTRY_DSN gesetzt ist (siehe .env.example / docker-compose).
# sentry-sdk[fastapi] ist im Dockerfile als eigener Layer installiert; die
# Version wird dort festgezurrt, damit Optionen wie send_default_pii existieren
# (im sentiment-service fuehrt eine alte SDK-Version sonst zum Crash).
try:
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
except ImportError:  # pragma: no cover - nur wenn Layer fehlt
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
    sentry_sdk.set_tag("service", "llm-service")
    if os.getenv("SENTRY_SEND_TEST_EVENT"):
        sentry_sdk.capture_message("llm-service: GlitchTip test event")

app = FastAPI(title=APP_TITLE)

# Laedt das Modell einmal beim Start. device=-1 => CPU.
clf = pipeline("text-generation", model=MODEL_ID, device=-1)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    system: str | None = Field(default=None, max_length=MAX_PROMPT_CHARS)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=2048)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    text: str
    model: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "llm",
        "model": MODEL_ID,
        "hostname": socket.gethostname(),
        "datetime": datetime.utcnow().isoformat(),
    }


@app.post("/v1/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    try:
        messages: list[dict[str, str]] = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": req.prompt})

        gen_kwargs: dict = {"max_new_tokens": req.max_tokens}
        if req.temperature > 0:
            gen_kwargs["temperature"] = req.temperature
            gen_kwargs["do_sample"] = True
        else:
            gen_kwargs["do_sample"] = False

        out = clf(messages, **gen_kwargs)

        # pipeline("text-generation") mit Message-Input liefert
        # [{"generated_text": [ {role, content}, ..., {role: assistant, content} ]}]
        generated = out[0]["generated_text"]
        if isinstance(generated, list):  # Nachrichten-Format: letzte Antwort nehmen
            text = str(generated[-1].get("content", "")).strip()
        else:  # Fallback: roher String
            text = str(generated).strip()

        if not text:
            raise RuntimeError("Empty generation")

        return GenerateResponse(text=text, model=MODEL_ID)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")
