"""transcript-service: Sprecher-Protokoll aus ASR- und Diarization-Ergebnissen.

Nach zwei Laeufen (POST /v1/asr und POST /v1/diarize) werden die beiden
Download-Endpunkte abgeholt und per build_transcript zum Sprecher-Protokoll
fusioniert (Text + wer-hat-wann-gesprochen).

Antwort-Konvention (wie alle job-basierten Services der Suite):
  * gelungene Antworten tragen die job_id - hier die beiden Quell-IDs
    ``asr_job_id`` und ``diarize_job_id`` (der Service ist synchron und
    speichert keine eigenen Jobs),
  * Fehlerantworten tragen die betreffende job_id im ``detail``
    (zusammen mit ``source`` und ``error``).
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
from datetime import datetime
from typing import Any, Dict, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app.transcript import build_transcript

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

APP_TITLE = "Transcript Service (ASR + Diarization -> Sprecherprotokoll)"

# --- GlitchTip (Sentry-kompat): Errors + Traces -----------------------------
# Nur aktiv, wenn SENTRY_DSN gesetzt ist (siehe docker-compose).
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
    sentry_sdk.set_tag("service", "transcript")

app = FastAPI(title=APP_TITLE)

# Optionaler Service-to-Service-Key: wenn die Download-URLs auf die
# HTTPS-Endpunkte zeigen, laufen die Aufrufe durch Traefik und brauchen den
# ForwardAuth-Key im X-API-Key-Header. Ohne API_KEY (Dev mit internen
# Docker-DNS-Adressen) wird kein Header gesendet (Muster processor-service).
API_KEY = os.getenv("API_KEY")
CLIENT_HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
FETCH_TIMEOUT = float(os.getenv("TRANSCRIPT_FETCH_TIMEOUT", "60"))


class TranscriptRequest(BaseModel):
    # Download-Endpunkte der beiden Quell-Services nach einem Lauf
    asr_download_url: str
    diarize_download_url: str
    # Optional: {"SPEAKER_00": "Anna"} - sonst "Sprecher 1..n" nach Auftreten
    speaker_names: Optional[Dict[str, str]] = None
    # "json" (Struktur) | "text" (nur Protokolltext)
    format: str = "json"


def job_id_from_url(url: str) -> Optional[str]:
    """job_id aus .../download/<job_id> (letztes Pfadsegment) extrahieren."""
    from urllib.parse import urlparse

    path = urlparse(url).path.rstrip("/")
    if not path:
        return None
    segment = path.rsplit("/", 1)[-1]
    return segment or None


def _upstream_detail(resp: httpx.Response) -> str:
    """``detail`` eines Fehlerkommens (str oder {job_id, error}) als Klartext."""
    try:
        detail = resp.json().get("detail")
    except Exception:
        return (resp.text or "")[:300]
    if isinstance(detail, dict):
        return str(detail.get("error") or detail)
    return str(detail)


async def fetch_json(
    client: httpx.AsyncClient, url: str, source: str, job_id: Optional[str]
) -> Dict[str, Any]:
    """Holt ein JSON-Ergebnis vom Download-Endpunkt und mappt dessen Fehler.

    Fehlerantworten tragen die job_id (Antwort-Konvention), ergaenzt um
    ``source`` (asr|diarize) und ``error``.
    """
    try:
        resp = await client.get(url, timeout=FETCH_TIMEOUT)
    except httpx.HTTPError as e:
        logger.error("Fetch failed (%s, %s): %s", source, url, e)
        raise HTTPException(
            status_code=502,
            detail={"job_id": job_id, "source": source, "error": str(e)},
        )

    if resp.status_code == 200:
        try:
            data = resp.json()
        except Exception:
            raise HTTPException(
                status_code=502,
                detail={"job_id": job_id, "source": source, "error": "Antwort ist kein JSON"},
            )
        if not isinstance(data, dict):
            raise HTTPException(
                status_code=502,
                detail={"job_id": job_id, "source": source, "error": "Antwort ist kein JSON-Objekt"},
            )
        return data

    # 404 (Job unbekannt) und 400 (noch nicht fertig) als solche durchreichen
    if resp.status_code in (400, 404):
        raise HTTPException(
            status_code=resp.status_code,
            detail={"job_id": job_id, "source": source, "error": _upstream_detail(resp)},
        )

    raise HTTPException(
        status_code=502,
        detail={
            "job_id": job_id,
            "source": source,
            "error": f"Upstream {resp.status_code}: {_upstream_detail(resp)}",
        },
    )


def _require_list(
    data: Dict[str, Any], key: str, source: str, job_id: Optional[str]
) -> list:
    value = data.get(key)
    if not isinstance(value, list):
        raise HTTPException(
            status_code=400,
            detail={
                "job_id": job_id,
                "source": source,
                "error": f"Antwort enthaelt kein '{key}'-Array (falscher Download-Endpunkt?)",
            },
        )
    return value


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "transcript",
        "hostname": socket.gethostname(),
        "datetime": datetime.utcnow().isoformat(),
    }


@app.post("/v1/transcript")
async def create_transcript(req: TranscriptRequest):
    asr_job_id = job_id_from_url(req.asr_download_url)
    diarize_job_id = job_id_from_url(req.diarize_download_url)
    logger.info(
        "Transcript request asr_job=%s diarize_job=%s format=%s",
        asr_job_id,
        diarize_job_id,
        req.format,
    )

    # Beide Quell-Ergebnisse parallel holen
    async with httpx.AsyncClient(headers=CLIENT_HEADERS, follow_redirects=True) as client:
        results = await asyncio.gather(
            fetch_json(client, req.asr_download_url, "asr", asr_job_id),
            fetch_json(client, req.diarize_download_url, "diarize", diarize_job_id),
            return_exceptions=True,
        )
    for res in results:
        if isinstance(res, BaseException):
            raise res
    asr_result, diarization = results

    segments = _require_list(asr_result, "segments", "asr", asr_job_id)
    turns = _require_list(diarization, "speakers", "diarize", diarize_job_id)

    language = asr_result.get("language")
    try:
        result = build_transcript(
            segments,
            turns,
            speaker_names=req.speaker_names,
            language=language,
        )
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(
            status_code=400,
            detail={
                "job_id": asr_job_id,
                "source": "asr",
                "error": f"Ergebnisse nicht fusionierbar: {e}",
            },
        )

    # Antwort-Konvention: beide Quell-job_ids tragen die Antwort.
    result["asr_job_id"] = asr_job_id
    result["diarize_job_id"] = diarize_job_id
    result["metadata"] = {
        "service": "transcript",
        "hostname": socket.gethostname(),
        "processed_at": datetime.utcnow().isoformat(),
        "asr_download_url": req.asr_download_url,
        "diarize_download_url": req.diarize_download_url,
        "diarization_provided": bool(turns),
    }

    if (req.format or "json").lower() == "text":
        # Protokolltext ohne JSON-Struktur: job_ids ueber Header mitgeben.
        return PlainTextResponse(
            content=result["transcript"],
            media_type="text/plain; charset=utf-8",
            headers={
                "X-Asr-Job-Id": asr_job_id or "",
                "X-Diarize-Job-Id": diarize_job_id or "",
            },
        )

    return result
