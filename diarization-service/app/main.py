from __future__ import annotations

import os
import socket
import time
import tempfile
import logging
import json
import asyncio
import uuid
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from typing import Optional, Dict, Any

import httpx
from pydub import AudioSegment
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

from huggingface_hub import snapshot_download
from pyannote.audio import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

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
    sentry_sdk.set_tag("service", "diarization-service")
    if os.getenv("SENTRY_SEND_TEST_EVENT"):
        sentry_sdk.capture_message("diarization-service: GlitchTip test event")

app = FastAPI(title="Speaker Check Service (CPU)")

DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
PYANNOTE_TOKEN = os.getenv("PYANNOTE_TOKEN") or os.getenv("HF_TOKEN")

MIN_SPEAKER_SEC = float(os.getenv("DIARIZATION_MIN_SPEAKER_SEC", "10"))
MIN_SPEAKER_SHARE = float(os.getenv("DIARIZATION_MIN_SPEAKER_SHARE", "0.15"))

MAX_ANALYZE_SEC = float(os.getenv("DIARIZATION_MAX_ANALYZE_SEC", "0"))  # 0 = whole file

# Global cached pipeline per process
_PIPELINE: Optional[Pipeline] = None
_PIPELINE_LOCAL_DIR: Optional[str] = None
_PIPELINE_ERROR: Optional[str] = None

# Async jobs and callbacks
JOBS_DIR = os.getenv("DIAR_JOBS_DIR", "/srv/jobs")
CALLBACK_AUTH_SECRET = os.getenv("CALLBACK_AUTH_SECRET")

os.makedirs(JOBS_DIR, exist_ok=True)

# Use 'spawn' to avoid issues with forking PyTorch/pyannote objects
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

# Separate process pool for heavy diarization work
executor = ProcessPoolExecutor(max_workers=1)


def save_job_result(job_id: str, data: Dict[str, Any], status: str = "completed"):
    job_file = os.path.join(JOBS_DIR, f"{job_id}.json")
    job_data = {
        "job_id": job_id,
        "status": status,
        "updated_at": datetime.utcnow().isoformat(),
        "result": data
    }
    with open(job_file, "w") as f:
        json.dump(job_data, f)


def get_job_data(job_id: str) -> Optional[Dict[str, Any]]:
    job_file = os.path.join(JOBS_DIR, f"{job_id}.json")
    if not os.path.exists(job_file):
        return None
    with open(job_file, "r") as f:
        return json.load(f)


def with_job_id(result: Any, job_id: str) -> Any:
    """Antwort-Konvention: jede gelungene Antwort traegt die job_id.

    Additiv als Key ins Ergebnis-Objekt (kein Wrapper), damit bestehende
    Consumer unveraendert weiterlaufen. Nicht-dict-Ergebnisse bleiben unveraendert.
    """
    if isinstance(result, dict):
        return {**result, "job_id": job_id}
    return result


def job_error(status_code: int, job_id: Optional[str], message: str) -> HTTPException:
    """HTTP-Fehlerantwort; traegt die job_id, sofern eine existiert."""
    if job_id:
        return HTTPException(
            status_code=status_code,
            detail={"job_id": job_id, "error": message},
        )
    return HTTPException(status_code=status_code, detail=message)


async def run_async_job(job_id: str, file_path: str, callback: Optional[str], file_name: Optional[str] = None, file_url: Optional[str] = None, worker=None):
    loop = asyncio.get_running_loop()
    # Default bleibt der bisherige speaker_check_worker - bestehende Aufrufe
    # (ohne worker-Argument) sind damit exakt wie bisher verhalten.
    worker = worker or speaker_check_worker
    try:
        # Offload to separate process; worker will ensure pipeline is loaded
        future = executor.submit(worker, file_path, file_name, file_url)
        response = await loop.run_in_executor(None, future.result)

        if response.get("success"):
            result = response["result"]
            save_job_result(job_id, result, "completed")
            if callback:
                try:
                    headers = {}
                    if CALLBACK_AUTH_SECRET:
                        headers["Authorization"] = f"Bearer {CALLBACK_AUTH_SECRET}"
                        logger.info("Sending callback with Authorization header")

                    logger.info("Sending callback to %s", callback)
                    logger.debug("Callback payload: %s", result)

                    async with httpx.AsyncClient() as client:
                        cb_response = None
                        try:
                            cb_response = await client.post(
                                callback,
                                json={"job_id": job_id, "status": "completed", "result": result},
                                headers=headers,
                            )
                            cb_response.raise_for_status()
                            logger.info("Callback response status: %s", cb_response.status_code)
                            logger.debug("Callback response body: %s", cb_response.text)
                        except httpx.HTTPStatusError as e:
                            logger.error("Callback failed for job %s with status %s: %s", job_id, e.response.status_code, e.response.text)
                        except Exception as e:
                            if cb_response:
                                logger.error("Callback failed for job %s: %s, Response: %s %s", job_id, e, cb_response.status_code, cb_response.text)
                            else:
                                logger.error("Callback failed for job %s: %s", job_id, e)
                except Exception as e:
                    logger.error("Callback logic failed for job %s: %s", job_id, e)
        else:
            save_job_result(job_id, {"error": response.get("error")}, "failed")
            if callback:
                try:
                    headers = {}
                    if CALLBACK_AUTH_SECRET:
                        headers["Authorization"] = f"Bearer {CALLBACK_AUTH_SECRET}"
                    async with httpx.AsyncClient() as client:
                        await client.post(
                            callback,
                            json={"job_id": job_id, "status": "failed", "error": response.get("error")},
                            headers=headers
                        )
                except Exception as e:
                    logger.error("Error callback failed for job %s: %s", job_id, e)
    except Exception as e:
        logger.error("Async job wrapper failed for %s: %s", job_id, e)
        if sentry_sdk is not None:
            sentry_sdk.capture_exception(e)

        save_job_result(job_id, {"error": str(e)}, "failed")
        if callback:
            try:
                headers = {}
                if CALLBACK_AUTH_SECRET:
                    headers["Authorization"] = f"Bearer {CALLBACK_AUTH_SECRET}"
                async with httpx.AsyncClient() as client:
                    await client.post(
                        callback,
                        json={"job_id": job_id, "status": "failed", "error": str(e)},
                        headers=headers
                    )
            except Exception as ex:
                logger.error("Error callback failed for job %s: %s", job_id, ex)
    finally:
        # Ensure temp file is removed after async processing
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception:
            pass


def normalize_to_wav_16k_mono(input_path: str) -> str:
    audio = AudioSegment.from_file(input_path)

    if MAX_ANALYZE_SEC and MAX_ANALYZE_SEC > 0:
        audio = audio[: int(MAX_ANALYZE_SEC * 1000)]

    audio = audio.set_channels(1).set_frame_rate(16000)

    fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    audio.export(out_path, format="wav")
    return out_path


def load_pipeline() -> None:
    global _PIPELINE, _PIPELINE_LOCAL_DIR, _PIPELINE_ERROR

    if _PIPELINE is not None:
        return

    if not PYANNOTE_TOKEN:
        _PIPELINE_ERROR = "Missing PYANNOTE_TOKEN/HF_TOKEN."
        return

    try:
        logger.info("Diarization model: %s", DIARIZATION_MODEL)
        logger.info("Downloading model snapshot (if not cached yet)...")

        # Cache füllen (verhindert 'cannot find requested files')
        _PIPELINE_LOCAL_DIR = snapshot_download(
            repo_id=DIARIZATION_MODEL,
            token=PYANNOTE_TOKEN,
            max_workers=1,
        )

        logger.info("Snapshot ready at: %s", _PIPELINE_LOCAL_DIR)
        logger.info("Loading pyannote Pipeline from Hub (will reuse local cache)...")

        # WICHTIG: pyannote erwartet repo_id, kein lokaler Pfad
        # Token-Parameter ist versionsabhängig -> robust behandeln
        try:
            _PIPELINE = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=PYANNOTE_TOKEN)
        except TypeError:
            # Falls diese pyannote-Version kein use_auth_token kennt:
            _PIPELINE = Pipeline.from_pretrained(DIARIZATION_MODEL)

        _PIPELINE_ERROR = None
        logger.info("pyannote Pipeline loaded successfully.")

    except Exception as e:
        _PIPELINE = None
        _PIPELINE_ERROR = str(e)
        logger.exception("Pipeline load failed: %s", e)


def speaker_check_worker(file_path: str, file_name: Optional[str] = None, file_url: Optional[str] = None) -> Dict[str, Any]:
    start = time.time()
    wav_path = None

    try:
        if _PIPELINE is None:
            # Sollte in der Regel durch Startup vorgewärmt sein.
            # Falls nicht, versuchen wir einmal zu laden.
            load_pipeline()

        if _PIPELINE is None:
            raise RuntimeError(_PIPELINE_ERROR or "Pipeline not loaded.")

        wav_path = normalize_to_wav_16k_mono(file_path)

        annotation = _PIPELINE(wav_path)

        speaker_durations: Dict[str, float] = {}
        total_speech = 0.0

        for segment, _, label in annotation.itertracks(yield_label=True):
            dur = max(0.0, float(segment.end) - float(segment.start))
            speaker_durations[label] = speaker_durations.get(label, 0.0) + dur
            total_speech += dur

        qualifying = []
        for spk, dur in speaker_durations.items():
            share = (dur / total_speech) if total_speech > 0 else 0.0
            if dur >= MIN_SPEAKER_SEC or share >= MIN_SPEAKER_SHARE:
                qualifying.append(spk)

        number_speakers = len(qualifying)
        multi_speaker = number_speakers >= 2

        processing_time = time.time() - start

        metadata = {
            "diarization_model": DIARIZATION_MODEL,
            "snapshot_dir": _PIPELINE_LOCAL_DIR,
            "min_speaker_sec": MIN_SPEAKER_SEC,
            "min_speaker_share": MIN_SPEAKER_SHARE,
            "max_analyze_sec": MAX_ANALYZE_SEC,
            "processing_time": round(processing_time, 3),
            "hostname": socket.gethostname(),
            "datetime": datetime.utcnow().isoformat(),
        }
        if file_name:
            metadata["file_name"] = file_name
        if file_url:
            metadata["file_url"] = file_url

        return {
            "success": True,
            "result": {
                "multi_speaker": multi_speaker,
                "number_speakers": number_speakers,
                "metadata": metadata,
            },
        }

    except Exception as e:
        return {"success": False, "error": str(e)}

    finally:
        try:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)
        except Exception:
            pass


@app.on_event("startup")
def startup():
    # No longer loading pipeline in parent process to save memory
    # Workers will load it on demand
    logger.info("Startup complete (pipeline loading offloaded to workers)")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "speaker_check",
        "diarization_model": DIARIZATION_MODEL,
        "has_token": bool(PYANNOTE_TOKEN),
        "hostname": socket.gethostname(),
        "datetime": datetime.utcnow().isoformat(),
    }


@app.get("/v1/speaker-check/status/{job_id}")
async def get_status(job_id: str):
    data = get_job_data(job_id)
    if not data:
        raise job_error(404, job_id, "Job not found")
    return {
        "job_id": data["job_id"],
        "status": data["status"],
        "updated_at": data["updated_at"],
    }


@app.get("/v1/speaker-check/download/{job_id}")
async def download_result(job_id: str):
    data = get_job_data(job_id)
    if not data:
        raise job_error(404, job_id, "Job not found")
    if data["status"] != "completed":
        raise job_error(400, job_id, f"Job status is {data['status']}")
    return with_job_id(data["result"], data["job_id"])


@app.post("/v1/speaker-check")
async def speaker_check(
    file: Optional[UploadFile] = File(None),
    file_url: Optional[str] = Form(None),
    callback_url: Optional[str] = Form(None),
    force_async: bool = Form(False),
):
    logger.info("Speaker-check request received file=%s file_url=%s callback_url=%s force_async=%s",
                file.filename if file else "None", file_url, callback_url, force_async)

    if not file and not file_url:
        raise HTTPException(status_code=400, detail="Either 'file' or 'file_url' must be provided.")

    suffix = ".bin"
    if file and file.filename:
        _, ext = os.path.splitext(file.filename)
        suffix = ext or ".bin"
    elif file_url:
        from urllib.parse import urlparse
        ext = os.path.splitext(urlparse(file_url).path)[1]
        suffix = ext or ".bin"

    fd, temp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    remove_after = True
    # Erst im (a)synchronen Pfad erzeugt; fuer Fehlerantworten im Sync-Pfad.
    job_id: Optional[str] = None

    try:
        if file:
            with open(temp_path, "wb") as tmp:
                tmp.write(await file.read())
        else:
            # Download from URL
            logger.info("Checking if file exists at %s", file_url)
            async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
                try:
                    check_res = await client.get(file_url, headers={"Range": "bytes=0-0"})
                    check_res.raise_for_status()
                except Exception as e:
                    logger.error("File check failed for %s: %s", file_url, e)
                    status_code = 400
                    if hasattr(e, 'response') and e.response is not None:
                        status_code = e.response.status_code
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    raise HTTPException(status_code=status_code, detail=f"File check failed at URL: {file_url} (Error: {e})")

            # Switch to async for file_url to avoid timeout
            job_id = f"{uuid.uuid4()}-{socket.gethostname()}"
            logger.info("Switching to async mode for file_url job %s", job_id)
            save_job_result(job_id, {}, "processing")
            
            # Use a wrapper that downloads and then runs the job
            async def download_and_run():
                try:
                    async with httpx.AsyncClient(follow_redirects=True) as client:
                        async with client.stream("GET", file_url) as resp:
                            if resp.status_code != 200:
                                raise Exception(f"Failed to download file: {resp.status_code}")
                            with open(temp_path, 'wb') as tmp:
                                async for chunk in resp.aiter_bytes():
                                    tmp.write(chunk)
                    
                    await run_async_job(job_id, temp_path, callback_url, 
                                       None, file_url)
                except Exception as e:
                    logger.error("Async download/job failed: %s", e)
                    if sentry_sdk is not None:
                        sentry_sdk.capture_exception(e)

                    save_job_result(job_id, {"error": str(e)}, "failed")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            asyncio.create_task(download_and_run())
            
            return JSONResponse(status_code=202, content={
                "job_id": job_id,
                "status_url": f"/v1/speaker-check/status/{job_id}",
                "download_url": f"/v1/speaker-check/download/{job_id}",
                "message": "File download and processing started in background."
            })

        # Decide path: async if forced or callback given
        if force_async or callback_url:
            job_id = f"{uuid.uuid4()}-{socket.gethostname()}"
            logger.info("Switching to async mode for job %s", job_id)
            save_job_result(job_id, {}, "processing")

            # Schedule background task
            asyncio.create_task(run_async_job(job_id, temp_path, callback_url, file.filename if file else None, file_url))
            remove_after = False  # async runner will remove

            content = {
                "job_id": job_id,
                "status_url": f"/v1/speaker-check/status/{job_id}",
                "download_url": f"/v1/speaker-check/download/{job_id}",
                "message": "Job accepted. Processing in background.",
            }
            if callback_url:
                content["callback_url"] = callback_url
            return JSONResponse(status_code=202, content=content)

        # Sync path
        # job_id erzeugen und Ergebnis speichern: Antwort traegt die job_id
        # und ist ueber /status + /download abrufbar (Antwort-Konvention).
        job_id = f"{uuid.uuid4()}-{socket.gethostname()}"

        try:
            audio = AudioSegment.from_file(temp_path)
            duration_sec = len(audio) / 1000.0
        except Exception:
            duration_sec = None

        # Offload sync processing to separate process as well
        loop = asyncio.get_running_loop()
        future = executor.submit(speaker_check_worker, temp_path, file.filename if file else None, file_url)
        response = await loop.run_in_executor(None, future.result)

        if not response.get("success"):
            raise job_error(500, job_id, str(response.get("error")))

        if duration_sec is not None:
            response["result"]["metadata"]["input_duration_sec"] = round(duration_sec, 3)

        # Attach callback_url if provided (even in sync response, for traceability)
        result = response["result"]
        if callback_url:
            result["callback_url"] = callback_url
        result = with_job_id(result, job_id)
        save_job_result(job_id, result, "completed")
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Speaker-check endpoint failed: %s", e)
        raise job_error(500, job_id, str(e))
    finally:
        if remove_after:
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass


# ===========================================================================
# /v1/diarize - neue Route: liefert die vollstaendige Sprecher-Zeitlinie
# (Turns mit Start/Ende/Sprecher) statt nur einer True/False-Entscheidung.
# Der bestehende /v1/speaker-check-Endpunkt bleibt unveraendert.
# ===========================================================================


def _write_wav_16k(samples, sample_rate: int) -> str:
    """Schreibt Samples als 16 kHz mono WAV (temporaere Datei)."""
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    if sample_rate != 16000:
        try:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(16000, int(sample_rate))
            samples = resample_poly(samples, 16000 // g, int(sample_rate) // g).astype(
                np.float32
            )
        except Exception:
            # Fallback: lineare Interpolation (numpy reicht fuer Diarization)
            duration = samples.shape[0] / float(sample_rate)
            target_len = int(round(duration * 16000))
            x_old = np.linspace(0.0, duration, num=samples.shape[0], endpoint=False)
            x_new = np.linspace(0.0, duration, num=target_len, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)

    import soundfile as sf

    fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(out_path, samples, 16000)
    return out_path


def load_audio_16k_mono(input_path: str) -> str:
    """Dekodiert Audio nach 16 kHz mono WAV - ohne ffmpeg-Zwang lokal.

    Versucht der Reihe nach:
      1. soundfile (wav, flac, ogg, mp3 - via libsndfile, ueberall vorhanden)
      2. PyAV      (m4a, aac, webm, ... - gebueschelte ffmpeg-Libs; lokal durch
                    faster-whisper als Abhaengigkeit vorhanden)
      3. pydub     (benoetigt system-weites ffmpeg - im Docker-Image vorhanden)
    """
    limit_frames = (
        int(MAX_ANALYZE_SEC * 16000)
        if MAX_ANALYZE_SEC and MAX_ANALYZE_SEC > 0
        else None
    )

    # 1) soundfile
    try:
        import soundfile as sf

        info = sf.info(input_path)
        frames = info.frames if limit_frames is None else min(info.frames, limit_frames)
        samples, sample_rate = sf.read(
            input_path, frames=frames, dtype="float32", always_2d=True
        )
        return _write_wav_16k(samples, sample_rate)
    except Exception as e:
        logger.info("soundfile decode failed (%s), trying PyAV...", e)

    # 2) PyAV
    try:
        import av
        import numpy as np

        with av.open(input_path) as container:
            stream = next((s for s in container.streams.audio if s.type == "audio"), None)
            if stream is None:
                raise ValueError("No audio stream found")
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            chunks = []
            total = 0
            for frame in container.decode(stream):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray().astype(np.float32).reshape(-1)
                    chunks.append(arr)
                    total += arr.shape[0]
                    if limit_frames is not None and total >= limit_frames:
                        break
                if limit_frames is not None and total >= limit_frames:
                    break
            for out_frame in resampler.resample(None):
                if limit_frames is None or total < limit_frames:
                    arr = out_frame.to_ndarray().astype(np.float32).reshape(-1)
                    chunks.append(arr)
                    total += arr.shape[0]
        samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        if limit_frames is not None:
            samples = samples[:limit_frames]
        return _write_wav_16k(samples, 16000)
    except Exception as e:
        logger.info("PyAV decode failed (%s), trying pydub...", e)

    # 3) pydub (ffmpeg)
    audio = AudioSegment.from_file(input_path)
    if limit_frames:
        audio = audio[: int(MAX_ANALYZE_SEC * 1000)]
    audio = audio.set_channels(1).set_frame_rate(16000)
    fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    audio.export(out_path, format="wav")
    return out_path


def diarize_worker(
    file_path: str,
    file_name: Optional[str] = None,
    file_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Liefert die vollstaendige Sprecher-Zeitlinie (Turns) einer Audiodatei."""
    start = time.time()
    wav_path = None

    try:
        if _PIPELINE is None:
            load_pipeline()

        if _PIPELINE is None:
            raise RuntimeError(_PIPELINE_ERROR or "Pipeline not loaded.")

        wav_path = load_audio_16k_mono(file_path)

        annotation = _PIPELINE(wav_path)

        turns = []
        speaker_durations: Dict[str, float] = {}
        total_speech = 0.0

        for segment, _, label in annotation.itertracks(yield_label=True):
            seg_start = float(segment.start)
            seg_end = float(segment.end)
            turns.append(
                {"start": round(seg_start, 3), "end": round(seg_end, 3), "speaker": label}
            )
            dur = max(0.0, seg_end - seg_start)
            speaker_durations[label] = speaker_durations.get(label, 0.0) + dur
            total_speech += dur

        # Gleiche Qualifizierungs-Schwellen wie /v1/speaker-check
        qualifying = []
        for spk, dur in speaker_durations.items():
            share = (dur / total_speech) if total_speech > 0 else 0.0
            if dur >= MIN_SPEAKER_SEC or share >= MIN_SPEAKER_SHARE:
                qualifying.append(spk)

        number_speakers = len(qualifying)
        multi_speaker = number_speakers >= 2

        processing_time = time.time() - start

        metadata = {
            "diarization_model": DIARIZATION_MODEL,
            "snapshot_dir": _PIPELINE_LOCAL_DIR,
            "min_speaker_sec": MIN_SPEAKER_SEC,
            "min_speaker_share": MIN_SPEAKER_SHARE,
            "max_analyze_sec": MAX_ANALYZE_SEC,
            "processing_time": round(processing_time, 3),
            "hostname": socket.gethostname(),
            "datetime": datetime.utcnow().isoformat(),
            "turns": len(turns),
        }
        if file_name:
            metadata["file_name"] = file_name
        if file_url:
            metadata["file_url"] = file_url

        return {
            "success": True,
            "result": {
                "speakers": turns,
                "speaker_durations": {
                    k: round(v, 3) for k, v in speaker_durations.items()
                },
                "number_speakers": number_speakers,
                "multi_speaker": multi_speaker,
                "metadata": metadata,
            },
        }

    except Exception as e:
        return {"success": False, "error": str(e)}

    finally:
        try:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)
        except Exception:
            pass


@app.get("/v1/diarize/status/{job_id}")
async def get_diarize_status(job_id: str):
    data = get_job_data(job_id)
    if not data:
        raise job_error(404, job_id, "Job not found")
    return {
        "job_id": data["job_id"],
        "status": data["status"],
        "updated_at": data["updated_at"],
    }


@app.get("/v1/diarize/download/{job_id}")
async def download_diarize_result(job_id: str):
    data = get_job_data(job_id)
    if not data:
        raise job_error(404, job_id, "Job not found")
    if data["status"] != "completed":
        raise job_error(400, job_id, f"Job status is {data['status']}")
    return with_job_id(data["result"], data["job_id"])


@app.post("/v1/diarize")
async def diarize(
    file: Optional[UploadFile] = File(None),
    file_url: Optional[str] = Form(None),
    callback_url: Optional[str] = Form(None),
    force_async: bool = Form(False),
):
    logger.info(
        "Diarize request received file=%s file_url=%s callback_url=%s force_async=%s",
        file.filename if file else "None",
        file_url,
        callback_url,
        force_async,
    )

    if not file and not file_url:
        raise HTTPException(
            status_code=400, detail="Either 'file' or 'file_url' must be provided."
        )

    suffix = ".bin"
    if file and file.filename:
        _, ext = os.path.splitext(file.filename)
        suffix = ext or ".bin"
    elif file_url:
        from urllib.parse import urlparse

        ext = os.path.splitext(urlparse(file_url).path)[1]
        suffix = ext or ".bin"

    fd, temp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    remove_after = True
    # Erst im (a)synchronen Pfad erzeugt; fuer Fehlerantworten im Sync-Pfad.
    job_id: Optional[str] = None

    try:
        if file:
            with open(temp_path, "wb") as tmp:
                tmp.write(await file.read())
        else:
            # Download from URL (gleiche Handhabung wie /v1/speaker-check)
            logger.info("Checking if file exists at %s", file_url)
            async with httpx.AsyncClient(timeout=5.0, follow_redirects=True) as client:
                try:
                    check_res = await client.get(
                        file_url, headers={"Range": "bytes=0-0"}
                    )
                    check_res.raise_for_status()
                except Exception as e:
                    logger.error("File check failed for %s: %s", file_url, e)
                    status_code = 400
                    if hasattr(e, "response") and e.response is not None:
                        status_code = e.response.status_code
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    raise HTTPException(
                        status_code=status_code,
                        detail=f"File check failed at URL: {file_url} (Error: {e})",
                    )

            job_id = f"{uuid.uuid4()}-{socket.gethostname()}"
            logger.info("Switching to async mode for file_url job %s", job_id)
            save_job_result(job_id, {}, "processing")

            async def download_and_run():
                try:
                    async with httpx.AsyncClient(follow_redirects=True) as client:
                        async with client.stream("GET", file_url) as resp:
                            if resp.status_code != 200:
                                raise Exception(
                                    f"Failed to download file: {resp.status_code}"
                                )
                            with open(temp_path, "wb") as tmp:
                                async for chunk in resp.aiter_bytes():
                                    tmp.write(chunk)

                    await run_async_job(
                        job_id, temp_path, callback_url, None, file_url,
                        worker=diarize_worker,
                    )
                except Exception as e:
                    logger.error("Async download/job failed: %s", e)
                    if sentry_sdk is not None:
                        sentry_sdk.capture_exception(e)

                    save_job_result(job_id, {"error": str(e)}, "failed")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            asyncio.create_task(download_and_run())

            return JSONResponse(
                status_code=202,
                content={
                    "job_id": job_id,
                    "status_url": f"/v1/diarize/status/{job_id}",
                    "download_url": f"/v1/diarize/download/{job_id}",
                    "message": "File download and processing started in background.",
                },
            )

        # Decide path: async if forced or callback given
        if force_async or callback_url:
            job_id = f"{uuid.uuid4()}-{socket.gethostname()}"
            logger.info("Switching to async mode for job %s", job_id)
            save_job_result(job_id, {}, "processing")

            asyncio.create_task(
                run_async_job(
                    job_id, temp_path, callback_url,
                    file.filename if file else None, file_url,
                    worker=diarize_worker,
                )
            )
            remove_after = False  # async runner will remove

            content = {
                "job_id": job_id,
                "status_url": f"/v1/diarize/status/{job_id}",
                "download_url": f"/v1/diarize/download/{job_id}",
                "message": "Job accepted. Processing in background.",
            }
            if callback_url:
                content["callback_url"] = callback_url
            return JSONResponse(status_code=202, content=content)

        # Sync path
        # job_id erzeugen und Ergebnis speichern: Antwort traegt die job_id
        # und ist ueber /status + /download abrufbar (Antwort-Konvention).
        job_id = f"{uuid.uuid4()}-{socket.gethostname()}"

        loop = asyncio.get_running_loop()
        future = executor.submit(
            diarize_worker, temp_path, file.filename if file else None, file_url
        )
        response = await loop.run_in_executor(None, future.result)

        if not response.get("success"):
            raise job_error(500, job_id, str(response.get("error")))

        result = response["result"]
        if callback_url:
            result["callback_url"] = callback_url
        result = with_job_id(result, job_id)
        save_job_result(job_id, result, "completed")
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Diarize endpoint failed: %s", e)
        raise job_error(500, job_id, str(e))
    finally:
        if remove_after:
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass