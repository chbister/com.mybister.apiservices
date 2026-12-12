"""Tests fuer den transcript-service (Download-Holung, Fusion, Fehlermapping).

Deterministisch, ohne Modelle oder externe Services: die beiden Quell-
Download-Endpunkte werden per httpx.MockTransport gemockt.

Ausfuehren aus dem transcript-service-Verzeichnis:  pytest tests/
"""

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.main import app, job_id_from_url

client = TestClient(app)

# Echte Klasse vor dem Patch merken (der Mock ersetzt httpx.AsyncClient global)
_REAL_ASYNC_CLIENT = httpx.AsyncClient

ASR_URL = "https://asr-small.api.mybister.com/v1/asr/download/01ASRJOB-aabbcc"
DIAR_URL = "https://diarization.api.mybister.com/v1/diarize/download/01DIARJOB-ddEEff"

TURNS = [
    {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"},
    {"start": 10.0, "end": 20.0, "speaker": "SPEAKER_01"},
]

SEGMENTS = [
    {"start": 0.0, "end": 6.0, "text": "Hallo, wie geht es dir?"},
    {"start": 6.0, "end": 14.0, "text": "Gut, und selbst? Alles klar bei euch."},
    {"start": 14.0, "end": 20.0, "text": "Ja, super."},
]

ASR_RESULT = {
    "text": "Hallo, wie geht es dir? Gut, und selbst? Alles klar bei euch. Ja, super.",
    "language": "de",
    "segments": SEGMENTS,
    "metadata": {"model_size": "tiny", "compute_type": "int8", "device": "cpu",
                 "processing_time": 1.0, "hostname": "test-host"},
}

DIAR_RESULT = {
    "speakers": TURNS,
    "speaker_durations": {"SPEAKER_00": 10.0, "SPEAKER_01": 10.0},
    "number_speakers": 2,
    "multi_speaker": True,
    "metadata": {"diarization_model": "pyannote/speaker-diarization-3.1"},
}


def _install_transport(monkeypatch, handler):
    """Ersetzt httpx.AsyncClient im Service durch einen Mock-Transport."""
    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        return _REAL_ASYNC_CLIENT(transport=transport)

    monkeypatch.setattr(main.httpx, "AsyncClient", factory)


def _ok_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/download/01ASRJOB-aabbcc"):
        return httpx.Response(200, json=ASR_RESULT)
    if request.url.path.endswith("/download/01DIARJOB-ddEEff"):
        return httpx.Response(200, json=DIAR_RESULT)
    return httpx.Response(404, json={"detail": "Job not found"})


def _post(monkeypatch, **overrides):
    payload = {"asr_download_url": ASR_URL, "diarize_download_url": DIAR_URL}
    payload.update(overrides)
    _install_transport(monkeypatch, _ok_handler)
    return client.post("/v1/transcript", json=payload)


# --------------------------------------------------------------------------- #
#  job_id-Hilfsfunktion
# --------------------------------------------------------------------------- #
def test_job_id_from_url():
    assert job_id_from_url(ASR_URL) == "01ASRJOB-aabbcc"
    assert job_id_from_url("http://host/v1/asr/download/abc?x=1") == "abc"
    assert job_id_from_url("http://host/v1/asr/download/abc/") == "abc"
    assert job_id_from_url("http://host/") is None


# --------------------------------------------------------------------------- #
#  Erfolgsfall
# --------------------------------------------------------------------------- #
def test_transcript_json_success(monkeypatch):
    response = _post(monkeypatch)
    assert response.status_code == 200
    body = response.json()

    # Antwort-Konvention: beide Quell-job_ids tragen die Antwort
    assert body["asr_job_id"] == "01ASRJOB-aabbcc"
    assert body["diarize_job_id"] == "01DIARJOB-ddEEff"

    assert body["transcript"].startswith("[00:00:00]")
    assert len(body["utterances"]) >= 2
    assert len(body["segments"]) >= len(SEGMENTS)
    assert len(body["speakers"]) == 2
    assert body["language"] == "de"
    assert body["metadata"]["service"] == "transcript"
    assert body["metadata"]["asr_download_url"] == ASR_URL
    assert body["counts"]["turns"] == 2

    # Ohne speaker_names: alle Sprecher sind automatisch benannt und werden
    # als unmapped gemeldet; Segmente tragen das display_name-Feld.
    assert body["unmapped_speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert all("display_name" in seg for seg in body["segments"])
    assert body["segments"][0]["display_name"] == "Sprecher 1"


def test_transcript_full_mapping_leaves_no_unmapped(monkeypatch):
    response = _post(
        monkeypatch,
        speaker_names={"SPEAKER_00": "Anna", "SPEAKER_01": "Bernd"},
    )
    assert response.status_code == 200
    body = response.json()

    assert body["unmapped_speakers"] == []
    # display_name jetzt auch in den Einzel-Segmenten, nicht nur in utterances
    for seg in body["segments"]:
        assert seg["display_name"] in ("Anna", "Bernd")
    assert body["segments"][0]["display_name"] == "Anna"


def test_transcript_text_format_carries_job_ids_in_headers(monkeypatch):
    response = _post(monkeypatch, format="text")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["x-asr-job-id"] == "01ASRJOB-aabbcc"
    assert response.headers["x-diarize-job-id"] == "01DIARJOB-ddEEff"
    assert "[00:00:00]" in response.text


def test_transcript_speaker_names(monkeypatch):
    response = _post(
        monkeypatch,
        speaker_names={"SPEAKER_00": "Anna", "SPEAKER_01": "Bernd"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["speakers"][0]["display_name"] == "Anna"
    assert "Anna" in body["transcript"]


# --------------------------------------------------------------------------- #
#  Fehler der Quell-Services
# --------------------------------------------------------------------------- #
def test_asr_404_carries_job_id(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/01ASRJOB-aabbcc"):
            return httpx.Response(404, json={"detail": "Job not found"})
        return httpx.Response(200, json=DIAR_RESULT)

    _install_transport(monkeypatch, handler)
    response = client.post(
        "/v1/transcript",
        json={"asr_download_url": ASR_URL, "diarize_download_url": DIAR_URL},
    )
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["job_id"] == "01ASRJOB-aabbcc"
    assert detail["source"] == "asr"
    assert "Job not found" in detail["error"]


def test_diarize_not_completed_maps_to_400(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/01DIARJOB-ddEEff"):
            return httpx.Response(
                400, json={"detail": {"job_id": "01DIARJOB-ddEEff",
                                      "error": "Job status is processing"}}
            )
        return httpx.Response(200, json=ASR_RESULT)

    _install_transport(monkeypatch, handler)
    response = client.post(
        "/v1/transcript",
        json={"asr_download_url": ASR_URL, "diarize_download_url": DIAR_URL},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["job_id"] == "01DIARJOB-ddEEff"
    assert detail["source"] == "diarize"
    assert "processing" in detail["error"]


def test_unreachable_source_maps_to_502(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _install_transport(monkeypatch, handler)
    response = client.post(
        "/v1/transcript",
        json={"asr_download_url": ASR_URL, "diarize_download_url": DIAR_URL},
    )
    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["source"] == "asr"
    assert detail["job_id"] == "01ASRJOB-aabbcc"


def test_upstream_500_maps_to_502(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/01ASRJOB-aabbcc"):
            return httpx.Response(500, json={"detail": "boom"})
        return httpx.Response(200, json=DIAR_RESULT)

    _install_transport(monkeypatch, handler)
    response = client.post(
        "/v1/transcript",
        json={"asr_download_url": ASR_URL, "diarize_download_url": DIAR_URL},
    )
    assert response.status_code == 502
    assert "500" in response.json()["detail"]["error"]


# --------------------------------------------------------------------------- #
#  Struktur-Validierung der Quell-Antworten
# --------------------------------------------------------------------------- #
def test_asr_without_segments_is_400(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/01ASRJOB-aabbcc"):
            return httpx.Response(200, json={"text": "nur Text"})
        return httpx.Response(200, json=DIAR_RESULT)

    _install_transport(monkeypatch, handler)
    response = client.post(
        "/v1/transcript",
        json={"asr_download_url": ASR_URL, "diarize_download_url": DIAR_URL},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["source"] == "asr"
    assert detail["job_id"] == "01ASRJOB-aabbcc"


def test_diarize_without_speakers_is_400(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/01DIARJOB-ddEEff"):
            return httpx.Response(200, json={"number_speakers": 2})
        return httpx.Response(200, json=ASR_RESULT)

    _install_transport(monkeypatch, handler)
    response = client.post(
        "/v1/transcript",
        json={"asr_download_url": ASR_URL, "diarize_download_url": DIAR_URL},
    )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["source"] == "diarize"
    assert detail["job_id"] == "01DIARJOB-ddEEff"


def test_missing_urls_are_422():
    response = client.post("/v1/transcript", json={})
    assert response.status_code == 422


# --------------------------------------------------------------------------- #
#  Health
# --------------------------------------------------------------------------- #
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "transcript"
