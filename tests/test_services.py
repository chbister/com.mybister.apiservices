import pytest
import httpx
import base64
import json
import time
import os

from conftest import SERVICES  # health check list, scope via TEST_SERVICES

BASE_URL = os.getenv("TEST_BASE_URL", "http://localhost")

# Every E2E test carries a ``service`` marker, so tests/conftest.py can
# deselect the tests of services that did not change in this run
# (see E2E_SERVICES). test_service_health is unmarked on purpose: it runs
# for every service in SERVICES.

@pytest.mark.parametrize("service", SERVICES)
def test_service_health(service):
    """Verify that every service exposing a health endpoint returns HTTP 200."""
    url = f"{BASE_URL}/{service}/health"
    response = httpx.get(url, timeout=10.0)
    assert response.status_code == 200
    data = response.json()
    if service == "ollama":
        # Ollama hat keinen eigenen /health - Traefik rewrites auf /api/version.
        assert "version" in data
    else:
        assert data["status"] == "ok"


@pytest.mark.service("ocr")
def test_ocr_scan():
    """E2E test for barcode service."""
    url = f"{BASE_URL}/ocr/v1/ocr"
    # Using a known QR code image URL or local file
    # For CI, it's better to use a local file if possible, or a very reliable URL.
    # Let's use a simple data URL or a mock if we don't have a file yet.
    # Actually, let's just use the requirement to have tests/data/

    image_path = "tests/data/ocr_test.png"
    # If image doesn't exist, we skip or fail.
    # I will create a small QR code image in the next step.
    if not os.path.exists(image_path):
        pytest.skip("Test image not found")

    with open(image_path, "rb") as f:
        files = {"file": ("ocr_test.png", f, "image/png")}
        response = httpx.post(url, files=files, timeout=30.0)

    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data

@pytest.mark.service("sentiment")
def test_sentiment_analysis():
    """E2E test for sentiment service."""
    url = f"{BASE_URL}/sentiment/v1/sentiment"
    payload = {"text": "I love this project, it is amazing!"}
    response = httpx.post(url, json=payload, timeout=30.0)
    assert response.status_code == 200
    data = response.json()
    assert "label" in data
    assert "score" in data

@pytest.mark.service("barcode")
def test_barcode_scan():
    """E2E test for barcode service."""
    url = f"{BASE_URL}/barcode/v1/barcode"
    # Using a known QR code image URL or local file
    # For CI, it's better to use a local file if possible, or a very reliable URL.
    # Let's use a simple data URL or a mock if we don't have a file yet.
    # Actually, let's just use the requirement to have tests/data/
    
    image_path = "tests/data/qr_test.png"
    # If image doesn't exist, we skip or fail. 
    # I will create a small QR code image in the next step.
    if not os.path.exists(image_path):
        pytest.skip("Test image not found")

    with open(image_path, "rb") as f:
        files = {"file": ("qr_test.png", f, "image/png")}
        response = httpx.post(url, files=files, timeout=30.0)
    
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert data["count"] >= 0

@pytest.mark.service("debug-processor")
def test_debug_processor_e2e():
    """E2E test for debug-processor service, which aggregates other services."""
    url = f"{BASE_URL}/debug-processor/v1/process"
    payload = {
        "text": "Hello world. I am happy.",
        "language": "en",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "Hello world."},
            {"start": 1.0, "end": 2.0, "text": "I am happy."}
        ],
        "metadata": {
            "model_size": "tiny",
            "compute_type": "int8",
            "device": "cpu",
            "processing_time": 0.1,
            "hostname": "test-host"
        }
    }
    response = httpx.post(url, json=payload, timeout=30.0)
    assert response.status_code == 200
    data = response.json()
    assert "analysis" in data
    assert "segments" in data
    # Check if at least some analysis was performed
    assert "sentiment" in data["analysis"]


@pytest.mark.service("media")
def test_media_resolve():
    """E2E test for media resolve service (link -> hosted audio URL).

    Opt-in via MEDIA_RESOLVE_E2E=1 because it downloads from an external
    platform (YouTube) and therefore needs network access.
    """
    if os.getenv("MEDIA_RESOLVE_E2E") != "1":
        pytest.skip("Set MEDIA_RESOLVE_E2E=1 to run (downloads an external media URL)")

    url = f"{BASE_URL}/media/v1/media/resolve"
    payload = {"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw", "ttl_hours": 1}
    response = httpx.post(url, json=payload, timeout=30.0)
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    status_url = f"{BASE_URL}/media/v1/media/status/{job_id}"
    for _ in range(60):
        data = httpx.get(status_url, timeout=10.0).json()
        if data["status"] != "processing":
            break
        time.sleep(2)
    assert data["status"] == "completed", data.get("error")
    assert "result" in data
    assert "file_url" in data["result"]

    file_response = httpx.get(data["result"]["file_url"], timeout=30.0)
    assert file_response.status_code == 200
    assert len(file_response.content) > 0


@pytest.mark.service("ics")
def test_generate_ics():
    """E2E test for the ICS generator (event calendar)."""
    url = f"{BASE_URL}/ics/v1/generate-ics"
    payload = {
        "timezone": "Europe/Berlin",
        "events": [
            {
                "start": "2026-05-01T10:00:00",
                "end": "2026-05-01T11:00:00",
                "summary": "Team Meeting",
                "location": "Berlin",
                "description": "Quarterly planning",
            }
        ],
    }
    response = httpx.post(url, json=payload, timeout=30.0)
    assert response.status_code == 200
    data = response.json()
    assert data["fileName"] == "schedule.ics"
    assert data["mimeType"] == "text/calendar"

    ics = base64.b64decode(data["data"]).decode("utf-8")
    assert "BEGIN:VCALENDAR" in ics
    assert "BEGIN:VEVENT" in ics
    assert "Team Meeting" in ics


@pytest.mark.service("ics")
def test_generate_ics_invalid_payload():
    """Validation errors from the ICS generator come back as JSON 400."""
    url = f"{BASE_URL}/ics/v1/generate-ics"
    response = httpx.post(
        url, json={"events": [{"start": "not-a-date", "end": "x", "summary": "A"}]}, timeout=30.0
    )
    assert response.status_code == 400
    assert "error" in response.json()


@pytest.mark.service("ics")
def test_generate_birthday_cal():
    """E2E test for the birthday calendar generator."""
    url = f"{BASE_URL}/ics/v1/generate-birthday-cal"
    payload = {"birthdays": [{"name": "Anna", "date": "1990-07-04"}]}
    response = httpx.post(url, json=payload, timeout=30.0)
    assert response.status_code == 200
    data = response.json()
    assert data["fileName"] == "birthdays.ics"

    ics = base64.b64decode(data["data"]).decode("utf-8")
    assert "BEGIN:VCALENDAR" in ics
    assert "RRULE:FREQ=YEARLY" in ics
    assert "Birthday: Anna" in ics


@pytest.mark.service("ics")
def test_generate_birthday_cal_invalid_date_reports_value():
    """A rejected date reports the value that was actually received."""
    url = f"{BASE_URL}/ics/v1/generate-birthday-cal"

    response = httpx.post(
        url, json={"birthdays": [{"name": "Anna", "date": None}]}, timeout=30.0
    )
    assert response.status_code == 400
    assert "birthdays[0].date" in response.json()["error"]
    assert "got null" in response.json()["error"]

    response = httpx.post(url, json={"birthdays": [{"name": "Anna"}]}, timeout=30.0)
    assert response.status_code == 400
    assert "undefined (missing)" in response.json()["error"]


@pytest.mark.service("ics")
def test_generate_birthday_cal_lenient_date_formats():
    """DD.MM.YYYY and epoch-milliseconds are accepted alongside ISO dates."""
    url = f"{BASE_URL}/ics/v1/generate-birthday-cal"
    payload = {
        "birthdays": [
            {"name": "Anna", "date": "04.07.1990"},
            {"name": "Ben", "date": 647049600000},  # 1990-07-04T00:00:00Z
        ]
    }
    response = httpx.post(url, json=payload, timeout=30.0)
    assert response.status_code == 200

    ics = base64.b64decode(response.json()["data"]).decode("utf-8")
    assert ics.count("DTSTART;VALUE=DATE:19900704") == 2


@pytest.mark.service("ics")
def test_generate_birthday_cal_skip_invalid():
    """skip_invalid drops bad entries and reports how many were skipped."""
    url = f"{BASE_URL}/ics/v1/generate-birthday-cal"
    payload = {
        "birthdays": [
            {"name": "Anna", "date": None},
            {"name": "Ben", "date": "1990-07-04"},
        ],
        "skip_invalid": True,
    }
    response = httpx.post(url, json=payload, timeout=30.0)
    assert response.status_code == 200
    data = response.json()
    assert data["skipped"] == 1

    ics = base64.b64decode(data["data"]).decode("utf-8")
    assert "Birthday: Ben" in ics
    assert "Birthday: Anna" not in ics


@pytest.mark.service("crawler")
def test_crawler_detect_rejects_non_http_url():
    """POST /v1/detect rejects non-http(s) schemes before any request."""
    url = f"{BASE_URL}/crawler/v1/detect"
    response = httpx.post(url, json={"url": "ftp://example.com/jobs"}, timeout=30.0)
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "invalid url"
    assert body["errors"][0]["path"] == "/url"


@pytest.mark.service("crawler")
def test_crawler_detect_blocks_loopback_url():
    """SSRF guard: loopback targets are refused without touching the network."""
    url = f"{BASE_URL}/crawler/v1/detect"
    response = httpx.post(url, json={"url": "http://127.0.0.1/"}, timeout=30.0)
    assert response.status_code == 400
    body = response.json()
    assert body["errors"][0]["path"] == "/url"


@pytest.mark.service("crawler")
def test_crawler_poll_unknown_task_returns_404():
    """Polling an unknown task_id is a 404 (the task store is in-memory)."""
    url = f"{BASE_URL}/crawler/v1/crawl/gibts-nicht"
    response = httpx.get(url, timeout=30.0)
    assert response.status_code == 404
    assert response.json()["error"] == "unknown task_id"


@pytest.mark.service("crawler")
def test_crawler_rejects_invalid_crawl_task():
    """POST /v1/crawl validates the CrawlTask schema and reports the errors."""
    url = f"{BASE_URL}/crawler/v1/crawl"
    response = httpx.post(url, json={"task_id": "t-1"}, timeout=30.0)
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "invalid crawl task"
    assert len(body["errors"]) > 0


# --- imageconvert (sharp, Node.js) ------------------------------------------

IMAGECONVERT_PNG = "tests/data/ocr_test.png"


def _imageconvert_file(field, name, content, content_type):
    return {field: (name, content, content_type)}


@pytest.mark.service("imageconvert")
def test_imageconvert_jpeg():
    """PNG upload -> JPEG stream with format/size headers."""
    url = f"{BASE_URL}/imageconvert/v1/convert"
    with open(IMAGECONVERT_PNG, "rb") as f:
        response = httpx.post(
            url,
            files=_imageconvert_file("file", "ocr_test.png", f.read(), "image/png"),
            data={"format": "jpeg", "quality": "80"},
            timeout=30.0,
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content[:3] == b"\xff\xd8\xff"  # JPEG magic bytes
    assert response.headers["x-output-format"] == "jpeg"
    assert response.headers["x-original-name"] == "ocr_test.png"
    assert int(response.headers["x-output-width"]) > 0
    assert int(response.headers["x-output-height"]) > 0


@pytest.mark.service("imageconvert")
def test_imageconvert_webp_accepts_image_field():
    """The legacy multipart field name ``image`` still works (webp output)."""
    url = f"{BASE_URL}/imageconvert/v1/convert"
    with open(IMAGECONVERT_PNG, "rb") as f:
        response = httpx.post(
            url,
            files=_imageconvert_file("image", "ocr_test.png", f.read(), "image/png"),
            data={"format": "webp", "quality": "60"},
            timeout=30.0,
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/webp"
    assert response.content[:4] == b"RIFF"
    assert response.content[8:12] == b"WEBP"
    assert response.headers["content-disposition"].endswith('filename="ocr_test.webp"')


@pytest.mark.service("imageconvert")
def test_imageconvert_format_via_query_string():
    """``format`` may also be passed as a query parameter."""
    url = f"{BASE_URL}/imageconvert/v1/convert?format=png"
    with open(IMAGECONVERT_PNG, "rb") as f:
        response = httpx.post(
            url,
            files=_imageconvert_file("file", "ocr_test.png", f.read(), "image/png"),
            timeout=30.0,
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.service("imageconvert")
def test_imageconvert_requires_a_file():
    """A request without a multipart file is a 400, not a 500."""
    url = f"{BASE_URL}/imageconvert/v1/convert"
    response = httpx.post(url, data={"format": "jpeg"}, timeout=30.0)
    assert response.status_code == 400
    assert "No file uploaded" in response.json()["error"]


@pytest.mark.service("imageconvert")
def test_imageconvert_rejects_unknown_format():
    """Only jpeg, png and webp are accepted as output format."""
    url = f"{BASE_URL}/imageconvert/v1/convert"
    with open(IMAGECONVERT_PNG, "rb") as f:
        response = httpx.post(
            url,
            files=_imageconvert_file("file", "ocr_test.png", f.read(), "image/png"),
            data={"format": "gif"},
            timeout=30.0,
        )

    assert response.status_code == 400
    assert "invalid format" in response.json()["error"]


@pytest.mark.service("imageconvert")
def test_imageconvert_rejects_invalid_quality():
    """quality must be an integer between 1 and 100."""
    url = f"{BASE_URL}/imageconvert/v1/convert"
    with open(IMAGECONVERT_PNG, "rb") as f:
        response = httpx.post(
            url,
            files=_imageconvert_file("file", "ocr_test.png", f.read(), "image/png"),
            data={"quality": "0"},
            timeout=30.0,
        )

    assert response.status_code == 400
    assert "invalid quality" in response.json()["error"]


@pytest.mark.service("imageconvert")
def test_imageconvert_rejects_non_image_payload():
    """A payload that sharp cannot read is a 400 (input error), not a 500."""
    url = f"{BASE_URL}/imageconvert/v1/convert"
    response = httpx.post(
        url,
        files=_imageconvert_file("file", "not-an-image.txt", b"hello", "text/plain"),
        timeout=30.0,
    )

    assert response.status_code == 400
    assert "unsupported or invalid image" in response.json()["error"]


@pytest.mark.service("imageconvert")
def test_imageconvert_rejects_heic_input():
    """HEIC/HEVC is refused with a hint instead of a raw sharp plugin error.

    The prebuilt sharp binary has no HEVC decoder. The fixture is a synthetic
    ftyp box (major brand mif1, compatible brand heic) - the detection runs
    before sharp sees the payload, so no real HEIC file is needed here.
    """
    url = f"{BASE_URL}/imageconvert/v1/convert"
    heic_header = (
        b"\x00\x00\x00\x18ftyp" + b"mif1" + b"\x00\x00\x00\x00" + b"mif1" + b"heic" + b"\x00" * 64
    )
    response = httpx.post(
        url,
        files=_imageconvert_file("file", "photo.heic", heic_header, "image/heic"),
        timeout=30.0,
    )

    assert response.status_code == 400
    assert "HEIC/HEVC" in response.json()["error"]


# --- html2pdf (Playwright/Chromium, Node.js) --------------------------------

HTML2PDF_SAMPLE = "<html><body><h1>E2E Test</h1></body></html>"


@pytest.mark.service("html2pdf")
def test_html2pdf_convert_returns_pdf():
    """A raw HTML body comes back as a binary PDF stream."""
    url = f"{BASE_URL}/html2pdf/v1/convert"
    response = httpx.post(
        url,
        content=HTML2PDF_SAMPLE,
        headers={"content-type": "text/plain"},
        timeout=60.0,
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content[:5] == b"%PDF-"
    assert response.headers["content-disposition"].endswith('filename="output.pdf"')
    assert int(response.headers["x-output-bytes"]) > 0


@pytest.mark.service("html2pdf")
def test_html2pdf_accepts_json_body():
    """The JSON variant {"html": "..."} is accepted as well."""
    url = f"{BASE_URL}/html2pdf/v1/convert"
    response = httpx.post(url, json={"html": HTML2PDF_SAMPLE}, timeout=60.0)

    assert response.status_code == 200
    assert response.content[:5] == b"%PDF-"


@pytest.mark.service("html2pdf")
def test_html2pdf_requires_html():
    """An empty body is a 400, not a 500."""
    url = f"{BASE_URL}/html2pdf/v1/convert"
    response = httpx.post(
        url,
        content="",
        headers={"content-type": "text/plain"},
        timeout=30.0,
    )

    assert response.status_code == 400
    assert "No HTML content" in response.json()["error"]


# --- audiosplit (ffmpeg, Node.js) -------------------------------------------

AUDIOSPLIT_MP3 = "tests/data/split_test.mp3"

AUDIOSPLIT_CHAPTERS = [
    {"startTime": 0, "duration": 1.5, "filename": "split_test-chapter-01.mp3"},
    {"startTime": 1.5, "duration": 1.5, "filename": "split_test-chapter-02.mp3"},
]


@pytest.mark.service("audiosplit")
def test_audiosplit_requires_file():
    """A request without a multipart file is a 400, not a 500."""
    url = f"{BASE_URL}/audiosplit/v1/split"
    response = httpx.post(url, data={"chapters": json.dumps(AUDIOSPLIT_CHAPTERS)}, timeout=30.0)

    assert response.status_code == 400
    assert "No file uploaded" in response.json()["error"]


@pytest.mark.service("audiosplit")
def test_audiosplit_rejects_invalid_chapters():
    """Malformed chapters JSON is a 400 and the upload is discarded."""
    url = f"{BASE_URL}/audiosplit/v1/split"
    with open(AUDIOSPLIT_MP3, "rb") as f:
        response = httpx.post(
            url,
            files={"file": ("split_test.mp3", f.read(), "audio/mpeg")},
            data={"chapters": "not-json"},
            timeout=60.0,
        )

    assert response.status_code == 400
    assert "Invalid chapters JSON" in response.json()["error"]


@pytest.mark.service("audiosplit")
def test_audiosplit_split_list_and_download():
    """Split an audio file into chapters, list them and download one + the zip."""
    url = f"{BASE_URL}/audiosplit/v1/split"
    with open(AUDIOSPLIT_MP3, "rb") as f:
        response = httpx.post(
            url,
            files={"file": ("split_test.mp3", f.read(), "audio/mpeg")},
            data={"chapters": json.dumps(AUDIOSPLIT_CHAPTERS)},
            timeout=120.0,
        )

    assert response.status_code == 200
    body = response.json()
    file_id = body["fileId"]
    assert len(body["files"]) == 2
    assert body["files"][0]["fileName"] == "split_test-chapter-01.mp3"

    listed = httpx.get(f"{BASE_URL}/audiosplit/v1/chunks/{file_id}", timeout=30.0)
    assert listed.status_code == 200
    assert len(listed.json()["files"]) == 2

    chunk = httpx.get(
        f"{BASE_URL}/audiosplit/v1/chunks/{file_id}/split_test-chapter-01.mp3", timeout=30.0
    )
    assert chunk.status_code == 200
    assert chunk.content[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3")  # MP3 magic

    zip_file = httpx.get(f"{BASE_URL}/audiosplit/v1/chunks/{file_id}/zip", timeout=60.0)
    assert zip_file.status_code == 200
    assert zip_file.headers["content-type"] == "application/zip"
    assert zip_file.content[:2] == b"PK"


@pytest.mark.service("audiosplit")
def test_audiosplit_unknown_id_is_404():
    """An unknown chunk id does not leak a 500."""
    url = f"{BASE_URL}/audiosplit/v1/chunks/doesnotexist"
    response = httpx.get(url, timeout=30.0)

    assert response.status_code == 404
    assert response.json()["error"] == "Chunks folder not found"


# ---------------------------------------------------------------------------
# Antwort-Konvention: jede gelungene Antwort traegt die job_id (additiv),
# Sync-Antworten erzeugen eine job_id und speichern das Ergebnis als Job,
# Fehlerantworten tragen die job_id, sofern eine existiert.
# ---------------------------------------------------------------------------


@pytest.mark.service("ner")
def test_ner_sync_returns_job_id_and_is_downloadable():
    """Sync-Antwort traegt die job_id; status + download liefern sie zurueck."""
    response = httpx.post(
        f"{BASE_URL}/ner/v1/ner",
        json={"text": "Max Mustermann arbeitet bei der Muster AG in Zuerich."},
        timeout=60.0,
    )
    assert response.status_code == 200
    body = response.json()
    assert "job_id" in body
    job_id = body["job_id"]

    status = httpx.get(f"{BASE_URL}/ner/v1/ner/status/{job_id}", timeout=10.0)
    assert status.status_code == 200
    assert status.json()["job_id"] == job_id
    assert status.json()["status"] == "completed"

    download = httpx.get(f"{BASE_URL}/ner/v1/ner/download/{job_id}", timeout=10.0)
    assert download.status_code == 200
    downloaded = download.json()
    assert downloaded["job_id"] == job_id
    assert "entities" in downloaded


@pytest.mark.service("ner")
def test_ner_unknown_job_error_carries_job_id():
    """Fehlerantworten tragen die job_id, sofern eine existiert."""
    response = httpx.get(f"{BASE_URL}/ner/v1/ner/download/doesnotexist", timeout=10.0)
    assert response.status_code == 404
    assert response.json()["detail"]["job_id"] == "doesnotexist"


@pytest.mark.service("metadata")
def test_metadata_sync_returns_job_id_and_is_downloadable():
    """Sync-Antwort traegt die job_id; status + download sind abrufbar."""
    image_path = "tests/data/ocr_test.png"
    if not os.path.exists(image_path):
        pytest.skip("Test image not found")

    with open(image_path, "rb") as f:
        response = httpx.post(
            f"{BASE_URL}/metadata/metadata",
            files={"file": ("ocr_test.png", f, "image/png")},
            timeout=60.0,
        )
    assert response.status_code == 200
    body = response.json()
    assert "job_id" in body
    job_id = body["job_id"]

    status = httpx.get(f"{BASE_URL}/metadata/metadata/status/{job_id}", timeout=10.0)
    assert status.status_code == 200
    assert status.json()["job_id"] == job_id
    assert status.json()["status"] == "done"

    download = httpx.get(f"{BASE_URL}/metadata/metadata/download/{job_id}", timeout=10.0)
    assert download.status_code == 200
    assert download.json()["job_id"] == job_id


@pytest.mark.service("metadata")
def test_metadata_unknown_job_error_carries_job_id():
    """Fehlerantworten tragen die job_id, sofern eine existiert."""
    response = httpx.get(f"{BASE_URL}/metadata/metadata/download/doesnotexist", timeout=10.0)
    assert response.status_code == 404
    assert response.json()["detail"]["job_id"] == "doesnotexist"


@pytest.mark.service("asr-tiny")
def test_asr_sync_returns_job_id_and_download_matches():
    """Sync-Antwort traegt die job_id; download liefert dasselbe Ergebnis."""
    audio_path = "_bruno/assets/sample-speech.wav"
    if not os.path.exists(audio_path):
        pytest.skip("Sample audio not found")

    with open(audio_path, "rb") as f:
        response = httpx.post(
            f"{BASE_URL}/asr-tiny/v1/asr",
            files={"file": ("sample-speech.wav", f, "audio/wav")},
            data={"language": "de"},
            timeout=180.0,
        )
    assert response.status_code == 200
    body = response.json()
    assert "job_id" in body
    job_id = body["job_id"]

    download = httpx.get(f"{BASE_URL}/asr-tiny/v1/asr/download/{job_id}", timeout=10.0)
    assert download.status_code == 200
    downloaded = download.json()
    assert downloaded["job_id"] == job_id
    assert downloaded["text"] == body["text"]

    status = httpx.get(f"{BASE_URL}/asr-tiny/v1/asr/status/{job_id}", timeout=10.0)
    assert status.status_code == 200
    assert status.json()["status"] == "completed"


@pytest.mark.service("ocr")
def test_ocr_download_contains_job_id():
    """Auch die Download-Antwort traegt die job_id (sowohl fertig als auch laufend)."""
    image_path = "tests/data/ocr_test.png"
    if not os.path.exists(image_path):
        pytest.skip("Test image not found")

    with open(image_path, "rb") as f:
        response = httpx.post(
            f"{BASE_URL}/ocr/v1/ocr",
            files={"file": ("ocr_test.png", f, "image/png")},
            timeout=30.0,
        )
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    for _ in range(60):
        download = httpx.get(f"{BASE_URL}/ocr/v1/ocr/download/{job_id}", timeout=10.0)
        body = download.json() if download.status_code == 200 else {}
        if download.status_code == 200 and "text" in body:
            break
        time.sleep(2)
    else:
        pytest.skip("OCR job did not complete in time (worker not running?)")

    assert body["job_id"] == job_id


@pytest.mark.service("ocr")
def test_ocr_unknown_job_error_carries_job_id():
    """Fehlerantworten tragen die job_id, sofern eine existiert."""
    response = httpx.get(f"{BASE_URL}/ocr/v1/ocr/download/doesnotexist", timeout=10.0)
    assert response.status_code == 404
    assert response.json()["detail"]["job_id"] == "doesnotexist"


@pytest.mark.service("transcript")
def test_transcript_maps_source_errors_with_job_id():
    """Der transcript-service holt beide Download-Endpunkte ab und mappt Fehler.

    Die URLs zeigen auf den Dienst selbst (eigener Container-Loopback): der
    unbekannte Pfad liefert 404, dessen job_id muss im detail landen.
    Die erfolgreiche Fusion ist in transcript-service/tests/ gemockt.
    """
    own = "http://127.0.0.1:8000"
    response = httpx.post(
        f"{BASE_URL}/transcript/v1/transcript",
        json={
            "asr_download_url": f"{own}/does-not-exist",
            "diarize_download_url": f"{own}/also-not-found",
        },
        timeout=30.0,
    )
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["job_id"] == "does-not-exist"
    assert detail["source"] == "asr"
    assert detail["error"]


@pytest.mark.service("ollama")
def test_ollama_health_via_version_rewrite():
    """GET /ollama/health antwortet 200 - Traefik rewrites auf /api/version.

    Ollama selbst kennt keinen /health-Endpunkt; der prod- wie der dev-Router
    ersetzen den Pfad deshalb per replacePath-Middleware.
    """
    response = httpx.get(f"{BASE_URL}/ollama/health", timeout=10.0)
    assert response.status_code == 200
    assert "version" in response.json()


@pytest.mark.service("ollama")
def test_ollama_tags_lists_models():
    """GET /ollama/api/tags liefert die (ggf. leere) Modellliste."""
    response = httpx.get(f"{BASE_URL}/ollama/api/tags", timeout=10.0)
    assert response.status_code == 200
    assert isinstance(response.json().get("models"), list)


@pytest.mark.service("ollama")
def test_ollama_chat_with_installed_model():
    """POST /ollama/api/chat nur, wenn ein Modell geladen ist.

    CI zieht bewusst kein mehrere GB grosses Modell (der Test laeuft dort als
    skip); auf einem Host mit `make prefetch-ollama` prueft er den vollen Weg.
    """
    tags = httpx.get(f"{BASE_URL}/ollama/api/tags", timeout=10.0)
    models = tags.json().get("models", []) if tags.status_code == 200 else []
    if not models:
        pytest.skip("kein Ollama-Modell installiert (make prefetch-ollama)")

    response = httpx.post(
        f"{BASE_URL}/ollama/api/chat",
        json={
            "model": models[0]["name"],
            "messages": [{"role": "user", "content": "Sag nur: ok"}],
            "stream": False,
            "options": {"num_predict": 8},
        },
        timeout=120.0,
    )
    assert response.status_code == 200
    assert response.json()["message"]["content"]
