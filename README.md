# API Services Project

This project provides a robust, containerized suite of AI microservices covering **Speech-to-Text (ASR), Speaker Diarization, Text-to-Speech, Sentiment & Emotion Analysis, OCR, Document Extraction, NER, Resume Parsing, QR/Barcode Recognition, Audio Conversion, Image Conversion, HTML-to-PDF Rendering, Audio Chapter Splitting, and Result Aggregation** – all routed via Traefik and orchestrated with Docker Compose.

## 🚀 Architecture Overview

The system is designed with a **Traefik-based routing** pattern. All external traffic flows through Traefik, which routes requests to internal services based on the dedicated service hostname.

### Key Components:
1.  **Traefik**: Central entry point and reverse proxy. Handles TLS (Let's Encrypt), hostname-based routing and the `ForwardAuth` middleware; the development instance additionally does path-based routing with `StripPrefix`.
2.  **ASR Services**: Multiple instances of Faster-Whisper (Tiny to Large-v3) supporting both synchronous and asynchronous (Pull/Push) processing, plus a local Apple-GPU endpoint (`/v1/asr/gpu`, mlx-whisper).
3.  **Diarization Service**: Speaker detection (`speaker-check`) and full speaker timelines (`diarize`) via pyannote.
4.  **Analysis Services**: Multilingual Sentiment and Emotion detection (base, Nuance, Vibe, State, and Hate variants).
5.  **Debug Processor Service**: An aggregator that orchestrates calls between ASR and Analysis services (`/v1/process`) and merges ASR + diarization into speaker protocols (`/v1/transcript`).
6.  **Speech Services**: Text-to-Speech (XTTS v2 with voice cloning) and audio conversion (`convert`, ffmpeg in-container).
7.  **Document Services** (CareerGraph profile): OCR (async, with dedicated worker), Resume parsing, Text/URL extraction, NER.
8.  **Recognition Services**: Barcode/QR detection from images, QR code generation, food recognition (zero-shot).
9.  **Image Conversion Service**: server-side image conversion with sharp (`imageconvert`, JPEG/PNG/WebP output).
10. **HTML to PDF Service**: Playwright/Chromium rendering of HTML to PDF (`html2pdf`, migrated from the standalone container on b02).
11. **Audio Split Service**: ffmpeg-based chapter splitting of audio files with zip download (`audiosplit`, migrated from the standalone container on b02).

---

## 🛠 Services & Endpoints

### 1. Entry Point (Traefik)
Acts as the reverse proxy.
- **Production**: Uses a central Traefik instance. Every service has its own hostname and TLS certificate:
  `https://<service-id>.api.mybister.com` – the paths below are relative to that hostname
  (e.g. `https://sentiment.api.mybister.com/v1/sentiment`).
- **Development**: Uses a project-specific Traefik instance on port 80 with path-based routing:
  `http://localhost/<service-id>/v1/...`
- **Auth**: All production routers are protected by the `ForwardAuth` middleware (`API_KEY` header). The only exception is `GET /health` per service, which is publicly reachable without a key (own Traefik router without the auth middleware).

#### Response convention: `job_id`
All job-based services (asr, diarization, ner, ocr, metadata, media) attach the `job_id`
**additively as a key inside the result object** (no wrapper envelope) on every successful
response – including synchronous ones. Sync responses also store the result as a job, so
`status`/`download` work for them too. Error responses carry the `job_id` inside `detail`
(`{"job_id": ..., "error": ...}`) whenever one exists. See ADR-003.

### 2. ASR (Speech-to-Text)
Supports `tiny`, `small`, `medium`, and `large-v3` models.
- **Endpoint**: `POST https://asr-<model>.api.mybister.com/v1/asr`
- **Features**: 
    - `file_url` parameter for remote downloads.
    - **Async Mode**: Automatically switches to background processing for files > 5 minutes.
    - **Push Method**: Optional `callback_url` for webhooks. Supports `CALLBACK_AUTH_SECRET` for Bearer token authentication.
- **Status/Download**: `GET https://asr-<model>.api.mybister.com/v1/asr/status/{job_id}` and `GET https://asr-<model>.api.mybister.com/v1/asr/download/{job_id}`.
- **GPU Endpoint (lokal)**: `POST /asr-<model>/v1/asr/gpu` – same contract, but transcribes with
  [mlx-whisper](https://github.com/ml-explore/mlx-whisper) on the Apple GPU (ctranslate2 is CPU-only
  on macOS). Supports `model_size` (`tiny|small|medium|large-v3` or a full HF repo) and
  `word_timestamps` (word-level timestamps à la WhisperX). Run it outside Docker via
  `make local-asr` (see "Local GPU runs" below).

### 2b. Diarization (Speaker)
- **Speaker check**: `POST https://diarization.api.mybister.com/v1/speaker-check` – returns only `multi_speaker` + `number_speakers`.
- **Full timeline**: `POST https://diarization.api.mybister.com/v1/diarize` – returns the complete speaker timeline:
  `{"speakers": [{"start": 72.1, "end": 76.4, "speaker": "SPEAKER_00"}, ...],
  "number_speakers": 2, "multi_speaker": true, "metadata": {...}}`
- **Status/Download**: `GET https://diarization.api.mybister.com/v1/diarize/status/{job_id}` and
  `GET https://diarization.api.mybister.com/v1/diarize/download/{job_id}`
  (same job storage as `speaker-check`).
- Audio decoding works without host ffmpeg (soundfile → PyAV → pydub fallback chain).

### 2c. Convert (ffmpeg, container-only)
- **Endpoint**: `POST https://convert.api.mybister.com/v1/convert` – converts audio and returns it as a binary response.
- **Params**: `file` | `file_url`, `format` (`wav|mp3|flac|ogg|m4a`, default `wav`),
  `sample_rate` (default `16000`), `mono` (default `true`).
- **Response headers**: `X-Original-Name`, `X-Duration-Seconds`, `X-Sample-Rate`, `X-Channels`.
- ffmpeg lives only inside this container – the host never needs it.

### 2d. Media Resolve (link → hosted audio URL)
Turns a media page URL (e.g. YouTube link) into a directly usable audio URL – end users never need
yt-dlp or any toolchain locally. Runs yt-dlp server-side and hosts the audio with a TTL.
- **Resolve**: `POST https://media.api.mybister.com/v1/media/resolve` with `{"url": "<page-url>", "ttl_hours": 24, "callback_url": "..."}` → **202** `{job_id, status_url, file_url}`.
- **Status**: `GET https://media.api.mybister.com/v1/media/status/{job_id}` – `status` (`processing|completed|failed`), `result` (with `file_url`, `title`, `duration`, `expires_at`) or `error`.
- **File**: `GET https://media.api.mybister.com/v1/media/files/{job_id}` – the hosted audio (this URL can be passed directly as `file_url` to ASR, diarization, …).
- **TTL**: files are auto-deleted after `MEDIA_TTL_HOURS` (default 24, max 72). `MEDIA_MAX_BYTES` caps downloads (default 500 MB).
- **Typical flow**: `resolve` → take `result.file_url` → `POST https://asr-<model>.api.mybister.com/v1/asr` with `file_url=<that URL>`.
- **Dev caveat**: the returned URL is built from `MEDIA_PUBLIC_BASE_URL` (dev: `http://localhost/media`). From inside a container use `http://media-link:8000/v1/media/files/{job_id}` instead.

### 3. Analysis Services (Multilingual)
All emotion services share the same code base; the model is selected via `EMOTION_MODEL_ID`.
- **Sentiment**: `POST https://sentiment.api.mybister.com/v1/sentiment` – multilingual sentiment scoring.
- **Emotion (base)**: `POST https://emotion.api.mybister.com/v1/emotion` – 6 basic emotions (DistilBERT default).
- **Emotion (Nuance)**: `POST https://emotion-nuance.api.mybister.com/v1/emotion` – 28 fine-grained emotions.
- **Emotion (State)**: `POST https://emotion-state.api.mybister.com/v1/emotion` – 7 core psychological states.
- **Emotion (Vibe)**: `POST https://emotion-vibe.api.mybister.com/v1/emotion` – 1-5 star rating.
- **Emotion (Hate)**: `POST https://emotion-hate.api.mybister.com/v1/emotion` – hate-speech classifier (`cardiffnlp/twitter-roberta-base-hate`).

### 3a. LLM (local text generation)
- **Endpoint**: `POST https://llm.api.mybister.com/v1/generate` – generic text generation on CPU.
- **Params**: `prompt` (1–8000 chars, required), `system` (optional), `max_tokens` (default 200),
  `temperature` (default 0.7, `0` = greedy).
- **Response**: `{text, model}`. Model via `LLM_MODEL_ID` (default `Qwen/Qwen2.5-1.5B-Instruct`),
  loaded once at startup from the shared `hf_cache` volume. First start downloads the model (~3 GB);
  generation on CPU takes roughly 5–20 s per call.
- Used by the n8n workflow „browseric comments fetch" to draft reply texts (generation only,
  nothing is sent to Instagram).

### 4. Debug Processor (The Aggregator)
Combines ASR results with all analysis services.
- **Endpoint**: `POST https://debug-processor.api.mybister.com/v1/process`
- **Logic**: It accepts an ASR JSON, processes segments in parallel, and returns a fully enriched "Voice Diary" object.
- **Transcript endpoint**: `POST https://debug-processor.api.mybister.com/v1/transcript` – merges ASR segments with the
  diarization timeline into a speaker protocol:
  - Input: `asr_result` (answer of `/v1/asr`) + `diarization` (answer of `/v1/diarize`), or flat
    `segments` + `turns`; optional `speaker_names` (`{"SPEAKER_00": "Anna"}`) and
    `format` (`json` | `text`).
  - Output: `segments` (with `speaker`, split at speaker changes, plus `display_name`),
    `utterances` (grouped, with `display_name`), `speakers` (summary), `transcript`,
    and `unmapped_speakers` (speakers without a `speaker_names` entry – they keep the
    automatic "Sprecher n" name), plus `metadata`:
    ```text
    [00:01:12] Anna: Wann hat das Gespräch begonnen?
    [00:01:16] Sprecher 2: Kurz nach neun.
    ```
  - Step-by-step guide (German): [docs/transkription-anleitung.md](docs/transkription-anleitung.md).

### 4b. Transcript (Speaker Protocol, `transcript-service`)
Productive sibling of the debug endpoint above: instead of taking the ASR/diarization
bodies, it fetches both **download endpoints** itself and merges them.
- **Endpoint**: `POST https://transcript.api.mybister.com/v1/transcript`
- **Input**: `{"asr_download_url": ".../v1/asr/download/<job_id>", "diarize_download_url":
  ".../v1/diarize/download/<job_id>", "speaker_names": {"SPEAKER_00": "Anna"}, "format": "json"}`.
  Both URLs are fetched in parallel; with `API_KEY` set, requests are sent with an
  `X-API-Key` header (service-to-service auth through Traefik).
- **Output**: same shape as the debug endpoint (`segments`, `utterances`, `speakers`,
  `transcript`, `metadata`) plus `asr_job_id` / `diarize_job_id` (the response-convention
  source ids; the service is synchronous and stores no jobs of its own).
  `segments[]` and `utterances[]` carry the resolved `display_name`; speakers missing
  from `speaker_names` keep the automatic "Sprecher n" name and are listed in
  `unmapped_speakers`.
  With `format=text` the body is plain text and the ids travel in the
  `X-Asr-Job-Id` / `X-Diarize-Job-Id` headers.
- **Errors**: upstream 400/404 are passed through, other upstream failures map to 502 –
  always as `detail: {"job_id", "source", "error"}`.

### 5. TTS (Text-to-Speech)
- **Endpoint**: `POST https://tts.api.mybister.com/v1/tts`
- **Models**: Coqui **XTTS v2** (multilingual, voice cloning) with GPU detection;
  automatic CPU fallback to German Tacotron2 (`tts_models/de/thorsten/tacotron2-DDS_German`).
- Configurable voices via `TTS_DEFAULT_VOICE` / `TTS_DEFAULT_MALE_VOICE`, model root via `TTS_MODEL_ROOT`.
- **Model-Prefetch**: `TTS_MODEL_ROOT` zeigt auf den Hugging-Face-Cache
  (`/root/.cache/huggingface/hub/models--coqui--XTTS-v2`) in der geteilten
  `hf_cache`-Volume. Auf einem **neuen Host** einmalig laden:
  `make prefetch-tts PROFILE=prod` (bzw. `PROFILE=dev` lokal). Das ist nötig,
  weil weder Deploy-Pipeline noch TTS-Bibliothek diesen HF-Pfad anlegen.
- **Fallback**: Fehlt `TTS_MODEL_ROOT` beim Start (z. B. neue Volume), lädt der
  Service das Modell automatisch über die Repository-Strategie nach
  (`TTS_HOME`, ebenfalls in der `hf_cache`-Volume) und startet trotzdem –
  `logger.warning` statt Abbruch. Erst wenn beide Strategien fehlschlagen,
  bleibt der Service nicht ready (`/health` → `ready:false`, `/v1/tts` → `503`).
  - **Sample-Stimmen (Warm-up)**: Das Repository-Download-Layout enthält kein
    `samples/`-Verzeichnis. Der Fallback lädt deshalb zusätzlich alle 8
    Sprach-Samples (`de, en, es, fr, ja, pt, tr, zh-cn`, ca. 0,3–0,4 MB je Datei)
    aus `coqui/XTTS-v2` nach `<modell_dir>/samples/` und löst `TTS_DEFAULT_VOICE`
    dagegen auf. Fehlschläge sind nicht fatal (Rückfall auf Speaker-Namen);
    der normale Prefetch bringt die Samples bereits mit.

### 6. OCR (CareerGraph profile)
Async document OCR with a dedicated worker container (`ocr-worker`).
- **Endpoint**: `POST https://ocr.api.mybister.com/v1/ocr` (UploadFile or `file_url`) – returns a job immediately for larger documents.
- **Status/Download**: `GET https://ocr.api.mybister.com/v1/ocr/status/{job_id}` and `GET https://ocr.api.mybister.com/v1/ocr/download/{job_id}`.
- Deployed in the `careergraph` profile (`make up-careergraph-prod|dev`), production host `ocr.api.mybister.com`.

### 6b. OCR PDF (Node.js, `ocrpdf-service`)
Asynchronous PDF OCR (Tesseract/Poppler/Ghostscript) embedded from the standalone repo `com.mybister.ocr`.
- **Endpoint**: `POST https://ocrpdf.api.mybister.com/ocr` (multipart: `file` + `callbackUrl`) – returns `202 {id}` immediately; the result is delivered as a multipart POST to `callbackUrl`.
- **Health**: `GET https://ocrpdf.api.mybister.com/health` (`{"status":"ok","service":"ocrpdf",...}`, also covered by the `SERVICES` health lists in `tests/`).
- **Prod topology**: `ocrpdf` replicas (default `OCRPDF_REPLICAS=2`) behind the nginx load balancer `ocrpdf-lb` (`least_conn`, `client_max_body_size 48M`); Traefik routes to the LB on port 3000.
- **Dev**: single container `ocrpdf-dev` via path routing `http://localhost/ocrpdf/...`.
- **Config**: `OCRPDF_REPLICAS`, `TEMP_MAX_AGE_HOURS`, `CALLBACK_TIMEOUT_MS`; job artifacts im Named Volume `ocrpdf-temp` (gemountet nach `/app/temp`) – bewusst kein Bind-Mount, weil der Deploy-Runner (`git clean -ffdx`) untracked Verzeichnisse im Workspace löscht.
- **keepOptimized**: `POST /ocr` akzeptiert zusätzlich `-F keepOptimized=true` (oder `?keepOptimized=1`) – behält `{id}-optimized.pdf` im Temp nach Jobende (für manuelle Optimierungs-Läufe ohne `callbackUrl`); alle anderen Job-Dateien werden wie bisher im `finally` gelöscht.

### 7. Extraction & NER
- **Extraction**: `POST https://extraction.api.mybister.com/v1/extract` – extracts structured data (names, phone numbers, …) from text/lines via pluggable extractor strategies (`mode`). Production host `extraction.api.mybister.com`.
- **NER**: `POST https://ner.api.mybister.com/v1/ner` – named entity recognition, async with
  `GET https://ner.api.mybister.com/v1/ner/status/{job_id}` and `GET https://ner.api.mybister.com/v1/ner/download/{job_id}`.

### 8. Resume Parsing (CareerGraph profile)
- **Endpoint**: `POST https://resume.api.mybister.com/v1/resume/extract` – parses CVs (stations, dates, contact data) with an optional NER model (`NER_ENABLED`/`NER_MODEL_ID`).
- Part of the `careergraph` profile alongside `ocr`/`ocr-worker`.

### 9. Metadata
- **Endpoint**: `POST https://metadata.api.mybister.com/metadata` – generates/returns metadata for media files, async with `GET https://metadata.api.mybister.com/metadata/status/{job_id}` and `GET https://metadata.api.mybister.com/metadata/download/{job_id}`.
- Config: `MAX_DOWNLOAD_BYTES`, `DOWNLOAD_TIMEOUT_S`.

### 10. Barcode & QR
- **Barcode detection**: `POST https://barcode.api.mybister.com/v1/barcode` (image upload or URL).
- **Highlight**: `POST https://barcode.api.mybister.com/v1/barcode/highlight` (returns image with high-contrast borders).
- **QR generation**: `GET https://qrcode.api.mybister.com/v1/qrcode?data=...` – renders a QR code as image stream (generation, not detection).

### 11. Food Recognition *(code ready, not yet in compose)*
- **Endpoint**: `POST /food-recognition/v1/detect` – zero-shot food item detection (GoutWatcher component list).
- The service code exists (`food-recognition-service/`), but its compose entries are currently commented out.

### 12. Statusbar *(code ready, not yet in compose)*
- **Endpoint**: `POST /statusbar/v1/statusbar/edit` – server-side status bar image editing (PIL).
- Not wired into `docker-compose.yml` yet (commented out).

### 13. Callback Tester
Simulates a webhook receiver for testing asynchronous ASR callbacks.
- **Endpoint**: `POST https://callback-tester.api.mybister.com/listen`
  (test helper – excluded from the DNS registry, so the CNAME has to be created manually if needed)
- **Features**: 
    - Captures any incoming POST request.
    - Stores the payload and headers as JSON files.
- **List Received**: `GET https://callback-tester.api.mybister.com/list`

### 14. ICS Generator (Node.js, `ics-service`)
Generates iCalendar (`.ics`) files as base64 – event schedules and yearly birthday calendars
(migrated from the standalone `~/icsgenerator` instance).
- **Events**: `POST https://ics.api.mybister.com/v1/generate-ics` with
  `{"timezone": "Europe/Berlin", "events": [{"start": "2026-05-01T10:00:00", "end": "2026-05-01T11:00:00", "summary": "…", "location": "…", "description": "…"}]}`.
  Optional: `prodId`, `name`, `calName`; per event optional `uid`.
- **Birthdays**: `POST https://ics.api.mybister.com/v1/generate-birthday-cal` with
  `{"birthdays": [{"name": "Anna", "date": "1990-07-04"}]}` – all-day events with
  `RRULE:FREQ=YEARLY`. Dates accept ISO (`YYYY-MM-DD`, optional time part), `DD.MM.YYYY`,
  `YYYY/MM/DD` and epoch-milliseconds; anything else (`null`, missing, garbage) is a `400`
  whose message includes the received value.
- **Response**: `{"fileName": "schedule.ics", "mimeType": "text/calendar", "data": "<base64>"}`.
  Invalid payloads return JSON `400` (`{"error": "…"}`).
- **Tolerant mode**: with `"skip_invalid": true` (either endpoint) invalid entries are dropped
  instead of failing; the response then contains `"skipped": <n>`.
- **Health**: `GET https://ics.api.mybister.com/health` (free of the API key, like every service).
- **Prod**: host `ics.api.mybister.com` on **b02** (`tools/service_registry.json`), Traefik
  ForwardAuth on all routes except `/health`.
- **Dev**: path routing `http://localhost/ics/...` (container `ics-dev`, image `ics:local`).
- **Config**: `ICS_MAX_EVENTS`, `ICS_MAX_BIRTHDAYS` (both default 2000, payload caps).

### 15. Crawler (Node.js, `crawler-service`)
Discovers and fetches job postings from company career pages for the CareerGraph
Recruiting Intelligence platform (stateless, no database).
- **Crawl**: `POST https://crawler.api.mybister.com/v1/crawl` with a `CrawlTask`
  (`{"task_id", "callback_url", "career_source": {"career_url", "adapter_type", …}}`) →
  `202 {"task_id", "status": "accepted"}`; the run happens asynchronously and the
  `CrawlResult` is POSTed to the signed `callback_url`. Re-submitting the same `task_id`
  is idempotent (answer `202`, no second run).
- **Status**: `GET https://crawler.api.mybister.com/v1/crawl/<task_id>` →
  `processing | delivered | failed`, `404` for unknown ids (the task store is in-memory,
  so state does not survive a restart).
- **Detect**: `POST https://crawler.api.mybister.com/v1/detect` with `{"url"}` → detected
  ATS adapter. Invalid/blocked URLs (non-http, private/loopback/metadata targets) return
  `400 {"error": "invalid url", "errors": [...]}` before any request is made.
- **Adapters**: `greenhouse`, `lever`, `personio`, `taleo`, `generic_jsonld`, `generic_html`
  (list/detail) and `generic_playwright` (JavaScript-heavy pages, lazy). Every job is
  validated against `crawler-service/contracts/unified-job.v1.schema.json` before delivery.
- **Sitemap discovery**: for portals whose list pages are empty SPAs (e.g.
  `jobs.mercedes-benz.com`, Nuxt with `ssr:false`), the generic adapters discover detail
  URLs via the portal sitemap instead of scraping the list page: `robots.txt`
  `Sitemap:` hint → sitemap index → sub-sitemaps → detail pages (SSR, JSON-LD parsed
  by `generic_jsonld`). Configure in `adapter_config`:
  - `sitemap`: `true` (resolve via robots.txt hint, fallback `/sitemap.xml`) or an
    explicit sitemap URL; the path also activates automatically when `career_url` ends
    in `.xml`.
  - `max_jobs`: per-run cap (default 50, hard cap 1000) – the sitemap is sorted
    deterministically by `loc`.
  - `seen_urls`: URLs already crawled in earlier runs (the `original_url` values of
    previous results). Filtered out before `max_jobs`, so **multiple runs jointly
    cover the full set** (the service itself stays stateless).
  - `sitemap_url_pattern`: optional regex to skip non-job sitemap entries
    (home/category pages); entries without a `JobPosting` are skipped silently anyway.
  - Example (Mercedes-Benz): `{"career_url": "https://jobs.mercedes-benz.com/de",
    "adapter_type": "generic_jsonld", "adapter_config": {"sitemap": true}}`. Note the
    run time: ~1 req/s rate limit ⇒ a full pass over ~950 detail pages takes ~16 min
    and blocks the (sequential) task queue – prefer fewer, larger runs over many small ones.
- **Detect**: detects JS apps (React/Angular/`__nuxt`), career URLs whose keyword is a
  hostname label (`jobs.…`), and treats an `Sitemap:` hint in `robots.txt` as a discovery
  signal (`generic_jsonld` at 0.4) – for `https://jobs.mercedes-benz.com/` this yields
  `adapter_type: generic_jsonld` instead of `null`.
- **Robustness**: SSRF guard (including per-redirect and DNS checks), `robots.txt` per
  host, per-domain rate limiting, retries with backoff, response size cap, conditional
  requests via `known_etags`, optional content-addressable artifact upload to S3.
- **Health**: `GET https://crawler.api.mybister.com/health` (free of the API key, like every
  service) – reports the available adapter types.
- **Prod**: host `crawler.api.mybister.com` on **b02** (`tools/service_registry.json`),
  Traefik ForwardAuth on all routes except `/health`.
- **Dev**: path routing `http://localhost/crawler/...` (container `crawler-dev`,
  image `crawler:local`).
- **Config**: `RATE_LIMIT_PER_DOMAIN` (default 1 req/s), `USER_AGENT`,
  `PLAYWRIGHT_ENABLED` (default `true`), `ARTIFACT_PREFIX`, `S3_ENDPOINT`/`S3_BUCKET`/
  `S3_REGION`/`S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY` (empty = no artifact upload).
- **Scaling**: the task queue and task map live in process memory – run **exactly one**
  replica (`crawler` has no `--scale` in the Makefile on purpose).
- **Tests**: 200 Vitest unit tests without network dependency
  (`cd crawler-service && npm test`); E2E health/validation tests in `tests/test_services.py`.

### 16. Image Convert (Node.js, `imageconvert-service`)
Server-side image conversion with [sharp](https://sharp.pixelplumbing.com/) – clients never need
ImageMagick or a local toolchain. Migrated from the standalone repo `chbister/image-convert`
(2026-12-08; the old instance ran as a separate container on b02).
- **Convert**: `POST https://imageconvert.api.mybister.com/v1/convert` – multipart upload, the
  file field may be `file` **or** `image` (legacy name from the old instance). The converted
  image comes back as a binary stream, not as JSON.
- **Params** (multipart field *or* query string): `format` (`jpeg` default | `png` | `webp`),
  `quality` (integer 1–100, default 80; ignored for the lossless `png`).
- **Response headers**: `Content-Disposition` (download name), `X-Original-Name`,
  `X-Output-Format`, `X-Output-Width`, `X-Output-Height`, `X-Output-Bytes`.
- **Errors**: `400` (no file / unknown `format` / invalid `quality` / unreadable image /
  HEIC input), `413` (upload above `IMAGECONVERT_MAX_UPLOAD_BYTES`), `500`.
- **Health**: `GET https://imageconvert.api.mybister.com/health` (free of the API key, like
  every service).
- **Prod**: host `imageconvert.api.mybister.com` on **b02** (`tools/service_registry.json`),
  Traefik ForwardAuth on all routes except `/health`.
- **Dev**: path routing `http://localhost/imageconvert/...` (container `imageconvert-dev`,
  image `imageconvert:local`).
- **Config**: `IMAGECONVERT_MAX_UPLOAD_BYTES` (default 26214400 = 25 MB),
  `IMAGECONVERT_MAX_PIXELS` (default 50000000, Decompression-Bomb guard),
  `IMAGECONVERT_QUALITY_DEFAULT` (default 80).
- **Input formats**: everything the prebuilt sharp binary reads – PNG, JPEG, WebP, GIF, AVIF,
  TIFF, SVG. **HEIC/HEVC is *not* supported** (the prebuilt binary ships no HEVC decoder) and
  is rejected with a `400` plus a hint to convert first.
- **Stateless**: uploads live only in memory – no volume, no temp-file cleanup, safe to scale.
- **Tests**: E2E health/conversion/validation tests in `tests/test_services.py`
  (marker `service("imageconvert")`); Bruno collection `_bruno/imageconvert/`.

### 17. HTML to PDF (Node.js, `html2pdf-service`)
HTML → PDF with [Playwright/Chromium](https://playwright.dev/) – the same base technology the
suite already uses in `crawler-service` and `browseric-service`. Migrated from the standalone
container `html2pdf` (image `html2pdf-playwright-service`, built locally on b02, no
Traefik/registry/DNS/monitoring).
- **Convert**: `POST https://html2pdf.api.mybister.com/v1/convert` – the HTML comes as a **raw
  text body** (`text/plain`, the contract of the old instance, used by n8n) or as JSON
  `{"html": "..."}`. The PDF comes back as a binary stream (`application/pdf`,
  `Content-Disposition: attachment; filename="output.pdf"`).
- **Rendering**: A4, `printBackground`, header/footer with page `x / y` and the creation date
  (identical to the old instance). One Chromium process is reused across requests
  (`HTML2PDF_CONCURRENCY` parallel pages, default 2) instead of launching a browser per request.
- **Errors**: `400` (empty body / invalid JSON), `413` (body above `HTML2PDF_MAX_BODY_BYTES`),
  `504` (rendering slower than `HTML2PDF_TIMEOUT_MS`), `500`.
- **Health**: `GET https://html2pdf.api.mybister.com/health` (free of the API key).
- **Prod**: host `html2pdf.api.mybister.com` on **b02** (`tools/service_registry.json`),
  Traefik ForwardAuth on all routes except `/health`.
- **Dev**: path routing `http://localhost/html2pdf/...` (container `html2pdf-dev`,
  image `html2pdf:local`).
- **Config**: `HTML2PDF_MAX_BODY_BYTES` (default 5242880 = 5 MB), `HTML2PDF_TIMEOUT_MS`
  (default 30000), `HTML2PDF_CONCURRENCY` (default 2).
- **Consumers**: n8n workflows "SVM Turnierteilnehmer und Zahlungen Workflow" and
  "Webuntis RKRS Laslo Hausaufgaben" (switched 2026-12-10 to
  `https://html2pdf.api.mybister.com/v1/convert` + `X-API-Key`, credential
  `myb-suite-api-key`).
- **Tests**: E2E tests in `tests/test_services.py` (marker `service("html2pdf")`);
  Bruno collection `_bruno/html2pdf/`.

### 18. Audio Split (Node.js, `audiosplit-service`)
Chapter-based audio splitting with ffmpeg – the audio is cut into one file per chapter and can
be fetched individually or as a zip. Migrated from the standalone container `mybblinkist`
(image `mybblinkist-audio-processor`, built locally on b02, no Traefik/registry/DNS/monitoring).
- **Split**: `POST https://audiosplit.api.mybister.com/v1/split` – multipart with `file` and
  `chapters` (JSON string `[{"startTime": 0, "duration": 12.5, "filename": "book-chapter-01.mp3"}]`).
  Response: `{"fileId": "...", "files": [{"fileName": "...", "url": "/v1/chunks/<fileId>/<fileName>"}]}`.
- **Download**: `GET /v1/chunks/{fileId}` (JSON list), `GET /v1/chunks/{fileId}/zip` (all chunks
  as zip), `GET /v1/chunks/{fileId}/{fileName}` (single chunk).
- **Not stateless**: chunks live in the volume `audiosplit_data`; expired entries are removed
  after `AUDIOSPLIT_TTL_HOURS` (default 24 h, `0` disables the cleanup).
- **Errors**: `400` (no file / invalid chapters JSON / invalid chapter field), `404` (unknown
  `fileId` or chunk), `413` (upload above `AUDIOSPLIT_MAX_UPLOAD_BYTES`), `500`.
- **Auth**: Traefik ForwardAuth only (`X-API-Key`) – unlike the old instance, which checked the
  key itself inside the service.
- **Prod**: host `audiosplit.api.mybister.com` on **b02**; **Dev**: `http://localhost/audiosplit/...`
  (container `audiosplit-dev`, image `audiosplit:local`).
- **Config**: `AUDIOSPLIT_UPLOAD_DIR` (default `/data/uploads`), `AUDIOSPLIT_MAX_UPLOAD_BYTES`
  (default 536870912 = 512 MB), `AUDIOSPLIT_TTL_HOURS` (default 24).
- **Consumers**: `blinkist-chrome-plugin` (switched 2026-12-10 to
  `https://audiosplit.api.mybister.com/v1/*`, commit `d39061a`; the extension needs the
  suite API key stored as `storedMybApiKey`).
- **Tests**: E2E tests incl. a real split in `tests/test_services.py`
  (marker `service("audiosplit")`); Bruno collection `_bruno/audiosplit/`.

---

### 19. Ollama (local LLM inference) + Open WebUI (chat)

CPU-only inference on **b03** (no GPU on b01–b03) with a small chat model
(`qwen2.5:3b`, ~2 GB) plus `nomic-embed-text` for embeddings. Two surfaces with
**deliberately different auth**:

- **API** `https://ollama.api.mybister.com` – Traefik ForwardAuth (`X-API-Key`),
  like every other suite service. `GET /health` is public (own router,
  priority 100); Ollama has no `/health` endpoint, so Traefik rewrites the path
  to `/api/version` (`replacePath` middleware).
  - `GET /api/tags` (installed models), `POST /api/chat`, `POST /api/embeddings`,
    `POST /api/generate` – all behind the API key.
  - **No host port**: Ollama is reachable only via Traefik and internally over
    `http://ollama:11434` (network `app`).
- **Web UI** `https://chat.api.mybister.com` – Open WebUI, protected **only by
  its own login** (first account becomes admin, then `ENABLE_SIGNUP=false` and
  `DEFAULT_USER_ROLE=pending`), plus a Traefik `rateLimit` on the router as
  brute-force protection. No ForwardAuth in front of the UI.
  - Internally calls the model API via `OLLAMA_BASE_URL=http://ollama:11434`.
  - State (users, chats, uploads) lives in the volume `open_webui_data`;
    `WEBUI_SECRET_KEY` **must** be set in the host env, otherwise every user is
    logged out on container restart.
- **Memory guardrails**: `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`,
  `OLLAMA_KEEP_ALIVE=5m` (model unloads after idle) keep the footprint bounded
  – b03 also runs other services.
- **Models**: one-time prefetch on the host, `make prefetch-ollama PROFILE=prod`
  (~2.3 GB into the `ollama_models` volume); dev: `PROFILE=dev` (container `ollama-dev`).
- **Prod**: `ollama.api.mybister.com` + `chat.api.mybister.com` on **b03**
  (containers `ollama`, `chat`); **Dev**: `http://localhost/ollama/...`
  (container `ollama-dev`, path routing, no auth).
- **Config**: `OLLAMA_KEEP_ALIVE`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_LOADED_MODELS`,
  `OLLAMA_MAX_QUEUE`, `OLLAMA_CHAT_MODEL`, `OLLAMA_EMBEDDINGS_MODEL`,
  `OPEN_WEBUI_ENABLE_SIGNUP`, `OPEN_WEBUI_DEFAULT_USER_ROLE`,
  `CHAT_RATELIMIT_AVERAGE`/`CHAT_RATELIMIT_BURST`, `WEBUI_SECRET_KEY`
  (host env only, see `.env.example`).
- **Tests**: E2E in `tests/test_services.py` (marker `service("ollama")` – the
  chat test skips when no model is installed); Bruno collection `_bruno/ollama/`.
- **Not yet**: consumers such as `com.itsforfinn.apps` (RAG) still point at a
  local Ollama – switching them to `https://ollama.api.mybister.com` + API key
  is a separate change in that repo (see ADR-006 in the DevLab workspace).

---

## 🔄 Correlations & Relations

1.  **Environment Separation**: The project uses Docker Compose **profiles** (`prod` vs `dev`). 
    - `prod`: Stable models, optimized logging, no code mounts.
    - `dev`: Live-reloading enabled, debug logging, local code mounting for rapid development.
2.  **Internal Networking**: Services communicate over a shared `edge` network (for Traefik) and a private `app` network using DNS aliases (e.g., `asr-tiny-link`).
3.  **Resource Sharing**: All ASR and Analysis services share a common Hugging Face cache (`hf_cache`) and CTranslate2 cache (`ct2_cache`) to prevent redundant model downloads.
4.  **Async Orchestration**: ASR services use a `ProcessPoolExecutor` to handle heavy CPU tasks without blocking the web workers, while the `debug-processor` uses `asyncio` to call multiple analysis models simultaneously.

---

## 🚦 Getting Started

### Prerequisites
- **OrbStack** (recommended for macOS) or **Docker Desktop**.
- If using OrbStack, ensure the Docker command is available in your shell.

### Profiles
| Profile                                | Services                                                                    |
|----------------------------------------|-----------------------------------------------------------------------------|
| `prod` / `dev`                         | Main suite (ASR, diarization, analysis, processor, TTS, OCR, conversion, …) |
| `careergraph-prod` / `careergraph-dev` | CareerGraph subset: `ocr`, `ocr-worker`, `resume`                           |
| `kickfriends-prod` / `kickfriends-dev` | Kickfriends subset                                                          |

### Development Mode
```bash
make up-dev
```

To build and run a **single service** instead of the whole suite (Traefik-Dev
plus one container – handy for `make test-service`):

```bash
make dev-service SERVICE=imageconvert      # → http://localhost/imageconvert/health
make dev-service-stop SERVICE=imageconvert
```

See `make help` for the full list of shortcuts (tests, service registry,
Hetzner DNS).

### Production Mode
```bash
make up-prod
```

On the production hosts (`b01`/`b02`/`b03`) the deployment is
**registry-driven**: the workflow *Deploy to self-hosted runners* starts
exactly the services assigned to a host in `tools/service_registry.json`
(`services` + `components`, `host` field; `tools/deploy_targets.py` computes
the list). It runs automatically after image builds on `main` (all three
hosts) and can be triggered manually per runner – optionally with `prune` to
stop services that are no longer assigned to that runner.

### CareerGraph / Kickfriends
```bash
make up-careergraph-prod   # or up-careergraph-dev, up-kickfriends-prod, ...
```

### Checking Status
Each service has a `/health` endpoint that returns the **hostname/container ID**, which is useful for verifying load balancing or gateway routing.

---

## 🔗 DNS Management (Hetzner CNAMEs)

Every independently deployable service gets a CNAME
`<service-id>.api.mybister.com → <host>.mybister.com.` in the Hetzner Cloud
DNS zone `mybister.com` (CNAME values are written absolute, i.e. with a
trailing dot; existing records missing that dot are reported as diverging
and normalized with `--force`). The repo ships a small CLI/library for that:

```bash
export HETZNER_API_TOKEN="..."            # Hetzner Cloud API token (Read & Write)

python -m tools.hetzner_dns list                    # show current CNAMEs
python -m tools.hetzner_dns list --sort host        # … grouped by target host
python -m tools.hetzner_dns sync                    # dry-run: reconcile to the registry hosts
python -m tools.hetzner_dns sync --apply            # write the planned distribution
python -m tools.hetzner_dns bulk --host b03         # dry-run: plan all services
python -m tools.hetzner_dns bulk --host b03 --apply # create missing CNAMEs
python -m tools.hetzner_dns set asr-small b02 --apply
python -m tools.hetzner_dns get asr-small
```

The same operations are available as Makefile shortcuts – they pick the
project venv, load `.env` automatically (an exported `HETZNER_API_TOKEN`
wins) and fail with a clear hint when the token is missing. Everything
without `-apply` is a dry-run:

```bash
make registry                                     # service registry (no API/token)
make dns DNS_ARGS="--sort host"                   # show all CNAMEs
make dns-set SERVICE=asr-small HOST=b02           # dry-run
make dns-apply SERVICE=asr-small HOST=b02         # write
make dns-bulk HOST=b03                            # dry-run, all services of a host
make dns-bulk-apply HOST=b03                      # write
make dns-sync-apply                              # reconcile zone with the registry
make deploy-targets HOST=b02                      # compose services of a host
```

`set` and `bulk` are dry-runs by default; diverging CNAMEs are only
overwritten in bulk with an explicit `--force`. The central service list
lives in `tools/service_registry.json` and is reused by the tool; its
`host` field assigns every service to its target host in the deployment
distribution (b01/b02/b03) and drives both the `EXPECTED` column in `list`,
the `sync` command and the registry-driven deployment (see below).
Full documentation (config, exit codes, JSON output, Python API,
GitHub Actions): **[docs/hetzner-dns.md](docs/hetzner-dns.md)**.

---

## 📈 Error-Tracking (GlitchTip)

Alle Services melden Exceptions und Performance-Traces an die selbst gehostete
GlitchTip-Instanz (<https://glitchtip.mybister.com>, Sentry-kompatibel):
konfiguriert über `SENTRY_DSN` in der `.env` – **leer = Tracking aus**,
alle weiteren `SENTRY_*`-Variablen sind optional. Vollständige Beschreibung
(Env-Vars, Background-Jobs, Docker-Layer, Verifikation, Datenschutz):
**[docs/glitchtip.md](docs/glitchtip.md)**.

---

## 🍎 Local GPU Runs (no Docker)

> **Step-by-step guide (German):** [docs/transkription-anleitung.md](docs/transkription-anleitung.md)
> – complete walkthrough from audio file to speaker protocol, incl. timing measurements.

Docker on macOS has no GPU access, so the GPU-capable endpoints are started directly on the host.
Only Python libraries and models are required – no additional applications (ffmpeg stays in the
`convert` container).

### One-time setup
```bash
pip install -r requirements-local.txt   # pyannote 3.3.1 (Docker parity) + mlx-whisper
pip install python-ulid pytest          # if not already present in the venv
```
Models are downloaded lazily on first use (Whisper via mlx-community, pyannote 3.1 via HF_TOKEN).

### Start services (one terminal each)
```bash
make local-asr           # POST /v1/asr + /v1/asr/gpu        → http://127.0.0.1:8100
make local-diarization   # POST /v1/speaker-check + /v1/diarize → http://127.0.0.1:8101
make local-debug-processor     # POST /v1/process + /v1/transcript   → http://127.0.0.1:8102
```

### End-to-end example (audio → speaker protocol)
```bash
# 1) Transkription auf der Apple-GPU
curl -X POST http://127.0.0.1:8100/v1/asr/gpu \
  -F "file=@meeting.m4a" -F "language=de" -F "word_timestamps=false" -o asr.json

# 2) Sprecher-Zeitlinie
curl -X POST http://127.0.0.1:8101/v1/diarize \
  -F "file=@meeting.m4a" -o diar.json

# 3) Merge zum Protokoll
curl -X POST http://127.0.0.1:8102/v1/transcript \
  -H "Content-Type: application/json" \
  -d "{\"asr_result\": $(cat asr.json), \"diarization\": $(cat diar.json),
       \"speaker_names\": {\"SPEAKER_00\": \"Anna\"}, \"format\": \"text\"}"
```

### Notes
- **GPU**: Only `mlx-whisper` uses the Apple GPU; `faster-whisper`/ctranslate2 is CPU-only on macOS.
  Diarization runs on CPU (MPS is supported but slower for pyannote).
- **ffmpeg**: Not installed on the host. The GPU endpoints decode audio via `soundfile`/`PyAV`
  (bundled ffmpeg libs). For converting files, use the `convert` container.
- **Docker parity**: `requirements-local.txt` pins the same pyannote/torch versions as
  `diarization-service/requirements.txt`, so local and container results match.
- **Docker vs. local**: `/v1/asr/gpu` also exists in the container and returns a clear error there
  (mlx-whisper is intentionally not part of the Docker image).
