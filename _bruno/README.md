# Bruno-Collection – API-Services

Test-Requests für alle Endpoints der Microservices in diesem Repo.
Gültig für **Bruno ≥ 4.x** (getestet mit Bruno.app 4.3.0 und `npx @usebruno/cli@4.3.0`).

## Struktur

```
_bruno/
├── bruno.json              Collection-Definition
├── collection.bru          Collection-Auth: Header X-API-Key = {{API_KEY}}
├── .env / .env.example     Secrets (API_KEY, ...) – .env ist gitignored
├── environments/
│   ├── local.bru           Dev: http://localhost/<service-id>/...   (make up-dev)
│   ├── api.mybister.com.bru  Prod: https://<service-id>.api.mybister.com (+ X-API-Key)
│   └── ask.vereinstalk.de.bru  Legacy (nur baseUrl)
├── assets/                 Testdateien (Pfade in den Requests sind relativ zu diesem Ordner)
├── asr/ … transcript/      je Ordner = ein Service, je Datei = ein Endpoint
├── local-gpu/              nur ohne Docker (make local-asr / -diarization / -debug-processor)
└── _obsolete_/             alte flache Requests (Referenz, nicht mehr genutzt)
```

Pro Service liegen typischerweise `health`, der Haupt-Endpoint und – bei async Services –
`status`/`download`-Requests.

## Antwort-Konvention: job_id

Alle job-basierten Services (asr, diarization, ner, ocr, metadata, media) tragen die
`job_id` additiv als Key im Ergebnis-Objekt – synchron erzeugte Antworten ebenfalls
(die Sync-Antwort speichert das Ergebnis zusätzlich als Job, `status`/`download`
funktionieren dadurch auch dafür):

- `download`-Antworten: `expect(body).to.have.property("job_id")`
- `status`-Antworten: `body.result.job_id == body.job_id`
- Fehlerantworten (`detail`): `{"job_id": ..., "error": ...}`, sofern eine id existiert

Der `transcript-service` ist synchron und speichert keine eigenen Jobs; seine Antwort
trägt die beiden Quell-IDs als `asr_job_id` / `diarize_job_id` (bei `format=text`
als `X-Asr-Job-Id` / `X-Diarize-Job-Id`-Header).

## Umgebungen

| Umgebung | Base-URLs | Auth |
|---|---|---|
| `local` | `http://localhost/<service-id>` (Traefik-Dev, Pfad-Routing, `make up-dev`) | kein Key nötig (Header wird trotzdem mitgesendet) |
| `api.mybister.com` | `https://<service-id>.api.mybister.com` | `X-API-Key: {{API_KEY}}` aus `_bruno/.env` |
| `ask.vereinstalk.de` | nur `baseUrl` | derselbe Collection-Key |

In Bruno oben rechts die Umgebung wählen. Für die Umgebung `local` gibt es zusätzlich
`callbackBaseUrl = http://host.docker.internal/callback-tester`, damit Container ihren
Webhook über den Host-Traefik erreichen können.

> **Prod-Regel (AGENTS.md):** gegen `*.api.mybister.com` bitte nur `GET /health` testen.
> Alle anderen Produktiv-Requests sind vom Nutzer anzuordnen – der ForwardAuth-Bann
> (`MAX_FAILED=2`, 24 h) sperrt sonst die ganze IP für alle geschützten Routen.

## Async-Job-Fluss (asr, diarization, ner, metadata, ocr, ocrpdf)

Requests mit `force_async=true` (bzw. `callback_url`) antworten mit `202 + job_id`.
Ein `script:post-response`-Block speichert die id automatisch in einer Umgebungsvariable,
danach in Ruhe `status` und `download` ausführen:

| Variable | Gefüllt von |
|---|---|
| `jobIdAsr` | `asr/asr async` |
| `jobIdSpeaker` | `diarization/speaker-check async` |
| `jobIdDiar` | `diarization/diarize async` |
| `jobIdOcr` | `ocr/ocr upload` (ist immer async) |
| `jobIdOcrPdf` | `ocrpdf/ocr callback` (nur Referenz – Ergebnis kommt per Callback) |
| `jobIdNer` | `ner/ner async` |
| `jobIdMetadata` | `metadata/metadata async` |

Ohne diesen Auflauf antworten `status`/`download` mit `404`.

## Sprecher-Protokoll (transcript)

`transcript/transcript json` und `transcript/transcript text` holen nach einem
ASR-Lauf (`jobIdAsr`) und einem Diarize-Lauf (`jobIdDiar`) beide `download`-Endpunkte
ab und fusionieren sie zu einem Sprecher-Protokoll:

```
POST /v1/transcript  { asr_download_url, diarize_download_url, speaker_names?, format? }
```

## Ollama (`ollama/`)

| Request | Auth | Hinweis |
|---|---|---|
| `GET /health` | ohne Key | Traefik-Rewrite auf `/api/version` (Ollama kennt kein `/health`) |
| `GET /api/tags` | X-API-Key | installierte Modelle (leer ohne `make prefetch-ollama`) |
| `POST /api/chat` | X-API-Key | braucht `ollamaChatModel` (Standard `qwen2.5:3b`), Timeout 120 s |

Gegen Prod nur `GET /health` ausführen (AGENTS.md); der Chat-Request lädt auf CPU
mehrere hundert MB RAM und ist vom Nutzer anzuordnen. Die Web-UI unter
`https://chat.api.mybister.com` hat einen eigenen Login und ist hier nicht Teil
der Collection.

## Assets

| Datei | Verwendung |
|---|---|
| `assets/sample-speech.wav` | ASR, Diarization, Convert, Metadata, Statusbar-Tests |
| `assets/sample-ref-voice.wav` | TTS-Voice-Cloning (`referenceAudio`) |
| `assets/sample.ssml` | TTS-Dokument (muss auf `.ssml` oder `.pdf` enden) |
| `assets/sample.pdf` | OCR-PDF, OCR-PDF-Service, TTS |
| `assets/ocr_test.png` | OCR, Food-Detection, Statusbar, Image-Convert (Kopie aus `tests/data/`) |
| `assets/qr_test.png` | Barcode-Detection (Kopie aus `tests/data/`) |
| `assets/split_test.mp3` | Audio-Split-Kapitelfixtures (Kopie aus `tests/data/`) |

Pfade werden relativ zum Collection-Root aufgeloest (`@file(assets/...)`).
Falls die App-Version einen Dateipfad anders aufloest, in den betroffenen Requests
durch einen absoluten Pfad ersetzen.

## Nicht deployte Services

`asr-vibevoice`, `food-recognition` und `statusbar` sind **nicht** in `docker-compose.yml`
(`tools/service_registry.json` → `excluded`) bzw. auskommentiert – deren Requests
antworten mit `404`, solange nichts manuell gestartet wird. Ebenso `local-gpu/*`,
solange `make local-asr` / `local-diarization` / `local-debug-processor` nicht laufen.

## Ausführung per CLI

```bash
cd _bruno
npx @usebruno/cli run -r sentiment --env local      # einen Ordner rekursiv
npx @usebruno/cli run -r . --env local --tests-only # nur Requests mit Tests
npx @usebruno/cli run "ocr/ocr upload.bru" --env local
```

Hinweis: `bru run -r .` nimmt auch `_obsolete_/` mit – besser die Ordner namentlich nennen.
