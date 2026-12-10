import os from 'os';
import path from 'path';
import fs from 'fs';
import crypto from 'crypto';
import express from 'express';
import multer from 'multer';
import * as Sentry from '@sentry/node';
import {
  splitAudioByChapters,
  createChunksZipStream,
  getChunkFiles,
  chunkDirFor,
} from './chaptersplitter.js';

// --- GlitchTip (Sentry-kompat): Errors + Traces -----------------------------
// Nur aktiv, wenn SENTRY_DSN gesetzt ist (siehe .env.example / docker-compose).
if (process.env.SENTRY_DSN) {
  Sentry.init({
    dsn: process.env.SENTRY_DSN,
    environment: process.env.SENTRY_ENVIRONMENT || 'dev',
    release: process.env.SENTRY_RELEASE || undefined,
    tracesSampleRate: Number(process.env.SENTRY_TRACES_SAMPLE_RATE ?? 0.1),
  });
  Sentry.setTag('service', 'audiosplit');
}

const app = express();
const PORT = process.env.PORT || 3000;

// --- Konfiguration ----------------------------------------------------------
// Uploads und Chunks liegen im Volume (docker-compose: audiosplit_data) –
// anders als imageconvert ist dieser Dienst bewusst NICHT stateless.
const UPLOAD_DIR = path.resolve(process.env.AUDIOSPLIT_UPLOAD_DIR || path.join(process.cwd(), 'uploads'));
const MAX_UPLOAD_BYTES = Number(process.env.AUDIOSPLIT_MAX_UPLOAD_BYTES ?? 512 * 1024 * 1024);
// Chunks/Uploads werden nach Ablauf der TTL entfernt (0 = nie).
const TTL_HOURS = Number(process.env.AUDIOSPLIT_TTL_HOURS ?? 24);

fs.mkdirSync(UPLOAD_DIR, { recursive: true });

const upload = multer({
  storage: multer.diskStorage({
    destination: (req, file, cb) => cb(null, UPLOAD_DIR),
    // Eigenname statt Multer-Zufallsnamen: daraus wird die fileId (URL-sicher).
    filename: (req, file, cb) => cb(null, `upload-${crypto.randomBytes(8).toString('hex')}`),
  }),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
    fields: 10,
  },
});

app.use(express.json());

// --- Hilfsfunktionen --------------------------------------------------------

function badRequest(res, message) {
  return res.status(400).json({ error: message });
}

// URL-sichere fileId (Pfad-Trenner und Punkte wuerden sonst erlauben,
// aus der ID einen beliebigen Pfad zu bauen).
function isValidId(id) {
  return typeof id === 'string' && /^[A-Za-z0-9_-]{1,64}$/.test(id);
}

// Chunk-Dateiname: nur der Basename, keine Pfad-Trenner, keine versteckten
// Dateien. Der Alt-Service hat den Namen unveraendert aus dem Request
// uebernommen (Pfad-Traveral-Risiko) – hier wird deshalb bereinigt.
function safeChunkName(name) {
  if (typeof name !== 'string') return null;
  const base = path.basename(name.trim());
  const cleaned = base.replace(/[^\w.\-]+/g, '_').replace(/^[.\-_]+/, '');
  if (cleaned === '' || cleaned.length > 150) return null;
  return cleaned;
}

function chunkUrl(fileId, fileName) {
  return `/v1/chunks/${fileId}/${encodeURIComponent(fileName)}`;
}

// Kapitel-Array validieren und bereinigen. Erwartet wird das Format der
// Alt-Instanz: [{startTime, duration, filename}].
function parseChapters(raw) {
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    return { error: 'Invalid chapters JSON' };
  }
  if (!Array.isArray(parsed) || parsed.length === 0) {
    return { error: 'chapters must be a non-empty array' };
  }

  const chapters = [];
  for (const [index, chapter] of parsed.entries()) {
    const startTime = Number(chapter?.startTime);
    const duration = Number(chapter?.duration);
    const filename = safeChunkName(chapter?.filename);

    if (!Number.isFinite(startTime) || startTime < 0) {
      return { error: `chapter ${index}: startTime must be a number >= 0` };
    }
    if (!Number.isFinite(duration) || duration <= 0) {
      return { error: `chapter ${index}: duration must be a number > 0` };
    }
    if (!filename) {
      return { error: `chapter ${index}: filename is missing or invalid` };
    }
    chapters.push({ startTime, duration, filename });
  }
  return { chapters };
}

function listChunkFiles(fileId) {
  return getChunkFiles(UPLOAD_DIR, fileId).map((fileName) => ({
    fileName,
    url: chunkUrl(fileId, fileName),
  }));
}

// --- Routen -----------------------------------------------------------------

// Kurzbeschreibung des Dienstes (analog ics-service/imageconvert).
app.get('/', (req, res) => {
  res.send(`Audio splitter service running on ${os.hostname()}`);
});

// Health-Check analog zu den anderen apiservices (tests/test_services.py).
// Ueber Traefik ohne API-Key erreichbar (eigener Router, priority 100).
app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'audiosplit',
    hostname: os.hostname(),
    datetime: new Date().toISOString(),
    upload_dir: UPLOAD_DIR,
  });
});

// POST /v1/split: multipart (Feld "file" + "chapters" als JSON-String) ->
// Kapitel-Chunks. Antwort JSON: {fileId, files:[{fileName, url}]}.
// Auth uebernimmt vorgelagertes Traefik-ForwardAuth (X-API-Key) – der
// Alt-Service hat den Key selbst geprueft.
app.post('/v1/split', upload.single('file'), async (req, res) => {
  if (!req.file) {
    return badRequest(res, 'No file uploaded (multipart field "file")');
  }

  const fileId = path.basename(req.file.filename);
  const { chapters, error } = parseChapters(req.body?.chapters);
  if (error) {
    fs.promises.unlink(req.file.path).catch(() => {});
    return badRequest(res, error);
  }

  try {
    await splitAudioByChapters(req.file.path, chapters, UPLOAD_DIR, fileId);
    // Quelldatei nur nach erfolgreichem Split loeschen (Alt-Verhalten).
    await fs.promises.unlink(req.file.path);

    return res.json({
      message: 'Audio split complete',
      fileId,
      files: listChunkFiles(fileId),
    });
  } catch (err) {
    console.error('Error splitting audio:', err);
    Sentry.captureException(err);
    return res.status(500).json({ error: 'Failed to process audio' });
  }
});

// GET /v1/chunks/:id – JSON-Liste der Chunks (ohne ZIP).
app.get('/v1/chunks/:id', (req, res) => {
  const { id } = req.params;
  if (!isValidId(id) || !fs.existsSync(chunkDirFor(UPLOAD_DIR, id))) {
    return res.status(404).json({ error: 'Chunks folder not found' });
  }
  return res.json({ files: listChunkFiles(id) });
});

// GET /v1/chunks/:id/zip – alle Chunks als ZIP-Stream.
app.get('/v1/chunks/:id/zip', async (req, res) => {
  const { id } = req.params;
  if (!isValidId(id) || !fs.existsSync(chunkDirFor(UPLOAD_DIR, id))) {
    return res.status(404).json({ error: 'Chunks folder not found' });
  }

  res.setHeader('Content-Disposition', `attachment; filename="${id}_chunks.zip"`);
  res.setHeader('Content-Type', 'application/zip');

  try {
    await createChunksZipStream(UPLOAD_DIR, id, res);
    return res.end();
  } catch (err) {
    console.error(`Error creating zip for ${id}:`, err.message);
    Sentry.captureException(err);
    // Header sind schon raus – Status ist dann nur noch im Log sichtbar.
    return res.end();
  }
});

// GET /v1/chunks/:id/:filename – einzelner Chunk als Download.
app.get('/v1/chunks/:id/:filename', (req, res) => {
  const { id, filename } = req.params;
  if (!isValidId(id) || !filename || path.basename(filename) !== filename) {
    return res.status(404).json({ error: 'File not found' });
  }

  const filePath = path.join(chunkDirFor(UPLOAD_DIR, id), filename);
  if (!fs.existsSync(filePath)) {
    return res.status(404).json({ error: 'File not found' });
  }
  return res.download(filePath, filename);
});

// --- TTL-Bereinigung --------------------------------------------------------
// Chunks und nicht verbrauchte Uploads verfaellen (Alt-Service hat nie
// aufgeraeumt – der Ordner wuchs unbegrenzt).
if (TTL_HOURS > 0) {
  const ttlMs = TTL_HOURS * 60 * 60 * 1000;

  async function cleanupExpired() {
    let entries = [];
    try {
      entries = await fs.promises.readdir(UPLOAD_DIR);
    } catch (err) {
      console.error('cleanup: cannot read upload dir:', err.message);
      return;
    }

    const now = Date.now();
    for (const entry of entries) {
      const target = path.join(UPLOAD_DIR, entry);
      try {
        const stat = await fs.promises.stat(target);
        if (now - stat.mtimeMs > ttlMs) {
          await fs.promises.rm(target, { recursive: true, force: true });
          console.log(`cleanup: removed expired ${entry}`);
        }
      } catch (err) {
        console.error(`cleanup: ${entry}:`, err.message);
      }
    }
  }

  setInterval(cleanupExpired, 60 * 60 * 1000).unref();
}

// --- Fehlerbehandlung -------------------------------------------------------

// multer meldet Upload-Probleme als MulterError: Groesse -> 413, alles
// andere -> 400.
app.use((error, req, res, next) => {
  if (error?.name === 'MulterError') {
    if (error.code === 'LIMIT_FILE_SIZE') {
      return res.status(413).json({
        error: `file too large (max ${MAX_UPLOAD_BYTES} bytes)`,
      });
    }
    return res.status(400).json({ error: `upload rejected: ${error.message}` });
  }
  if (error?.type === 'entity.too.large') {
    return res.status(413).json({ error: 'request body too large' });
  }
  if (error?.type === 'entity.parse.failed') {
    return badRequest(res, 'invalid JSON body');
  }
  return next(error);
});

// Letzte Instanz: JSON-500 statt HTML-Stacktrace (analog den anderen Services).
// eslint-disable-next-line no-unused-vars
app.use((error, req, res, next) => {
  console.error('unhandled error:', error);
  Sentry.captureException(error);
  res.status(500).json({ error: error?.message || 'internal server error' });
});

app.listen(PORT, () => {
  console.log(`audiosplit-service listening on port ${PORT} (uploads: ${UPLOAD_DIR})`);
});
