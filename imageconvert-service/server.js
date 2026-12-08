import os from 'os';
import express from 'express';
import multer from 'multer';
import sharp from 'sharp';
import * as Sentry from '@sentry/node';

// --- GlitchTip (Sentry-kompat): Errors + Traces -----------------------------
// Nur aktiv, wenn SENTRY_DSN gesetzt ist (siehe .env.example / docker-compose).
// Ohne DSN verhaelt sich der Service wie bisher.
if (process.env.SENTRY_DSN) {
  Sentry.init({
    dsn: process.env.SENTRY_DSN,
    environment: process.env.SENTRY_ENVIRONMENT || 'dev',
    release: process.env.SENTRY_RELEASE || undefined,
    tracesSampleRate: Number(process.env.SENTRY_TRACES_SAMPLE_RATE ?? 0.1),
  });
  Sentry.setTag('service', 'imageconvert');
}

const app = express();
const PORT = process.env.PORT || 3000;

// --- Limits -----------------------------------------------------------------
// Upload-Groesse (multer, Antworten mit 413) und Eingabe-Pixel (sharp,
// Decompression-Bombs) sind ueber Env konfigurierbar.
const MAX_UPLOAD_BYTES = Number(process.env.IMAGECONVERT_MAX_UPLOAD_BYTES ?? 25 * 1024 * 1024);
const MAX_PIXELS = Number(process.env.IMAGECONVERT_MAX_PIXELS ?? 50_000_000);
const DEFAULT_QUALITY = Number(process.env.IMAGECONVERT_QUALITY_DEFAULT ?? 80);

// Ausgabeformate. Eingabeformat darf beliebig sein (was sharp lesen kann).
const ALLOWED_FORMATS = new Set(['jpeg', 'png', 'webp']);

const CONTENT_TYPES = {
  jpeg: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
};

// Der Upload landet nur im Arbeitsspeicher - der Service bleibt vollstaendig
// stateless (kein uploads/-Volume, kein Temp-File-Aufraeumen).
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
    fields: 10,
  },
});

// --- Hilfsfunktionen --------------------------------------------------------

// Textfelder koennen als multipart-Feld oder als Query-Parameter kommen.
function param(req, name, fallback = undefined) {
  const fromBody = req.body?.[name];
  if (fromBody !== undefined && fromBody !== '') return fromBody;
  const fromQuery = req.query?.[name];
  if (fromQuery !== undefined && fromQuery !== '') return fromQuery;
  return fallback;
}

function badRequest(res, message) {
  return res.status(400).json({ error: message });
}

// Dateinamen fuer Header/Content-Disposition enthaeuften (kein Pfad, keine
// Steuer-/Nicht-ASCII-Zeichen).
function safeFileName(name) {
  if (typeof name !== 'string' || name.trim() === '') return 'converted';
  const base = name.split(/[\\/]/).pop();
  const cleaned = base.replace(/[^\w.\-]+/g, '_').replace(/^[.\-_]+/, '');
  return cleaned.slice(0, 120) || 'converted';
}

function parseQuality(raw) {
  if (raw === undefined) return DEFAULT_QUALITY;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 1 || value > 100) return null;
  return value;
}

// sharp meldet Format- und Pixelprobleme als "Input"-Fehler - die sind eine
// Fehleingabe (400), alles andere ein Serverfehler (500).
function isInputError(error) {
  const code = error?.code || '';
  const message = String(error?.message || '').toLowerCase();
  return (
    code === 'EINPUT' ||
    code === 'EINVAL' ||
    message.includes('unsupported image format') ||
    message.includes('input buffer contains unsupported') ||
    message.includes('exceeds pixel limit') ||
    message.includes('input image is missing') ||
    message.includes('input file is missing') ||
    message.includes('has not been built in')
  );
}

// Die vorab kompilierten sharp-Binaries enthalten keinen HEVC-Decoder -
// HEIC/HEVC-Bilder schlagen mit einem unverstaendlichen Plugin-Fehler fehl.
// Diese Vorpruefung liefert stattdessen eine brauchbare Meldung (400).
// Der HEVC-Steckplatz steckt meist in den kompatiblen Brands des ftyp-Boxes
// (haeufig: major "mif1", compatible "heic"), deshalb wird die ganze Box
// gelesen. AVIF (ebenfalls HEIF-Container, aber AV1) wird nicht abgefangen.
const HEVC_BRANDS = new Set(['heic', 'heix', 'hevc', 'hevx', 'heim', 'heis']);
function hevcUnsupportedReason(buffer) {
  if (!Buffer.isBuffer(buffer) || buffer.length < 16) return null;
  if (buffer.toString('ascii', 4, 8) !== 'ftyp') return null;
  const boxSize = buffer.readUInt32BE(0);
  const end = boxSize > 1 ? Math.min(boxSize, buffer.length) : buffer.length;
  for (let offset = 8; offset + 4 <= end; offset += 4) {
    const brand = buffer.toString('ascii', offset, offset + 4).toLowerCase();
    if (HEVC_BRANDS.has(brand)) {
      return (
        'HEIC/HEVC images are not supported (the prebuilt sharp binary has no HEVC decoder); ' +
        'convert to JPEG/PNG/WebP/AVIF first'
      );
    }
  }
  return null;
}

// --- Routen -----------------------------------------------------------------

// Kurzbeschreibung des Dienstes (analog ics-service).
app.get('/', (req, res) => {
  res.send(`Image converter running on ${os.hostname()}`);
});

// Health-Check analog zu den anderen apiservices (tests/test_services.py).
// Ueber Traefik ohne API-Key erreichbar (eigener Router, priority 100).
app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'imageconvert',
    hostname: os.hostname(),
    datetime: new Date().toISOString(),
  });
});

// POST /v1/convert: multipart (Feld "file" oder "image") -> konvertiertes Bild.
// Optionale Parameter: format (jpeg|png|webp), quality (1-100).
app.post('/v1/convert', upload.any(), async (req, res, next) => {
  try {
    const file = Array.isArray(req.files) && req.files.length > 0 ? req.files[0] : null;
    if (!file) {
      return badRequest(res, 'No file uploaded (multipart field "file" or "image")');
    }

    const hevcReason = hevcUnsupportedReason(file.buffer);
    if (hevcReason) {
      return badRequest(res, hevcReason);
    }

    const format = String(param(req, 'format', 'jpeg')).toLowerCase();
    if (!ALLOWED_FORMATS.has(format)) {
      return badRequest(
        res,
        `invalid format: ${JSON.stringify(format)} (allowed: ${[...ALLOWED_FORMATS].join(', ')})`
      );
    }

    const quality = parseQuality(param(req, 'quality'));
    if (quality === null) {
      return badRequest(
        res,
        `invalid quality: ${JSON.stringify(param(req, 'quality'))} (expected integer 1-100)`
      );
    }

    const pipeline = sharp(file.buffer, {
      limitInputPixels: MAX_PIXELS,
      failOn: 'error',
    });

    let result;
    if (format === 'jpeg') {
      result = await pipeline.jpeg({ quality, mozjpeg: true }).toBuffer({ resolveWithObject: true });
    } else if (format === 'png') {
      // PNG ist verlustfrei - quality wird ignoriert (Pillow-/sharp-Konvention).
      result = await pipeline.png().toBuffer({ resolveWithObject: true });
    } else {
      result = await pipeline.webp({ quality }).toBuffer({ resolveWithObject: true });
    }

    const originalName = safeFileName(file.originalname);
    const downloadName =
      originalName.replace(/\.[^.]+$/, '') + '.' + (format === 'jpeg' ? 'jpg' : format);

    res.status(200);
    res.set({
      'Content-Type': CONTENT_TYPES[format],
      'Content-Length': String(result.info.size),
      'Content-Disposition': `attachment; filename="${downloadName}"`,
      'X-Original-Name': originalName,
      'X-Output-Format': format,
      'X-Output-Width': String(result.info.width ?? ''),
      'X-Output-Height': String(result.info.height ?? ''),
      'X-Output-Bytes': String(result.info.size),
    });
    return res.send(result.data);
  } catch (error) {
    if (isInputError(error)) {
      return badRequest(res, `unsupported or invalid image: ${error.message}`);
    }
    return next(error);
  }
});

// --- Fehlerbehandlung -------------------------------------------------------

// multer meldet Upload-Probleme als MulterError: Groesse -> 413, alles
// andere (zweite Datei, zu viele Felder) -> 400.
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
  return next(error);
});

// Letzte Instanz: JSON-500 statt HTML-Stacktrace (analog den anderen Services).
// eslint-disable-next-line no-unused-vars
app.use((error, req, res, next) => {
  console.error('unhandled error:', error);
  res.status(500).json({ error: error?.message || 'internal server error' });
});

app.listen(PORT, () => {
  console.log(`imageconvert-service listening on port ${PORT}`);
});
