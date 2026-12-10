import os from 'os';
import express from 'express';
import * as Sentry from '@sentry/node';
import { chromium } from 'playwright';

// --- GlitchTip (Sentry-kompat): Errors + Traces -----------------------------
// Nur aktiv, wenn SENTRY_DSN gesetzt ist (siehe .env.example / docker-compose).
if (process.env.SENTRY_DSN) {
  Sentry.init({
    dsn: process.env.SENTRY_DSN,
    environment: process.env.SENTRY_ENVIRONMENT || 'dev',
    release: process.env.SENTRY_RELEASE || undefined,
    tracesSampleRate: Number(process.env.SENTRY_TRACES_SAMPLE_RATE ?? 0.1),
  });
  Sentry.setTag('service', 'html2pdf');
}

const app = express();
const PORT = process.env.PORT || 3000;

// --- Limits -----------------------------------------------------------------
// Eingabe-Groesse (HTML-Textbody) und Rendering-Timeout sind ueber Env
// konfigurierbar. Der Alt-Service hatte fest 5 mb und kein Timeout.
const MAX_BODY_BYTES = Number(process.env.HTML2PDF_MAX_BODY_BYTES ?? 5 * 1024 * 1024);
const RENDER_TIMEOUT_MS = Number(process.env.HTML2PDF_TIMEOUT_MS ?? 30_000);
// Gleichzeitige Pages – Chromium ist pro Page teuer; mehr parallel bringt
// auf dem Runner nichts und erhoeht die Absturzwahrscheinlichkeit.
const MAX_CONCURRENCY = Math.max(1, Number(process.env.HTML2PDF_CONCURRENCY ?? 2));

// HTML-Eingabe: entweder roher Textbody (Legacy-Vertrag der Alt-Instanz,
// n8n sendet text/plain) oder JSON {"html": "..."}.
app.use(express.text({ type: ['text/*', 'application/xml'], limit: MAX_BODY_BYTES }));
app.use(express.json({ limit: MAX_BODY_BYTES }));

// --- Concurrency-Slot -------------------------------------------------------
let active = 0;
const waiting = [];

async function withSlot(fn) {
  if (active >= MAX_CONCURRENCY) {
    await new Promise((resolve) => waiting.push(resolve));
  }
  active += 1;
  try {
    return await fn();
  } finally {
    active -= 1;
    const next = waiting.shift();
    if (next) next();
  }
}

// --- Browser-Verwaltung -----------------------------------------------------
// Ein Chromium-Prozess fuer den ganzen Lebenszyklus (statt Launch pro Request
// wie im Alt-Service). Abgestuerzte/nicht verbundene Instanzen werden neu
// gestartet; der zugehoerige Promise wird zurueckgesetzt, damit ein fehlgeschlagener
// Start nicht in der Cache bleibt.
let browserPromise = null;

async function getBrowser() {
  if (!browserPromise) {
    browserPromise = chromium
      .launch({ headless: true })
      .catch((error) => {
        browserPromise = null;
        throw error;
      });
  }
  const browser = await browserPromise;
  if (!browser.isConnected()) {
    browserPromise = null;
    return getBrowser();
  }
  return browser;
}

// --- Hilfsfunktionen --------------------------------------------------------

function badRequest(res, message) {
  return res.status(400).json({ error: message });
}

function extractHtml(req) {
  if (typeof req.body === 'string') return req.body;
  if (req.body && typeof req.body.html === 'string') return req.body.html;
  return null;
}

// Fusszeile identisch zur Alt-Instanz: Seite x / y + Erstellungsdatum.
function footerTemplate() {
  const created = new Date().toLocaleDateString('de-DE', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
  return `
    <div style="font-size:8px; text-align:center; width:100%;">
      <span class="pageNumber"></span> / <span class="totalPages"></span><br />
      <span style="font-size:8px; user-select:all;">Erstellt: ${created}</span>
    </div>
  `;
}

// --- Routen -----------------------------------------------------------------

// Kurzbeschreibung des Dienstes (analog ics-service/imageconvert).
app.get('/', (req, res) => {
  res.send(`HTML2PDF service running on ${os.hostname()}`);
});

// Health-Check analog zu den anderen apiservices (tests/test_services.py).
// Ueber Traefik ohne API-Key erreichbar (eigener Router, priority 100).
app.get('/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'html2pdf',
    hostname: os.hostname(),
    datetime: new Date().toISOString(),
    browser_connected: Boolean(browserPromise),
    active_jobs: active,
  });
});

// POST /v1/convert: HTML-Text (roher Body oder {"html"}) -> PDF-Stream.
// Antwort ist BINAER (application/pdf), kein JSON – identisch zur Alt-Instanz
// (die Alt-Route lautete /convert ohne /v1-Praefix).
app.post('/v1/convert', async (req, res) => {
  const html = extractHtml(req);
  if (!html || html.trim() === '') {
    return badRequest(res, 'No HTML content provided (raw text body or JSON {"html": "..."} required)');
  }

  try {
    const pdfBuffer = await withSlot(async () => {
      const browser = await getBrowser();
      const context = await browser.newContext();
      try {
        const page = await context.newPage();
        await page.setContent(html, { waitUntil: 'load', timeout: RENDER_TIMEOUT_MS });
        return await page.pdf(
          {
            format: 'A4',
            printBackground: true,
            displayHeaderFooter: true,
            footerTemplate: footerTemplate(),
            timeout: RENDER_TIMEOUT_MS,
          }
        );
      } finally {
        await context.close();
      }
    });

    res.status(200);
    res.set({
      'Content-Type': 'application/pdf',
      'Content-Disposition': 'attachment; filename="output.pdf"',
      'X-Output-Bytes': String(pdfBuffer.length),
    });
    return res.send(pdfBuffer);
  } catch (error) {
    if (error?.name === 'TimeoutError' || String(error?.message || '').includes('Timeout')) {
      return res.status(504).json({ error: `rendering timed out after ${RENDER_TIMEOUT_MS} ms` });
    }
    console.error('Error generating PDF:', error);
    Sentry.captureException(error);
    return res.status(500).json({ error: 'Error generating PDF' });
  }
});

// --- Fehlerbehandlung -------------------------------------------------------

// express.text/json melden zu grosse Bodies als entity.too.large -> 413.
app.use((error, req, res, next) => {
  if (error?.type === 'entity.too.large') {
    return res.status(413).json({ error: `request body too large (max ${MAX_BODY_BYTES} bytes)` });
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

const server = app.listen(PORT, () => {
  console.log(`html2pdf-service listening on port ${PORT}`);
});

// Chromium beim Herunterfahren sauber beenden (SONST haengt der Container).
async function shutdown(signal) {
  console.log(`${signal} received, shutting down`);
  server.close();
  try {
    if (browserPromise) {
      const browser = await browserPromise;
      await browser.close();
    }
  } catch (error) {
    console.error('error closing browser:', error);
  }
  process.exit(0);
}
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));
