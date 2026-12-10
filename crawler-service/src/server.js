/**
 * crawler-service: crawlt Stellenanzeigen von Unternehmens-Karriereseiten.
 *
 * Endpunkte:
 *   GET  /health          -> 200 {status, service, adapters, ...} (oeffentlich)
 *   POST /v1/crawl        -> 202 {task_id, status:"accepted"} (Verarbeitung asynchron)
 *   GET  /v1/crawl/:id    -> {task_id, status: processing|delivered|failed}
 *   POST /v1/detect       -> ATS-Erkennung fuer eine URL
 *
 * Die Verarbeitung laeuft bewusst NICHT im Request, sondern ueber eine
 * In-Prozess-Queue (setTimeout/Queue-Loop); der Status liegt in einer
 * In-Memory-Map (Polling-Wiederherstellung nach einem Restart der
 * Management-App-Seite: unbekannte IDs -> 404).
 */
import express from 'express';
import os from 'os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import * as Sentry from '@sentry/node';

import { createLogger } from './lib/logger.js';
import { createRateLimiter } from './lib/ratelimit.js';
import { formatAjvErrors, validateCrawlTask } from './lib/schemas.js';
import { assertSafeUrl, SsrfError } from './lib/ssrf.js';
import { DEFAULT_USER_AGENT } from './lib/http.js';
import { createCrawlerService } from './crawler.js';
import { adapterTypes, detectAdapter, getAdapter } from './adapters/index.js';

const TASK_STORE_LIMIT = 1000;

/**
 * Prueft eine URL syntaktisch (ohne DNS) fuer die Annahme eines Tasks.
 *
 * @param {unknown} value
 * @returns {string|null} Fehlermeldung oder null
 */
function checkHttpUrl(value) {
  if (typeof value !== 'string' || value.trim() === '') {
    return 'muss ein nicht-leerer String sein';
  }
  let url;
  try {
    url = new URL(value);
  } catch {
    return 'ist keine gueltige URL';
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    return 'nur http/https sind erlaubt';
  }
  if (url.username !== '' || url.password !== '') {
    return 'URL-Credentials sind nicht erlaubt';
  }
  return null;
}

/**
 * Erzeugt die Express-App (in Tests ohne Socket-Start nutzbar).
 *
 * @param {object} [options]
 * @param {object} [options.logger]
 * @param {Function} [options.fetchImpl] in Tests austauschbar
 * @param {Function} [options.sleep] in Tests austauschbar
 * @param {string} [options.userAgent]
 * @param {Function} [options.onError] z. B. Sentry.captureException
 */
export function createApp({
  logger = createLogger(),
  fetchImpl = globalThis.fetch,
  sleep = undefined,
  userAgent = process.env.USER_AGENT || DEFAULT_USER_AGENT,
  onError = null,
} = {}) {
  const app = express();
  app.use(express.json({ limit: '256kb' }));

  const rateLimiter = createRateLimiter({
    requestsPerSecond: Number(process.env.RATE_LIMIT_PER_DOMAIN ?? 1),
  });
  const crawler = createCrawlerService({
    logger,
    fetchImpl,
    ...(sleep ? { sleep } : {}),
    userAgent,
    rateLimiter,
    onError,
  });

  /** @type {Map<string, {status: 'processing'|'delivered'|'failed', updatedAt: string}>} */
  const taskStates = new Map();
  /** @type {Array<object>} In-Prozess-Queue der CrawlTasks */
  const queue = [];
  let pumpScheduled = false;

  /**
   * @param {string} taskId
   * @param {'processing'|'delivered'|'failed'} status
   */
  function setTaskState(taskId, status) {
    // Begrenzung gegen Memory-Leaks bei langen Laufzeiten.
    if (taskStates.size >= TASK_STORE_LIMIT && !taskStates.has(taskId)) {
      const oldest = taskStates.keys().next().value;
      taskStates.delete(oldest);
    }
    taskStates.set(taskId, { status, updatedAt: new Date().toISOString() });
  }

  /** Verarbeitet die Queue sequenziell, NICHT im Request-Kontext. */
  function schedulePump() {
    if (pumpScheduled) {
      return;
    }
    pumpScheduled = true;
    setTimeout(async () => {
      pumpScheduled = false;
      const task = queue.shift();
      if (!task) {
        return;
      }
      try {
        const { delivery } = await crawler.runTask(task);
        setTaskState(task.task_id, delivery.delivered ? 'delivered' : 'failed');
      } catch (err) {
        logger.error('CrawlTask unerwartet fehlgeschlagen', {
          task_id: task.task_id,
          error: String(err.message ?? err),
        });
        onError?.(err);
        setTaskState(task.task_id, 'failed');
      }
      if (queue.length > 0) {
        schedulePump();
      }
    }, 0);
  }

  // --- Health-Check analog zu den anderen apiservices (tests/test_services.py)
  app.get('/', (req, res) => {
    res.send(`Crawler service running on ${os.hostname()}`);
  });

  app.get('/health', (req, res) => {
    res.json({
      status: 'ok',
      service: 'crawler',
      adapters: adapterTypes(),
      hostname: os.hostname(),
      datetime: new Date().toISOString(),
    });
  });

  // --- POST /v1/crawl: CrawlTask annehmen (async verarbeiten) ---------------
  app.post('/v1/crawl', (req, res) => {
    const body = req.body ?? {};
    const validation = validateCrawlTask(body);
    if (!validation) {
      return res.status(400).json({
        error: 'invalid crawl task',
        errors: formatAjvErrors(validateCrawlTask.errors),
      });
    }

    const errors = [];
    const adapter = getAdapter(body.career_source.adapter_type);
    if (!adapter) {
      errors.push({
        path: '/career_source/adapter_type',
        message: `unbekannter adapter_type: ${String(body.career_source.adapter_type)} (erlaubt: ${adapterTypes().join(', ')})`,
      });
    } else {
      const configCheck = adapter.validateConfiguration(body.career_source.adapter_config ?? {});
      for (const message of configCheck.errors) {
        errors.push({ path: '/career_source/adapter_config', message });
      }
    }
    const callbackError = checkHttpUrl(body.callback_url);
    if (callbackError) {
      errors.push({ path: '/callback_url', message: callbackError });
    }
    const careerError = checkHttpUrl(body.career_source.career_url);
    if (careerError) {
      errors.push({ path: '/career_source/career_url', message: careerError });
    }
    if (errors.length > 0) {
      return res.status(400).json({ error: 'invalid crawl task', errors });
    }

    // Idempotent: erneute Annahme derselben task_id (Retry der Management-App)
    // beantwortet mit 202, ohne den Task ein zweites Mal zu verarbeiten.
    if (taskStates.has(body.task_id)) {
      return res.status(202).json({ task_id: body.task_id, status: 'accepted' });
    }

    setTaskState(body.task_id, 'processing');
    queue.push(body);
    schedulePump();
    logger.info('crawl task angenommen', {
      task_id: body.task_id,
      adapter_type: body.career_source.adapter_type,
      career_url: body.career_source.career_url,
    });
    return res.status(202).json({ task_id: body.task_id, status: 'accepted' });
  });

  // --- GET /v1/crawl/:taskId: Polling-Wiederherstellung ---------------------
  app.get('/v1/crawl/:taskId', (req, res) => {
    const state = taskStates.get(req.params.taskId);
    if (!state) {
      return res.status(404).json({ error: 'unknown task_id' });
    }
    return res.json({ task_id: req.params.taskId, status: state.status });
  });

  // --- POST /v1/detect: ATS-Erkennung --------------------------------------
  app.post('/v1/detect', async (req, res) => {
    const body = req.body ?? {};
    const urlError = checkHttpUrl(body.url);
    if (urlError) {
      return res.status(400).json({
        error: 'invalid url',
        errors: [{ path: '/url', message: urlError }],
      });
    }

    try {
      // SSRF-Validierung vor dem ersten Request (DNS-Check inklusive).
      await assertSafeUrl(body.url);
    } catch (err) {
      const message = err instanceof SsrfError ? err.message : String(err.message ?? err);
      return res.status(400).json({
        error: 'invalid url',
        errors: [{ path: '/url', message }],
      });
    }

    try {
      const detection = await detectAdapter({ logger, http: crawler.detectHttp, robots: crawler.robots }, body.url);
      return res.json(detection);
    } catch (err) {
      if (err instanceof SsrfError || err?.errorClass === 'SsrfBlocked') {
        return res.status(400).json({
          error: 'invalid url',
          errors: [{ path: '/url', message: String(err.message ?? err) }],
        });
      }
      logger.error('detect fehlgeschlagen', { url: body.url, error: String(err.message ?? err) });
      onError?.(err);
      return res.status(500).json({ error: 'internal server error' });
    }
  });

  // --- Fehlerbehandlung analog zu ics-service/ocrpdf-service ----------------
  // eslint-disable-next-line no-unused-vars
  app.use((err, req, res, next) => {
    if (err?.type === 'entity.parse.failed' || err instanceof SyntaxError) {
      return res.status(400).json({ error: 'invalid JSON body' });
    }
    logger.error('unbehandelter Fehler', { error: String(err?.message ?? err) });
    onError?.(err);
    return res.status(500).json({ error: 'internal server error' });
  });

  return app;
}

// --- Selbststart (npm start / node src/server.js) ----------------------------
const isMainModule =
  process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isMainModule) {
  // GlitchTip (Sentry-kompat): nur aktiv, wenn SENTRY_DSN gesetzt ist.
  if (process.env.SENTRY_DSN) {
    Sentry.init({
      dsn: process.env.SENTRY_DSN,
      environment: process.env.SENTRY_ENVIRONMENT || 'dev',
      release: process.env.SENTRY_RELEASE || undefined,
      tracesSampleRate: Number(process.env.SENTRY_TRACES_SAMPLE_RATE ?? 0.1),
    });
    Sentry.setTag('service', 'crawler-service');
  }

  const logger = createLogger();
  const app = createApp({
    logger,
    onError: (err) => {
      if (process.env.SENTRY_DSN) {
        Sentry.captureException(err);
      }
    },
  });
  const port = Number(process.env.PORT ?? 3000);
  app.listen(port, () => {
    logger.info('crawler-service laeuft', { port, adapters: adapterTypes() });
  });
}
