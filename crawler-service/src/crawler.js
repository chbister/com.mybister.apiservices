/**
 * Crawl-Pipeline: verarbeitet einen CrawlTask asynchron (vom Request getrennt):
 * validateConfiguration -> discoverJobs -> fetchJob -> normalizeJob ->
 * Schema-Validierung (unified-job.v1) -> CrawlResult (crawl-result.v1) ->
 * Callback-Lieferung an task.callback_url.
 *
 * Kein Job verlaesst das Result, wenn er dem UnifiedJob-Schema widerspricht
 * (dann error_class "SchemaViolation" in errors[]).
 */
import { getAdapter } from './adapters/index.js';
import { createHttpClient, createGuardedClient, DEFAULT_USER_AGENT } from './lib/http.js';
import { createRobotsChecker } from './lib/robots.js';
import { createArtifactStore } from './lib/artifacts.js';
import { validateCrawlResult, validateUnifiedJob, formatAjvErrors } from './lib/schemas.js';
import { deliverCallback } from './lib/callback.js';
import { createLogger } from './lib/logger.js';

/**
 * @param {object} error
 * @param {string} stage discover|fetch|parse|normalize
 * @param {string|null} url
 * @returns {object} errors[]-Eintrag fuer das CrawlResult
 */
function errorEntry(error, stage, url = null) {
  return {
    stage,
    error_class: error?.errorClass ?? error?.name ?? 'Error',
    message: String(error?.message ?? error),
    url,
  };
}

/**
 * Konservativer Country-/Language-Filter: Jobs werden NIE verworfen, wenn die
 * Quelle keine Angabe macht (null) – gefiltert wird nur bei klar abweichenden
 * Werten. Die inhaltliche Bewertung bleibt Aufgabe der Management-App.
 *
 * @param {object} job UnifiedJob
 * @param {object} careerSource
 * @returns {boolean} true = behalten
 */
function passesFilters(job, careerSource) {
  const check = (value, filter) => {
    if (!Array.isArray(filter) || filter.length === 0) {
      return true;
    }
    if (value === null || value === undefined) {
      return true;
    }
    const haystack = String(value).toLowerCase();
    return filter.some((entry) => haystack.includes(String(entry).toLowerCase()));
  };
  return (
    check(job.source.country, careerSource.country_filter) &&
    check(job.source.language, careerSource.language_filter)
  );
}

/**
 * Erzeugt die Crawl-Pipeline.
 *
 * @param {object} [options]
 * @param {object} [options.logger]
 * @param {Function} [options.fetchImpl] in Tests austauschbar
 * @param {Function} [options.sleep] in Tests austauschbar
 * @param {string} [options.userAgent]
 * @param {object} [options.rateLimiter] geteilter Rate-Limiter pro Prozess
 * @param {object} [options.artifacts] Artefakt-Store
 * @param {Function} [options.getAdapter] Adapter-Resolver (in Tests austauschbar)
 * @param {Function} [options.onError] z. B. Sentry.captureException
 * @param {Function} [options.loadPlaywright]
 * @param {() => Date} [options.now]
 */
export function createCrawlerService({
  logger = createLogger(),
  fetchImpl = globalThis.fetch,
  sleep = undefined,
  userAgent = process.env.USER_AGENT || DEFAULT_USER_AGENT,
  rateLimiter = null,
  artifacts = null,
  getAdapter: resolveAdapter = getAdapter,
  onError = null,
  loadPlaywright = null,
  lookup = undefined,
  now = () => new Date(),
} = {}) {
  const rawClient = createHttpClient({
    userAgent,
    fetchImpl,
    ...(sleep ? { sleep } : {}),
    ...(lookup ? { lookup } : {}),
    ...(rateLimiter ? { rateLimiter } : {}),
  });
  const robots = createRobotsChecker({ client: rawClient, logger, userAgent });
  const artifactStore = artifacts ?? createArtifactStore({ logger });
  // Client fuer die ATS-Erkennung (ohne Task-Kontext/known_etags).
  const detectHttp = createGuardedClient({ client: rawClient, robots, knownEtags: {} });

  /**
   * Verarbeitet einen CrawlTask vollstaendig inkl. Callback-Lieferung.
   *
   * @param {object} task CrawlTask (gegen crawl-task.v1 validiert)
   * @returns {Promise<{result: object, delivery: object}>}
   */
  async function runTask(task) {
    const startedAt = now().toISOString();
    const careerSource = task.career_source;
    const stats = { pagesFetched: 0 };
    const errors = [];
    const jobs = [];
    const crawledAt = () => now().toISOString();

    const guarded = createGuardedClient({
      client: rawClient,
      robots,
      knownEtags: task.known_etags ?? {},
      stats,
    });

    /** Artefakt-Deskriptoren aus Adaptern und Pipeline (nur bei S3-Config). */
    const artifactList = [];
    const artifactCollector = {
      enabled: artifactStore.enabled,
      /**
       * @param {object} input siehe artifacts.js
       * @returns {Promise<object|null>}
       */
      async add(input) {
        const descriptor = await artifactStore.add(input);
        if (descriptor) {
          artifactList.push(descriptor);
        }
        return descriptor;
      },
    };

    /** @type {object} Adapter-Kontext (siehe Adapter-Interface) */
    const ctx = {
      task,
      careerSource,
      http: guarded,
      robots,
      ratelimit: rateLimiter,
      logger,
      artifacts: artifactCollector,
      errors,
      now,
      ...(loadPlaywright ? { loadPlaywright } : {}),
    };

    const adapter = resolveAdapter(careerSource.adapter_type);
    let fatal = false;

    if (!adapter) {
      errors.push({
        stage: 'discover',
        error_class: 'InvalidAdapterConfig',
        message: `unbekannter adapter_type: ${String(careerSource.adapter_type)}`,
        url: careerSource.career_url,
      });
      fatal = true;
    } else {
      const configCheck = adapter.validateConfiguration(careerSource.adapter_config ?? {});
      if (!configCheck.valid) {
        errors.push({
          stage: 'discover',
          error_class: 'InvalidAdapterConfig',
          message: configCheck.errors.join('; '),
          url: careerSource.career_url,
        });
        fatal = true;
      }
    }

    if (!fatal) {
      let refs = [];
      try {
        refs = await adapter.discoverJobs(ctx);
      } catch (err) {
        errors.push(errorEntry(err, 'discover', careerSource.career_url));
        fatal = true;
      }

      for (const ref of refs) {
        try {
          const fetched = await adapter.fetchJob(ctx, ref);
          if (!fetched || fetched.raw === null || fetched.raw === undefined) {
            // Adapter meldet: hier ist nichts auswertbar (z. B. Sitemap-Eintrag
            // ohne JobPosting – Start-/Kategorieseite). Stiller Uebersprung,
            // kein Fehler, kein Leer-Job.
            logger.info('Detailseite ohne auswertbare Job-Daten uebersprungen', {
              task_id: task.task_id,
              url: ref.url ?? null,
            });
            continue;
          }
          try {
            const job = adapter.normalizeJob(fetched.raw, {
              crawledAt: crawledAt(),
              http: fetched.http ?? { status: null, content_type: null, url: ref.url },
              listedOnUrl: fetched.listedOnUrl ?? ref.listedOnUrl ?? null,
            });

            const validation = validateUnifiedJob(job);
            if (!validation) {
              errors.push({
                stage: 'normalize',
                error_class: 'SchemaViolation',
                message: `Job widerspricht unified-job.v1: ${JSON.stringify(formatAjvErrors(validateUnifiedJob.errors))}`,
                url: ref.url ?? null,
              });
              continue;
            }
            if (!passesFilters(job, careerSource)) {
              logger.info('Job durch country-/language-Filter uebersprungen', {
                task_id: task.task_id,
                source_job_id: job.source_job_id,
              });
              continue;
            }

            jobs.push(job);
            if (job.source.job_description) {
              await artifactCollector.add({
                artifactType: 'text',
                body: job.source.job_description,
                mimeType: 'text/plain',
                sourceUrl: job.original_url,
                sourceJobId: job.source_job_id,
              });
            }
          } catch (err) {
            errors.push(errorEntry(err, 'normalize', ref.url ?? null));
          }
        } catch (err) {
          const stage = err?.errorClass === 'InvalidJson' || err?.errorClass === 'ParseError' ? 'parse' : 'fetch';
          errors.push(errorEntry(err, stage, ref.url ?? null));
        }
      }
    }

    let status = 'succeeded';
    if (fatal || (errors.length > 0 && jobs.length === 0)) {
      status = 'failed';
    } else if (errors.length > 0) {
      status = 'partial';
    }

    const result = {
      task_id: task.task_id,
      status,
      started_at: startedAt,
      finished_at: now().toISOString(),
      jobs,
      artifacts: artifactList,
      errors,
      stats: {
        pages_fetched: stats.pagesFetched,
        jobs_found: jobs.length,
      },
    };

    logger.info('crawl abgeschlossen', {
      task_id: task.task_id,
      status,
      jobs_found: jobs.length,
      errors: errors.length,
      pages_fetched: stats.pagesFetched,
    });

    // Finale Ergebnis-Validierung: Jobs sind bereits einzeln validiert; sollte
    // das Result als Ganzes abweichen, loggen/melden wir es, liefern aber
    // trotzdem aus (Datenverlust waere schlimmer als ein Shape-Fehler).
    if (!validateCrawlResult(result)) {
      const message = `CrawlResult widerspricht crawl-result.v1: ${JSON.stringify(formatAjvErrors(validateCrawlResult.errors))}`;
      logger.error(message, { task_id: task.task_id });
      onError?.(new Error(message));
    }

    const delivery = await deliverCallback({
      callbackUrl: task.callback_url,
      taskId: task.task_id,
      result,
      userAgent,
      fetchImpl,
      ...(sleep ? { sleep } : {}),
    });

    if (!delivery.delivered) {
      logger.error('Callback-Lieferung fehlgeschlagen', {
        task_id: task.task_id,
        callback_url: task.callback_url,
        attempts: delivery.attempts,
        error: delivery.error,
      });
    } else {
      logger.info('CrawlResult zugestellt', {
        task_id: task.task_id,
        callback_url: task.callback_url,
        attempts: delivery.attempts,
      });
    }

    return { result, delivery };
  }

  return { runTask, robots, artifacts: artifactStore, detectHttp };
}
