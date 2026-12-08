import { describe, expect, it } from 'vitest';
import { createCrawlerService } from '../src/crawler.js';
import { validateCrawlResult, validateUnifiedJob } from '../src/lib/schemas.js';
import { createTestLogger, fixture, stubFetch, stubArtifacts, stubLookup } from './helpers.js';

const CALLBACK_URL = 'https://mgmt.example/hooks/crawl';
const API_URL = 'https://boards-api.greenhouse.io/v1/boards/vaulttec/jobs?content=true';
const ROBOTS_URL = 'https://boards-api.greenhouse.io/robots.txt';

const baseTask = {
  task_id: 'task-1',
  callback_url: CALLBACK_URL,
  career_source: {
    career_url: 'https://boards.greenhouse.io/vaulttec',
    adapter_type: 'greenhouse',
    adapter_config: { board_token: 'vaulttec' },
  },
};

/**
 * Erzeugt eine Pipeline mit Stub-Fetch und Artefakt-Stub. Der DNS-Lookup ist
 * gestubbt (kein Netz noetig), die SSRF-Pruefung selbst bleibt aktiv.
 *
 * @param {object} routes fetch-Routen
 * @param {object} [options]
 */
function makeService(routes, options = {}) {
  const fetchImpl = stubFetch(routes);
  const artifacts = stubArtifacts();
  const service = createCrawlerService({
    logger: createTestLogger().logger,
    fetchImpl,
    sleep: async () => {},
    lookup: stubLookup(),
    artifacts,
    now: () => new Date('2026-11-30T12:00:00.000Z'),
    ...options,
  });
  return { service, fetchImpl, artifacts };
}

describe('createCrawlerService.runTask (Greenhouse Ende-zu-Ende)', () => {
  it('crawlt, validiert jeden Job und liefert ein gueltiges CrawlResult', async () => {
    const { service, fetchImpl } = makeService({
      [ROBOTS_URL]: { status: 404, body: '' },
      [API_URL]: {
        status: 200,
        body: fixture('greenhouse-jobs.json'),
        headers: { 'content-type': 'application/json' },
      },
      [CALLBACK_URL]: { status: 200, body: '' },
    });

    const { result, delivery } = await service.runTask(baseTask);

    expect(result.task_id).toBe('task-1');
    expect(result.status).toBe('succeeded');
    expect(result.jobs).toHaveLength(2);
    for (const job of result.jobs) {
      expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    }
    expect(validateCrawlResult(result), JSON.stringify(validateCrawlResult.errors)).toBe(true);
    expect(result.stats).toEqual({ pages_fetched: 1, jobs_found: 2 });
    expect(delivery.delivered).toBe(true);

    // Callback mit Vertrags-Headern, Body = CrawlResult.
    const callbackCall = fetchImpl.calls.find((call) => call.url === CALLBACK_URL);
    expect(callbackCall.options.headers['X-Crawl-Task-Id']).toBe('task-1');
    const deliveredBody = JSON.parse(callbackCall.options.body);
    expect(deliveredBody.jobs).toHaveLength(2);
    expect(deliveredBody.task_id).toBe('task-1');
  });

  it('markiert fehlende board_token-Ableitung als failed und liefert aus', async () => {
    const { service } = makeService({
      [CALLBACK_URL]: { status: 200, body: '' },
    });
    const task = {
      ...baseTask,
      career_source: { career_url: 'https://acme.example/karriere', adapter_type: 'greenhouse' },
    };
    const { result, delivery } = await service.runTask(task);
    expect(result.status).toBe('failed');
    expect(result.jobs).toHaveLength(0);
    expect(result.errors[0]).toMatchObject({ stage: 'discover', error_class: 'InvalidAdapterConfig' });
    expect(validateCrawlResult(result)).toBe(true);
    expect(delivery.delivered).toBe(true);
  });

  it('markiert fehlgeschlagene Callback-Lieferung als failed im Delivery-Ergebnis', async () => {
    const { service } = makeService({
      [ROBOTS_URL]: { status: 404, body: '' },
      [API_URL]: {
        status: 200,
        body: fixture('greenhouse-jobs.json'),
        headers: { 'content-type': 'application/json' },
      },
      [CALLBACK_URL]: { status: 500, body: 'boom' },
    });
    const { delivery } = await service.runTask(baseTask);
    expect(delivery.delivered).toBe(false);
    expect(delivery.attempts).toBe(3);
  });

  it('wendet bedingte Abrufe aus known_etags an (304 -> NotModified)', async () => {
    const { service, fetchImpl } = makeService({
      [ROBOTS_URL]: { status: 404, body: '' },
      [API_URL]: { status: 304, body: '' },
      [CALLBACK_URL]: { status: 200, body: '' },
    });
    const { result } = await service.runTask({
      ...baseTask,
      known_etags: { [API_URL]: { etag: 'W/"abc"' } },
    });
    expect(result.status).toBe('failed');
    expect(result.errors[0]).toMatchObject({ error_class: 'NotModified' });
    const apiCall = fetchImpl.calls.find((call) => call.url === API_URL);
    expect(apiCall.options.headers['If-None-Match']).toBe('W/"abc"');
  });
});

describe('createCrawlerService.runTask (generische Adapter, robots, Filter)', () => {
  const htmlTask = {
    task_id: 'task-2',
    callback_url: CALLBACK_URL,
    career_source: {
      career_url: 'https://acme.example/karriere',
      adapter_type: 'generic_html',
    },
  };
  const LISTING_URL = 'https://acme.example/karriere';
  const ROBOTS_ACME = 'https://acme.example/robots.txt';

  it('laesst robots-Disallowed Jobs aus und traegt RobotsDisallowed ein', async () => {
    const { service } = makeService({
      [ROBOTS_ACME]: { status: 200, body: 'User-agent: *\nDisallow: /stellenangebote/' },
      [LISTING_URL]: { status: 200, body: fixture('html-listing.html') },
      'https://acme.example/jobs/software-engineer': { status: 200, body: fixture('html-detail.html') },
      'https://acme.example/karriere/praktikum-hr': { status: 200, body: fixture('html-detail.html') },
      'https://acme.example/stellenangebote/projektleiter-in': { status: 200, body: fixture('html-detail.html') },
      [CALLBACK_URL]: { status: 200, body: '' },
    });
    const { result } = await service.runTask(htmlTask);

    expect(result.status).toBe('partial');
    expect(result.jobs).toHaveLength(2);
    const robotsError = result.errors.find((error) => error.error_class === 'RobotsDisallowed');
    expect(robotsError).toMatchObject({
      stage: 'fetch',
      url: 'https://acme.example/stellenangebote/projektleiter-in',
    });
    expect(validateCrawlResult(result)).toBe(true);
  });

  it('traegt Fetch-Fehler ein und behaelt die uebrigen Jobs (partial)', async () => {
    const { service } = makeService({
      [ROBOTS_ACME]: { status: 404, body: '' },
      [LISTING_URL]: { status: 200, body: fixture('html-listing.html') },
      'https://acme.example/jobs/software-engineer': { status: 200, body: fixture('html-detail.html') },
      'https://acme.example/karriere/praktikum-hr': { status: 500, body: 'boom' },
      'https://acme.example/stellenangebote/projektleiter-in': { status: 200, body: fixture('html-detail.html') },
      [CALLBACK_URL]: { status: 200, body: '' },
    });
    const { result } = await service.runTask(htmlTask);

    expect(result.status).toBe('partial');
    expect(result.jobs).toHaveLength(2);
    expect(result.errors.some((error) => error.stage === 'fetch' && error.error_class === 'HttpStatus')).toBe(true);
  });

  it('filtert konservativ nach country_filter und laesst null-Werte durch', async () => {
    const { service } = makeService({
      [ROBOTS_URL]: { status: 404, body: '' },
      [API_URL]: {
        status: 200,
        body: fixture('greenhouse-jobs.json'),
        headers: { 'content-type': 'application/json' },
      },
      [CALLBACK_URL]: { status: 200, body: '' },
    });
    // Greenhouse-Fixture hat keine country-Angabe -> kein Job darf fallen.
    const { result } = await service.runTask({
      ...baseTask,
      career_source: { ...baseTask.career_source, country_filter: ['DE'] },
    });
    expect(result.jobs).toHaveLength(2);
  });

  it('wirft Jobs mit Schema-Verstoss raus (Kein Job ohne Validierung)', async () => {
    const fakeAdapter = {
      type: 'fake',
      detect: async () => null,
      validateConfiguration: () => ({ valid: true, errors: [] }),
      discoverJobs: async () => [{ source_job_id: 'bad-1', url: 'https://acme.example/jobs/1' }],
      fetchJob: async (ctx, ref) => ({
        raw: { kaputt: true },
        http: { status: 200, content_type: 'application/json', url: ref.url },
        listedOnUrl: 'https://acme.example/karriere',
      }),
      normalizeJob: () => ({ kein: 'unified-job' }),
      healthCheck: async () => ({ ok: true, message: '' }),
    };
    const { service } = makeService(
      { [CALLBACK_URL]: { status: 200, body: '' } },
      { getAdapter: () => fakeAdapter }
    );
    const { result } = await service.runTask({
      ...baseTask,
      career_source: { career_url: 'https://acme.example/karriere', adapter_type: 'fake' },
    });

    expect(result.jobs).toHaveLength(0);
    expect(result.status).toBe('failed');
    expect(result.errors[0]).toMatchObject({ stage: 'normalize', error_class: 'SchemaViolation' });
    // Das Result selbst bleibt vertragstreu.
    expect(validateCrawlResult(result)).toBe(true);
  });
});
