/**
 * Test-Helfer: Stub-HTTP-Clients (Adapter-Ebene und fetch-Ebene), Stub-
 * Artefakt-Store und stille Logger. KEINE Netzwerk-Abhaengigkeit.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createLogger } from '../src/lib/logger.js';

const FIXTURES_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), 'fixtures');

/**
 * @param {string} name Dateiname in tests/fixtures
 * @returns {string} Inhalt
 */
export function fixture(name) {
  return fs.readFileSync(path.join(FIXTURES_DIR, name), 'utf8');
}

/**
 * Logger, dessen Zeilen gesammelt werden (kein Konsolen-Output).
 *
 * @returns {{logger: object, lines: Array<object>}}
 */
export function createTestLogger() {
  const lines = [];
  return {
    lines,
    logger: createLogger({ level: 'debug', sink: (line) => lines.push(JSON.parse(line)) }),
  };
}

/**
 * HttpResult im Format von lib/http.js.
 *
 * @param {string} url
 * @param {{status?: number, body?: string|null, contentType?: string|null,
 *   notModified?: boolean, redirectChain?: string[]}} [options]
 */
export function httpResult(url, { status = 200, body = '', contentType = 'text/html', notModified = false, redirectChain = null } = {}) {
  return {
    status,
    ok: status >= 200 && status < 300,
    contentType,
    url,
    body,
    headers: {},
    redirectChain: redirectChain ?? [url],
    notModified,
  };
}

/**
 * Stub fuer den Adapter-Kontext-Client ctx.http (Aufrufe werden aufgezeichnet).
 *
 * @param {Record<string, object|Function>|Map<string, object|Function>} routes URL -> Antwort
 * @param {{defaultResponse?: object}} [options]
 */
export function stubHttpClient(routes, { defaultResponse = null } = {}) {
  const calls = [];
  const lookup = routes instanceof Map ? (url) => routes.get(url) : (url) => routes[url];
  return {
    calls,
    userAgent: 'CareerGraphCrawler-Test/1.0',
    async get(url, options = {}) {
      calls.push({ url: String(url), options });
      const entry = lookup(String(url));
      if (typeof entry === 'function') {
        return entry(String(url), options);
      }
      if (entry) {
        return httpResult(String(url), entry);
      }
      if (defaultResponse) {
        return httpResult(String(url), defaultResponse);
      }
      throw Object.assign(new Error(`kein Stub fuer ${url}`), { errorClass: 'NetworkError' });
    },
    async postJson(url, body, options = {}) {
      calls.push({ url: String(url), options, method: 'POST', body });
      const entry = lookup(String(url));
      const resolved = typeof entry === 'function' ? entry(String(url), { ...options, body }) : entry;
      if (resolved) {
        return httpResult(String(url), resolved);
      }
      if (defaultResponse) {
        return httpResult(String(url), defaultResponse);
      }
      throw Object.assign(new Error(`kein Stub fuer ${url}`), { errorClass: 'NetworkError' });
    },
  };
}

/**
 * Stub fuer die fetch-Ebene (lib/http.js, callback.js). Liefert echte
 * Response-Objekte; Aufrufe werden aufgezeichnet.
 *
 * @param {Record<string, object|Function>|Map<string, object|Function>} routes
 */
export function stubFetch(routes) {
  const calls = [];
  const lookup = routes instanceof Map ? (url) => routes.get(url) : (url) => routes[url];
  const fn = async (url, options = {}) => {
    const target = String(url);
    calls.push({ url: target, options });
    const entry = lookup(target);
    const resolved = typeof entry === 'function' ? entry(target, options) : entry;
    if (!resolved) {
      throw Object.assign(new TypeError(`fetch failed: ${target}`), { cause: new Error('ECONNREFUSED') });
    }
    const { status = 200, body = '', headers = {} } = resolved;
    // Response erlaubt bei Null-Body-Statuscodes (204/205/304) keinen Body.
    const nullBodyStatus = status === 204 || status === 205 || status === 304;
    return new Response(nullBodyStatus ? null : body, { status, headers });
  };
  fn.calls = calls;
  return fn;
}

/**
 * Artefakt-Store-Stub, der Deskriptoren im crawl-result-Format liefert.
 *
 * @returns {{enabled: boolean, added: Array<object>, add: Function}}
 */
export function stubArtifacts() {
  const added = [];
  return {
    enabled: true,
    added,
    async add(input) {
      added.push(input);
      return {
        artifact_type: input.artifactType,
        storage_key: 'ri-artifacts/ab/abcdef',
        sha256: 'abcdef',
        file_size: Buffer.byteLength(input.body ?? ''),
        mime_type: input.mimeType,
        source_url: input.sourceUrl ?? null,
        source_job_id: input.sourceJobId ?? null,
        captured_at: new Date().toISOString(),
      };
    },
  };
}

/**
 * Adapter-Kontext fuer Adapter-Unit-Tests.
 *
 * @param {object} [options]
 */
export function makeAdapterCtx({
  careerSource = { career_url: 'https://acme.example/karriere', adapter_type: 'generic_html' },
  http = null,
  artifacts = null,
  errors = [],
  logger = createTestLogger().logger,
  robots = null,
  loadPlaywright = undefined,
} = {}) {
  return {
    careerSource,
    http: http ?? stubHttpClient({}),
    artifacts: artifacts ?? { enabled: false, add: async () => null },
    errors,
    logger,
    robots: robots ?? { isAllowed: async () => true },
    ratelimit: null,
    now: () => new Date('2026-11-30T12:00:00.000Z'),
    ...(loadPlaywright !== undefined ? { loadPlaywright } : {}),
  };
}

/**
 * DNS-Lookup-Stub: loest alles auf eine oeffentliche Adresse auf (SSRF-Pruefung
 * bleibt damit aktiv, ohne Netz).
 *
 * @param {string} [address]
 */
export function stubLookup(address = '93.184.216.34') {
  return async () => [{ address, family: 4 }];
}

/** Minimaler, valider UnifiedJob-Eingang fuer createUnifiedJob-Tests. */
export const SAMPLE_META = {
  crawledAt: '2026-11-30T12:00:00.000Z',
  http: { status: 200, content_type: 'text/html', url: 'https://acme.example/jobs/1' },
  listedOnUrl: 'https://acme.example/karriere',
};
