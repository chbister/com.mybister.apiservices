/**
 * HTTP-Client fuer Crawl-Requests:
 * - SSRF-Validierung vor JEDEM Request und nach JEDEM Redirect (lib/ssrf.js),
 * - Redirects manuell, maximal MAX_REDIRECTS,
 * - Response-Groessenlimit (~5 MB) und Timeout (~20 s),
 * - Retry mit exponentiellem Backoff (max. 2 Retries, nur bei 5xx/Timeout),
 * - bedingte Requests (If-None-Match/If-Modified-Since) aus task.known_etags,
 * - konfigurierbarer User-Agent.
 */
import { assertSafeUrl } from './ssrf.js';

export const DEFAULT_USER_AGENT = 'CareerGraphCrawler/1.0 (+https://mybister.com/bot)';
export const DEFAULT_TIMEOUT_MS = 20_000;
export const DEFAULT_MAX_RESPONSE_BYTES = 5 * 1024 * 1024;
export const DEFAULT_MAX_REDIRECTS = 5;

const REDIRECT_STATUSES = new Set([301, 302, 303, 307, 308]);

export class HttpError extends Error {
  /**
   * @param {string} message
   * @param {string} errorClass z. B. "HttpStatus", "Timeout", "ResponseTooLarge"
   * @param {{status?: number|null, url?: string|null}} [info]
   */
  constructor(message, errorClass, { status = null, url = null } = {}) {
    super(message);
    this.name = 'HttpError';
    this.errorClass = errorClass;
    this.status = status;
    this.url = url;
  }
}

const defaultSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * @param {object} [options]
 * @param {string} [options.userAgent]
 * @param {number} [options.timeoutMs]
 * @param {number} [options.maxResponseBytes]
 * @param {number} [options.maxRedirects]
 * @param {number} [options.maxRetries]
 * @param {number} [options.retryBaseDelayMs]
 * @param {Function} [options.fetchImpl] in Tests austauschbar.
 * @param {Function} [options.sleep] in Tests austauschbar.
 * @param {Function} [options.lookup] DNS-Lookup fuer den SSRF-Guard (in Tests austauschbar).
 * @param {import('./ratelimit.js').createRateLimiter} [options.rateLimiter]
 */
export function createHttpClient({
  userAgent = DEFAULT_USER_AGENT,
  timeoutMs = DEFAULT_TIMEOUT_MS,
  maxResponseBytes = DEFAULT_MAX_RESPONSE_BYTES,
  maxRedirects = DEFAULT_MAX_REDIRECTS,
  maxRetries = 2,
  retryBaseDelayMs = 500,
  fetchImpl = globalThis.fetch,
  sleep = defaultSleep,
  lookup = undefined,
  rateLimiter = null,
} = {}) {
  const ssrfOptions = lookup ? { lookup } : {};
  /**
   * Liest den Body mit Groessenlimit aus.
   *
   * @param {Response} response
   * @returns {Promise<string|null>}
   */
  async function readBody(response) {
    if (response.status === 204 || response.status === 304) {
      return null;
    }
    const contentLength = Number(response.headers.get('content-length') ?? 0);
    if (contentLength > maxResponseBytes) {
      throw new HttpError(`Response zu gross (${contentLength} Bytes)`, 'ResponseTooLarge', {
        status: response.status,
        url: response.url,
      });
    }
    if (!response.body || typeof response.body.getReader !== 'function') {
      return await response.text();
    }
    const reader = response.body.getReader();
    const chunks = [];
    let total = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        total += value.byteLength;
        if (total > maxResponseBytes) {
          throw new HttpError(`Response zu gross (> ${maxResponseBytes} Bytes)`, 'ResponseTooLarge', {
            status: response.status,
            url: response.url,
          });
        }
        chunks.push(Buffer.from(value));
      }
    } finally {
      reader.releaseLock?.();
    }
    return Buffer.concat(chunks).toString('utf8');
  }

  /**
   * Einzelner Fetch-Versuch inkl. Rate-Limit.
   *
   * @param {URL} url
   * @param {object} options
   * @returns {Promise<Response>}
   */
  async function fetchOnce(url, { headers, method = 'GET', body = null }) {
    if (rateLimiter) {
      await rateLimiter.acquire(url.hostname);
    }
    return await fetchImpl(url.toString(), {
      method,
      headers,
      body,
      redirect: 'manual',
      signal: AbortSignal.timeout(timeoutMs),
    });
  }

  /**
   * GET mit Redirect-Verfolgung, Retries und SSRF-Pruefung je Hop.
   *
   * @param {string} rawUrl
   * @param {object} [options]
   * @param {Record<string, string>} [options.headers]
   * @param {{etag?: string|null, last_modified?: string|null}} [options.conditional]
   * @returns {Promise<{status: number, ok: boolean, contentType: string|null, url: string,
   *   body: string|null, headers: Record<string, string>, redirectChain: string[], notModified: boolean}>}
   */
  async function get(rawUrl, { headers = {}, conditional = null } = {}) {
    const requestHeaders = {
      'User-Agent': userAgent,
      Accept: '*/*',
      ...headers,
    };
    if (conditional?.etag) {
      requestHeaders['If-None-Match'] = String(conditional.etag);
    }
    if (conditional?.last_modified) {
      requestHeaders['If-Modified-Since'] = String(conditional.last_modified);
    }

    let current = await assertSafeUrl(rawUrl, ssrfOptions);
    const redirectChain = [];

    for (let hop = 0; hop <= maxRedirects; hop += 1) {
      redirectChain.push(current.toString());
      let response = null;
      let lastError = null;

      for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
        try {
          response = await fetchOnce(current, { headers: requestHeaders });
        } catch (err) {
          if (err instanceof HttpError && err.errorClass === 'ResponseTooLarge') {
            throw err;
          }
          lastError = err;
          // Timeout/Netzwerkfehler: retry-faehig.
          if (attempt < maxRetries) {
            await sleep(retryBaseDelayMs * 2 ** attempt);
            continue;
          }
          break;
        }
        if (response.status >= 500 && attempt < maxRetries) {
          await sleep(retryBaseDelayMs * 2 ** attempt);
          continue;
        }
        break;
      }

      if (!response) {
        const isTimeout = lastError?.name === 'TimeoutError' || lastError?.name === 'AbortError';
        throw new HttpError(
          isTimeout ? `Timeout nach ${timeoutMs} ms: ${current.toString()}` : `Netzwerkfehler: ${lastError?.message ?? lastError}`,
          isTimeout ? 'Timeout' : 'NetworkError',
          { url: current.toString() }
        );
      }

      if (REDIRECT_STATUSES.has(response.status)) {
        const location = response.headers.get('location');
        try {
          await response.body?.cancel?.();
        } catch {
          // Restdaten verwerfen – Fehler hier sind irrelevant.
        }
        if (!location) {
          throw new HttpError(`Redirect ohne Location-Header (${response.status})`, 'HttpStatus', {
            status: response.status,
            url: current.toString(),
          });
        }
        // SSRF-Pruefung des Redirect-Ziels, BEVOR angefragt wird.
        current = await assertSafeUrl(new URL(location, current).toString(), ssrfOptions);
        continue;
      }

      const body = await readBody(response);
      const headersRecord = {};
      response.headers.forEach((value, key) => {
        headersRecord[key] = value;
      });
      return {
        status: response.status,
        ok: response.status >= 200 && response.status < 300,
        contentType: response.headers.get('content-type'),
        url: current.toString(),
        body,
        headers: headersRecord,
        redirectChain,
        notModified: response.status === 304,
      };
    }

    throw new HttpError(`zu viele Redirects (max. ${maxRedirects})`, 'TooManyRedirects', {
      url: rawUrl,
    });
  }

  return {
    userAgent,
    get,
    /**
     * POST mit JSON-Body (z. B. Taleo Job-Board-API). Ohne Redirect-Folge
     * (3xx faellt in den Statuscode), aber mit SSRF-Pruefung, Rate-Limit,
     * Retries und Response-Limit wie bei GET.
     *
     * @param {string} rawUrl
     * @param {object} body JSON-serialisierbarer Request-Body
     * @param {object} [options]
     * @param {Record<string, string>} [options.headers]
     * @returns {Promise<{status: number, ok: boolean, contentType: string|null, url: string,
     *   body: string|null, headers: Record<string, string>, redirectChain: string[], notModified: boolean}>}
     */
    async postJson(rawUrl, body, { headers = {} } = {}) {
      const requestHeaders = {
        'User-Agent': userAgent,
        Accept: 'application/json',
        'Content-Type': 'application/json',
        ...headers,
      };

      const target = await assertSafeUrl(rawUrl, ssrfOptions);
      const redirectChain = [target.toString()];

      let response = null;
      let lastError = null;

      for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
        try {
          response = await fetchOnce(target, {
            headers: requestHeaders,
            method: 'POST',
            body: JSON.stringify(body ?? {}),
          });
        } catch (err) {
          if (err instanceof HttpError && err.errorClass === 'ResponseTooLarge') {
            throw err;
          }
          lastError = err;
          if (attempt < maxRetries) {
            await sleep(retryBaseDelayMs * 2 ** attempt);
            continue;
          }
          break;
        }
        if (response.status >= 500 && attempt < maxRetries) {
          await sleep(retryBaseDelayMs * 2 ** attempt);
          continue;
        }
        break;
      }

      if (!response) {
        const isTimeout = lastError?.name === 'TimeoutError' || lastError?.name === 'AbortError';
        throw new HttpError(
          isTimeout ? `Timeout nach ${timeoutMs} ms: ${target.toString()}` : `Netzwerkfehler: ${lastError?.message ?? lastError}`,
          isTimeout ? 'Timeout' : 'NetworkError',
          { url: target.toString() }
        );
      }

      const responseBody = await readBody(response);
      const headersRecord = {};
      response.headers.forEach((value, key) => {
        headersRecord[key] = value;
      });
      return {
        status: response.status,
        ok: response.status >= 200 && response.status < 300,
        contentType: response.headers.get('content-type'),
        url: target.toString(),
        body: responseBody,
        headers: headersRecord,
        redirectChain,
        notModified: false,
      };
    },

    /**
     * GET und JSON parsen; wirft HttpError("InvalidJson") bei kaputter Antwort.
     *
     * @param {string} rawUrl
     * @param {object} [options]
     * @returns {Promise<{response: object, data: any}>}
     */
    async getJson(rawUrl, options = {}) {
      const response = await get(rawUrl, options);
      try {
        return { response, data: JSON.parse(response.body ?? 'null') };
      } catch (err) {
        throw new HttpError(`ungueltiges JSON von ${response.url}: ${err.message}`, 'InvalidJson', {
          status: response.status,
          url: response.url,
        });
      }
    },
  };
}

/**
 * Ummantelt einen Client mit robots.txt-Pruefung. Jeder Request laeuft vorher
 * durch den robots-Checker; verbotene URLs wirfen einen HttpError
 * (errorClass "RobotsDisallowed").
 *
 * @param {object} options
 * @param {{get: Function}} options.client
 * @param {{isAllowed: Function}} options.robots
 * @param {Record<string, {etag?: string|null, last_modified?: string|null}>} [options.knownEtags]
 * @param {{pagesFetched: number}} [options.stats] wird pro abgeschlossenem Request erhoht.
 */
export function createGuardedClient({ client, robots, knownEtags = {}, stats = null }) {
  return {
    userAgent: client.userAgent,
    /**
     * @param {string} url
     * @param {object} [options]
     */
    async get(url, options = {}) {
      const allowed = await robots.isAllowed(url);
      if (!allowed) {
        throw new HttpError(`robots.txt verbietet den Zugriff: ${url}`, 'RobotsDisallowed', { url });
      }
      const conditional = options.conditional ?? knownEtags[url] ?? null;
      const response = await client.get(url, { ...options, conditional });
      if (stats) {
        stats.pagesFetched += 1;
      }
      return response;
    },

    /**
     * POST mit JSON-Body — ebenfalls robots-geprueft und statistisch erfasst.
     *
     * @param {string} url
     * @param {object} body
     * @param {object} [options]
     */
    async postJson(url, body, options = {}) {
      const allowed = await robots.isAllowed(url);
      if (!allowed) {
        throw new HttpError(`robots.txt verbietet den Zugriff: ${url}`, 'RobotsDisallowed', { url });
      }
      const response = await client.postJson(url, body, options);
      if (stats) {
        stats.pagesFetched += 1;
      }
      return response;
    },
  };
}
