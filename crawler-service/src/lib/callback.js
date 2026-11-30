/**
 * Lieferung des CrawlResult an task.callback_url (signierte URL der
 * Management-App): POST JSON mit User-Agent und X-Crawl-Task-Id.
 *
 * Bis zu 3 Zustellversuche mit exponentiellem Backoff; bei anhaltendem
 * Fehlschlag meldet der Aufrufer "failed" in der Task-Map.
 *
 * Hinweis: bewusst OHNE SSRF-Guard – die callback_url ist eine interne,
 * signierte URL der Management-App (im Docker-Netz durchaus privat).
 */
export const CALLBACK_MAX_ATTEMPTS = 3;
export const CALLBACK_BASE_DELAY_MS = 500;

const defaultSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * @param {object} options
 * @param {string} options.callbackUrl
 * @param {string} options.taskId
 * @param {object} options.result CrawlResult (wird als JSON geschickt)
 * @param {string} options.userAgent
 * @param {Function} [options.fetchImpl] in Tests austauschbar.
 * @param {Function} [options.sleep] in Tests austauschbar.
 * @param {number} [options.maxAttempts]
 * @param {number} [options.timeoutMs]
 * @returns {Promise<{delivered: boolean, attempts: number, status: number|null, error: string|null}>}
 */
export async function deliverCallback({
  callbackUrl,
  taskId,
  result,
  userAgent,
  fetchImpl = globalThis.fetch,
  sleep = defaultSleep,
  maxAttempts = CALLBACK_MAX_ATTEMPTS,
  timeoutMs = 30_000,
}) {
  let lastError = null;
  let lastStatus = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      const response = await fetchImpl(callbackUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'User-Agent': userAgent,
          'X-Crawl-Task-Id': taskId,
        },
        body: JSON.stringify(result),
        signal: AbortSignal.timeout(timeoutMs),
      });
      lastStatus = response.status;
      try {
        await response.body?.cancel?.();
      } catch {
        // Antwortbody verwerfen – irrelevant fuer den Zustellstatus.
      }
      if (response.status >= 200 && response.status < 300) {
        return { delivered: true, attempts: attempt, status: response.status, error: null };
      }
      lastError = `callback antwortet mit status ${response.status}`;
    } catch (err) {
      lastError = String(err.message ?? err);
    }
    if (attempt < maxAttempts) {
      await sleep(CALLBACK_BASE_DELAY_MS * 2 ** (attempt - 1));
    }
  }

  return { delivered: false, attempts: maxAttempts, status: lastStatus, error: lastError };
}
