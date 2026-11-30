/**
 * Einfacher In-Memory-Rate-Limiter: pro Domain (Host) maximal
 * RATE_LIMIT_PER_DOMAIN Requests pro Sekunde (Default: 1).
 *
 * Jeder aufrufende Request reserviert ein Zeitfenster ("Slot") in einer
 * pro Domain gefuehrten Kette und wartet bis zu seinem Slot.
 */
const defaultSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * @param {object} [options]
 * @param {number} [options.requestsPerSecond] erlaubte Requests pro Sekunde und Domain.
 * @param {() => number} [options.now] in Tests austauschbar.
 * @param {(ms: number) => Promise<void>} [options.sleep] in Tests austauschbar.
 */
export function createRateLimiter({
  requestsPerSecond = 1,
  now = () => Date.now(),
  sleep = defaultSleep,
} = {}) {
  const rate = Number(requestsPerSecond);
  const intervalMs = 1000 / (Number.isFinite(rate) && rate > 0 ? rate : 1);
  /** @type {Map<string, number>} domain -> naechstes freies Zeitfenster */
  const slots = new Map();

  return {
    intervalMs,
    /**
     * Reserviert ein Zeitfenster fuer die Domain und wartet bis es erreicht ist.
     *
     * @param {string} domain
     * @returns {Promise<void>}
     */
    async acquire(domain) {
      const key = String(domain ?? '').toLowerCase();
      const current = now();
      const slot = Math.max(slots.get(key) ?? 0, current);
      slots.set(key, slot + intervalMs);
      const delay = slot - current;
      if (delay > 0) {
        await sleep(delay);
      }
    },
    /** Anzahl der belegten Domains (fuer Metriken/Tests). */
    size() {
      return slots.size;
    },
    /** Setzt alle Zeitfenster zurueck (fuer Tests). */
    reset() {
      slots.clear();
    },
  };
}
