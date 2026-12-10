/**
 * robots.txt-Unterstuetzung: einfacher Parser mit In-Prozess-Cache.
 *
 * - Regeln werden pro Host einmal abgerufen und gecacht (Default TTL 1 h).
 * - 404/410 auf robots.txt => alles erlaubt.
 * - Abruffehler (5xx/Timeout/Netzwerk) => erlaubt, aber Warnung im Log
 *   (der Crawl soll an einem kaputten robots.txt nicht scheitern).
 * - User-Agent-Gruppen: passende Gruppe hat Vorrang vor "*", innerhalb einer
 *   Gruppe gewinnt das laengste Match (Allow schlaegt Disallow bei Gleichstand).
 */
import { isBlockedHostname, SsrfError } from './ssrf.js';

const CACHE_TTL_MS = 60 * 60 * 1000;

/**
 * @param {string} userAgent
 * @returns {string} Produkt-Token (z. B. "CareerGraphCrawler")
 */
function productToken(userAgent) {
  const token = String(userAgent ?? '').split(/[\s/(]/)[0];
  return token.toLowerCase();
}

/**
 * Konvertiert eine robots.txt-Pfadregel in einen RegExp:
 * * = beliebige Zeichen, $ am Regeln-Ende = Ende des Pfads.
 *
 * @param {string} pattern
 * @returns {RegExp}
 */
function patternToRegExp(pattern) {
  let source = '';
  const chars = [...String(pattern)];
  chars.forEach((char, index) => {
    if (char === '*') {
      source += '.*';
      return;
    }
    if (char === '$' && index === chars.length - 1) {
      source += '$';
      return;
    }
    source += char.replace(/[.+?^${}()|[\]\\]/g, '\\$&');
  });
  return new RegExp(`^${source}`);
}

/**
 * Parst robots.txt in Gruppen aus { agents: string[], rules: [{allow, pattern}] }.
 *
 * @param {string} text
 * @returns {Array<{agents: string[], rules: Array<{allow: boolean, pattern: string}>}>}
 */
export function parseRobotsTxt(text) {
  const groups = [];
  let current = null;

  function startGroup() {
    const group = { agents: [], rules: [], sawRuleField: false };
    groups.push(group);
    current = group;
  }

  for (const rawLine of String(text ?? '').split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, '').trim();
    if (line === '') {
      continue;
    }
    const separator = line.indexOf(':');
    if (separator === -1) {
      continue;
    }
    const field = line.slice(0, separator).trim().toLowerCase();
    const value = line.slice(separator + 1).trim();

    if (field === 'user-agent') {
      // Mehrere User-agent-Zeilen teilen sich eine Regel-Gruppe; nach
      // Regelzeilen beginnt auch bei leeren Regeln ("Disallow:") eine neue Gruppe.
      if (!current || current.sawRuleField) {
        startGroup();
      }
      current.agents.push(value.toLowerCase());
      continue;
    }
    if (!current) {
      startGroup();
    }
    if (field === 'disallow') {
      current.sawRuleField = true;
      // "Disallow:" ohne Wert erlaubt alles.
      if (value !== '') {
        current.rules.push({ allow: false, pattern: value });
      }
      continue;
    }
    if (field === 'allow') {
      current.sawRuleField = true;
      if (value !== '') {
        current.rules.push({ allow: true, pattern: value });
      }
    }
  }
  return groups;
}

/**
 * Extrahiert "Sitemap:"-Hinweise aus robots.txt (Server-seitiger
 * Discovery-Hinweis, z. B. https://jobs.mercedes-benz.com/sitemap.xml).
 *
 * @param {string} text
 * @returns {string[]} absolute Sitemap-URLs (Reihenfolge wie in robots.txt)
 */
export function parseSitemapHints(text) {
  const hints = [];
  for (const rawLine of String(text ?? '').split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, '').trim();
    if (line === '') {
      continue;
    }
    const separator = line.indexOf(':');
    if (separator === -1) {
      continue;
    }
    const field = line.slice(0, separator).trim().toLowerCase();
    const value = line.slice(separator + 1).trim();
    if (field === 'sitemap' && value !== '') {
      hints.push(value);
    }
  }
  return hints;
}

/**
 * Prueft einen Pfad gegen die geparsten Gruppen.
 *
 * @param {Array<{agents: string[], rules: Array<{allow: boolean, pattern: string}>}>} groups
 * @param {string} path
 * @param {string} userAgent
 * @returns {{allowed: boolean, matched: string|null}}
 */
export function isPathAllowed(groups, path, userAgent) {
  const token = productToken(userAgent);
  const specific = groups.filter(
    (group) => group.agents.some((agent) => agent !== '*' && token.startsWith(agent))
  );
  const matching = specific.length > 0 ? specific : groups.filter((group) => group.agents.includes('*'));

  let best = null;
  for (const group of matching) {
    for (const rule of group.rules) {
      if (!patternToRegExp(rule.pattern).test(path)) {
        continue;
      }
      // Laengstes Muster gewinnt; bei Gleichstand gewinnt Allow.
      if (!best || rule.pattern.length > best.pattern.length ||
          (rule.pattern.length === best.pattern.length && rule.allow && !best.allow)) {
        best = rule;
      }
    }
  }
  if (!best) {
    return { allowed: true, matched: null };
  }
  return { allowed: best.allow, matched: `${best.allow ? 'Allow' : 'Disallow'}: ${best.pattern}` };
}

/**
 * Erzeugt einen robots.txt-Checker mit Prozess-Cache.
 *
 * @param {object} options
 * @param {{get: Function}} options.client HTTP-Client (SSRF- und Rate-Limit-faehig).
 * @param {object} options.logger
 * @param {string} [options.userAgent]
 * @param {() => number} [options.now]
 */
export function createRobotsChecker({ client, logger, userAgent = 'CareerGraphCrawler/1.0', now = () => Date.now() }) {
  /** @type {Map<string, {groups: Array, sitemaps: string[], fetchedAt: number}>} */
  const cache = new Map();

  /**
   * Ruft robots.txt fuer den Host ab (Cache, Default TTL 1 h).
   *
   * @param {URL} url
   * @returns {Promise<{groups: Array, sitemaps: string[]}>} Regeln und
   *   "Sitemap:"-Hinweise fuer den Host (leer = alles erlaubt, keine Sitemap).
   */
  async function rulesFor(url) {
    const origin = url.origin;
    const cached = cache.get(origin);
    if (cached && now() - cached.fetchedAt < CACHE_TTL_MS) {
      return { groups: cached.groups, sitemaps: cached.sitemaps };
    }

    let groups = [];
    let sitemaps = [];
    const robotsUrl = `${origin}/robots.txt`;
    try {
      const response = await client.get(robotsUrl);
      if (response.status === 200 && response.body) {
        groups = parseRobotsTxt(response.body);
        sitemaps = parseSitemapHints(response.body);
      }
    } catch (err) {
      if (err instanceof SsrfError || err.errorClass === 'SsrfBlocked') {
        // robots.txt intern/nicht erreichbar: nicht cachen, Request direkt sperren.
        throw err;
      }
      logger?.warn?.('robots.txt nicht abrufbar – Zugriff wird erlaubt', {
        url: robotsUrl,
        error: String(err.message ?? err),
      });
    }
    cache.set(origin, { groups, sitemaps, fetchedAt: now() });
    return { groups, sitemaps };
  }

  return {
    /**
     * @param {string} rawUrl
     * @returns {Promise<boolean>} true, wenn der Zugriff erlaubt ist.
     */
    async isAllowed(rawUrl) {
      const url = rawUrl instanceof URL ? rawUrl : new URL(String(rawUrl));
      // Hostnamen wie localhost duerfen hier nicht mehr landen (SSRF-Guard),
      // aber zur Sicherheit noch einmal ablehnen, statt Aufrufe zu provozieren.
      if (isBlockedHostname(url.hostname)) {
        return false;
      }
      const { groups } = await rulesFor(url);
      const path = `${url.pathname}${url.search}`;
      const { allowed, matched } = isPathAllowed(groups, path, userAgent);
      if (!allowed) {
        logger?.info?.('robots.txt verbietet den Zugriff', { url: url.toString(), rule: matched });
      }
      return allowed;
    },
    /**
     * "Sitemap:"-Hinweise des Hosts (leer, wenn robots.txt keine nennt,
     * nicht abrufbar ist oder der Host blockiert ist). Dient der
     * Sitemap-Discovery in den Adaptern und als Detect-Signal.
     *
     * @param {string} rawUrl beliebige URL des Hosts
     * @returns {Promise<string[]>}
     */
    async getSitemaps(rawUrl) {
      try {
        const url = rawUrl instanceof URL ? rawUrl : new URL(String(rawUrl));
        if (isBlockedHostname(url.hostname)) {
          return [];
        }
        const { sitemaps } = await rulesFor(url);
        return [...sitemaps];
      } catch {
        return [];
      }
    },
    /** Leert den Cache (fuer Tests). */
    clearCache() {
      cache.clear();
    },
  };
}
