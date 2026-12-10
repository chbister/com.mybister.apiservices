/**
 * Sitemap-Discovery fuer die generischen Adapter.
 *
 * Motivation: Karrierportale wie https://jobs.mercedes-benz.com/ liefern
 * leere SPA-Listenseiten (kein einziges Stellenlink im HTML), veroeffentlichen
 * aber eine Sitemap mit allen Job-Detail-URLs (robots.txt "Sitemap:"-Hinweis
 * -> Sitemap-Index -> Sub-Sitemaps -> <url><loc>). Die Detailseiten sind
 * SSR und enthalten JSON-LD/Markup – geparset wird also ueber die
 * bestehenden fetchJob/normalizeJob-Pfade, nur die Discovery kommt aus der
 * Sitemap.
 *
 * Fortsetzung ueber mehrere Laeufe (der Service ist stateless):
 * - adapter_config.max_jobs begrenzt JEEN Lauf (Default 50),
 * - adapter_config.seen_urls enthaelt die bereits gesehenen URLs (type
 *   original_url der frueheren Results); Sitemap-Eintraege danach werden
 *   uebersprungen. So decken mehrere Laeufe gemeinsam den vollen Satz.
 */
import { XMLParser } from 'fast-xml-parser';
import { nullIfEmpty, toAbsoluteUrl } from '../normalize.js';

/** Harte Obergrenze fuer max_jobs je Lauf (Sicherheitsnetz, wie MAX_PAGES_CAP). */
export const MAX_JOBS_CAP = 1000;

/** Default-Limit je Lauf, wenn adapter_config.max_jobs fehlt. */
export const DEFAULT_MAX_JOBS = 50;

/** Maximale Anzahl aufgeloester Sub-Sitemaps eines Index. */
export const MAX_SUB_SITEMAPS = 10;

const parser = new XMLParser({
  ignoreAttributes: true,
  removeNSPrefix: true,
  parseTagValue: false,
  trimValues: true,
});

/**
 * Normalisiert eine URL als Vergleichsschluessel (Host lowercase,
 * abschliessender Slash weg) – fuer seen_urls und den Ausschluss der
 * Start-URL.
 *
 * @param {unknown} rawUrl
 * @returns {string}
 */
export function normalizeUrlKey(rawUrl) {
  try {
    const url = new URL(String(rawUrl));
    let pathname = url.pathname;
    if (pathname.length > 1 && pathname.endsWith('/')) {
      pathname = pathname.slice(0, -1);
    }
    return `${url.protocol}//${url.hostname.toLowerCase()}${pathname}${url.search}`;
  } catch {
    return String(rawUrl ?? '').trim();
  }
}

/**
 * Parst Sitemap-XML (urlset oder sitemapindex) mit fast-xml-parser.
 * Fehlerhafte/leere Eingaben liefern {type: null, entries: []} – die
 * Einzelteile faengt der Aufrufer als Discover-Fehler ab.
 *
 * @param {string} xml
 * @param {string|null} [baseUrl] Basis fuer relative <loc>-Angaben
 * @returns {{type: 'urlset'|'index'|null, entries: Array<{loc: string, lastmod: string|null}>}}
 */
export function parseSitemapXml(xml, baseUrl = null) {
  const empty = { type: null, entries: [] };
  const text = String(xml ?? '');
  if (text.trim() === '') {
    return empty;
  }
  let doc;
  try {
    doc = parser.parse(text);
  } catch {
    return empty;
  }
  if (!doc || typeof doc !== 'object') {
    return empty;
  }

  const asArray = (value) => {
    if (value === undefined || value === null) {
      return [];
    }
    return Array.isArray(value) ? value : [value];
  };

  if (doc.sitemapindex) {
    const nodes = asArray(doc.sitemapindex.sitemap);
    return { type: 'index', entries: collectNodes(nodes, baseUrl) };
  }
  if (doc.urlset) {
    const nodes = asArray(doc.urlset.url);
    return { type: 'urlset', entries: collectNodes(nodes, baseUrl) };
  }
  return empty;
}

/**
 * Wandelt <url>-/<sitemap>-Knoten in {loc, lastmod}-Eintraege um.
 *
 * @param {any[]} nodes
 * @param {string|null} baseUrl
 * @returns {Array<{loc: string, lastmod: string|null}>}
 */
function collectNodes(nodes, baseUrl) {
  const entries = [];
  for (const node of nodes) {
    if (!node || typeof node !== 'object') {
      continue;
    }
    const rawLoc = nullIfEmpty(node.loc);
    if (!rawLoc) {
      continue;
    }
    const loc = baseUrl ? toAbsoluteUrl(rawLoc, baseUrl) ?? rawLoc : rawLoc;
    entries.push({ loc, lastmod: nullIfEmpty(node.lastmod) });
  }
  return entries;
}

/**
 * Liest die Konfiguration des Sitemap-Pfads: aktiv, wenn
 * adapter_config.sitemap gesetzt ist (true = robots.txt-Hinweis suchen,
 * String = direkte Sitemap-URL) oder die career_url selbst auf .xml zeigt.
 *
 * @param {object} careerSource
 * @returns {{enabled: boolean, seed: string|null}} seed=null -> aus robots.txt
 */
export function sitemapSettings(careerSource) {
  const config = careerSource.adapter_config ?? {};
  const careerUrl = String(careerSource.career_url ?? '');

  if (config.sitemap === false) {
    return { enabled: false, seed: null };
  }
  if (typeof config.sitemap === 'string') {
    const trimmed = config.sitemap.trim();
    if (trimmed !== '') {
      return { enabled: true, seed: toAbsoluteUrl(trimmed, careerUrl) ?? trimmed };
    }
  }
  if (config.sitemap === true) {
    return { enabled: true, seed: null };
  }
  if (config.sitemap !== undefined) {
    // Ungueltiger Typ – validateConfiguration meldet das; hier nicht aktiv.
    return { enabled: false, seed: null };
  }
  try {
    const pathname = new URL(careerUrl).pathname.toLowerCase();
    if (pathname.endsWith('.xml')) {
      return { enabled: true, seed: careerUrl };
    }
  } catch {
    // Ungueltige career_url – andere Fehlerstellen melden das.
  }
  return { enabled: false, seed: null };
}

/**
 * max_jobs je Lauf: Default 50, hart gedeckelt durch MAX_JOBS_CAP.
 *
 * @param {object} careerSource
 * @returns {number}
 */
export function sitemapMaxJobs(careerSource) {
  const requested = Number(careerSource.adapter_config?.max_jobs ?? DEFAULT_MAX_JOBS);
  if (!Number.isFinite(requested) || requested < 1) {
    return DEFAULT_MAX_JOBS;
  }
  return Math.min(Math.floor(requested), MAX_JOBS_CAP);
}

/**
 * Holt eine XML-Ressource und drueckt Fehler in ctx.errors[] (analog zur
 * Listing-Pagination): kein Abbruch des ganzen Laufs bei Einzelproblemen.
 *
 * @param {object} ctx
 * @param {string} url
 * @param {string} label fuer die Fehlermeldung
 * @returns {Promise<{url: string, body: string}|null>}
 */
async function fetchXml(ctx, url, label) {
  try {
    const response = await ctx.http.get(url);
    if (!response.ok) {
      ctx.errors.push({
        stage: 'discover',
        error_class: 'HttpStatus',
        message: `${label} antwortet mit status ${response.status}`,
        url,
      });
      return null;
    }
    return { url: response.url ?? url, body: response.body ?? '' };
  } catch (err) {
    ctx.errors.push({
      stage: 'discover',
      error_class: err.errorClass ?? 'NetworkError',
      message: `${label} nicht abrufbar: ${String(err.message ?? err)}`,
      url,
    });
    return null;
  }
}

/**
 * Loest die Sitemap-Eintragsliste auf: robots.txt-Hinweis bzw. explizite
 * Seed-URL -> (ggf. Index) Sub-Sitemaps -> sortierte, deduplizierte
 * {loc, lastmod}-Liste. Nur aktiver Sitemap-Pfad; Fehler landen in
 * ctx.errors[].
 *
 * @param {object} ctx Adapter-Kontext (http, errors, robots, careerSource)
 * @returns {Promise<Array<{loc: string, lastmod: string|null}>>}
 */
export async function discoverSitemapEntries(ctx) {
  const { seed } = sitemapSettings(ctx.careerSource);
  let seedUrl = seed;
  if (!seedUrl) {
    const hints = ctx.robots?.getSitemaps
      ? await ctx.robots.getSitemaps(ctx.careerSource.career_url)
      : [];
    seedUrl = hints[0] ?? new URL('/sitemap.xml', ctx.careerSource.career_url).toString();
  }

  /** @type {Array<{loc: string, lastmod: string|null}>} */
  const collected = [];
  const seenKeys = new Set();
  const push = (entries) => {
    for (const entry of entries) {
      const key = normalizeUrlKey(entry.loc);
      if (seenKeys.has(key)) {
        continue;
      }
      seenKeys.add(key);
      collected.push(entry);
    }
  };

  const first = await fetchXml(ctx, seedUrl, 'Sitemap');
  if (!first) {
    return [];
  }
  const doc = parseSitemapXml(first.body, first.url);
  if (doc.type === 'urlset') {
    push(doc.entries);
  } else if (doc.type === 'index') {
    for (const child of doc.entries.slice(0, MAX_SUB_SITEMAPS)) {
      const sub = await fetchXml(ctx, child.loc, 'Sub-Sitemap');
      if (!sub) {
        continue;
      }
      const subDoc = parseSitemapXml(sub.body, sub.url);
      if (subDoc.type !== 'urlset') {
        ctx.errors.push({
          stage: 'discover',
          error_class: 'ParseError',
          message: 'Sub-Sitemap ist keine gueltige Sitemap (erwartet: urlset)',
          url: child.loc,
        });
        continue;
      }
      push(subDoc.entries);
    }
  } else {
    ctx.errors.push({
      stage: 'discover',
      error_class: 'ParseError',
      message: 'Antwort ist keine gueltige Sitemap (erwartet: urlset oder sitemapindex)',
      url: first.url,
    });
    return [];
  }

  // Deterministische Reihenfolge (lastmod wird bei jedem Deploy neu
  // geschrieben und eignet sich nicht als Ordnungsschluessel) – Voraussetzung
  // fuer reproduzierbare Laeufe ueber seen_urls.
  return collected.sort((a, b) => (a.loc < b.loc ? -1 : a.loc > b.loc ? 1 : 0));
}

/**
 * Zentrale Discovery-Funktion fuer die Adapter: gibt null zurueck, wenn der
 * Sitemap-Pfad NICHT aktiv ist (Adapter machen weiter mit listingPages());
 * sonst die finalen Job-URLs dieses Laufs (sortiert, gesehenes gefiltert,
 * nach max_jobs gekappt).
 *
 * @param {object} ctx
 * @returns {Promise<string[]|null>}
 */
export async function sitemapJobUrls(ctx) {
  const settings = sitemapSettings(ctx.careerSource);
  if (!settings.enabled) {
    return null;
  }
  const entries = await discoverSitemapEntries(ctx);

  const seenKeys = new Set(
    (Array.isArray(ctx.careerSource.adapter_config?.seen_urls)
      ? ctx.careerSource.adapter_config.seen_urls
      : []
    ).map((entry) => normalizeUrlKey(entry))
  );
  const careerKey = normalizeUrlKey(ctx.careerSource.career_url);
  const { pattern } = compilePattern(ctx.careerSource.adapter_config?.sitemap_url_pattern);
  const maxJobs = sitemapMaxJobs(ctx.careerSource);

  const urls = [];
  for (const entry of entries) {
    if (urls.length >= maxJobs) {
      break;
    }
    const key = normalizeUrlKey(entry.loc);
    if (key === careerKey) {
      continue; // Startseite ist keine Stellenanzeige.
    }
    if (seenKeys.has(key)) {
      continue;
    }
    if (pattern && !pattern.test(entry.loc)) {
      continue;
    }
    urls.push(entry.loc);
  }
  return urls;
}

/**
 * Prueft auf positive Ganzzahl – auch als Ziffer-String ("15"): Admin-UIs
 * (z. B. Filament-Formularfelder) speichern Zahlen gern als String, und
 * der Wert wuerde sonst erst spaeter (400 InvalidAdapterConfig) auffallen.
 *
 * @param {unknown} value
 * @returns {boolean}
 */
function isPositiveIntegerLike(value) {
  if (Number.isInteger(value)) {
    return value >= 1;
  }
  if (typeof value === 'string' && /^\d+$/.test(value.trim())) {
    return Number(value.trim()) >= 1;
  }
  return false;
}

/**
 * Gemeinsame Validierung der Sitemap-spezifischen adapter_config-Schluessel
 * fuer generic_jsonld und generic_html.
 *
 * @param {object} config adapter_config
 * @returns {string[]} Fehlermeldungen (leer = ok)
 */
export function validateSitemapConfig(config = {}) {
  const errors = [];
  if (config.sitemap !== undefined && typeof config.sitemap !== 'boolean' && typeof config.sitemap !== 'string') {
    errors.push('adapter_config.sitemap muss ein Boolean oder String sein');
  }
  if (config.max_jobs !== undefined && !isPositiveIntegerLike(config.max_jobs)) {
    errors.push('adapter_config.max_jobs muss eine Ganzzahl >= 1 sein');
  }
  if (config.seen_urls !== undefined) {
    const valid = Array.isArray(config.seen_urls) && config.seen_urls.every((entry) => typeof entry === 'string');
    if (!valid) {
      errors.push('adapter_config.seen_urls muss ein Array aus Strings sein');
    }
  }
  const { error } = compilePattern(config.sitemap_url_pattern);
  if (error) {
    errors.push(error);
  }
  return errors;
}

/**
 * Kompiliert adapter_config.sitemap_url_pattern (String-Regex) mit
 * Validierungsfehler statt Exception.
 *
 * @param {unknown} source
 * @returns {{pattern: RegExp|null, error: string|null}}
 */
export function compilePattern(source) {
  if (source === undefined || source === null || source === '') {
    return { pattern: null, error: null };
  }
  if (typeof source !== 'string') {
    return { pattern: null, error: 'adapter_config.sitemap_url_pattern muss ein String sein' };
  }
  try {
    return { pattern: new RegExp(source), error: null };
  } catch (err) {
    return { pattern: null, error: `adapter_config.sitemap_url_pattern ist kein gueltiger RegExp: ${String(err.message ?? err)}` };
  }
}
