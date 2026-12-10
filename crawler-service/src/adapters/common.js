/**
 * Gemeinsame Adapter-Helfer: AdapterError, Listing-Pagination, JSON-LD-
 * Extraktion, HTML-Link-Heuristik und URL-Ableitungen fuer die ATS-APIs.
 */
import { load } from 'cheerio';
import { collapseWhitespace, nullIfEmpty, toAbsoluteUrl } from '../normalize.js';

export class AdapterError extends Error {
  /**
   * @param {string} message
   * @param {string} [errorClass] z. B. "InvalidAdapterConfig", "PlaywrightUnavailable"
   */
  constructor(message, errorClass = 'AdapterError') {
    super(message);
    this.name = 'AdapterError';
    this.errorClass = errorClass;
  }
}

/** Harte Obergrenze fuer max_pages, damit ein Task das Budget nicht sprengt. */
export const MAX_PAGES_CAP = 50;

/**
 * Listing-URLs fuer generische Adapter: Start-URL plus optional
 * adapter_config.list_urls oder adapter_config.page_param (z. B. "page").
 * Nie mehr als max_pages Seiten.
 *
 * @param {object} careerSource
 * @returns {string[]}
 */
export function listingPages(careerSource) {
  const requested = Number(careerSource.max_pages ?? 10);
  const maxPages = Math.min(
    Number.isFinite(requested) && requested >= 1 ? Math.floor(requested) : 10,
    MAX_PAGES_CAP
  );
  const config = careerSource.adapter_config ?? {};
  const start = String(careerSource.career_url);

  if (typeof config.page_param === 'string' && config.page_param.trim() !== '') {
    const pages = [];
    for (let page = 1; page <= maxPages; page += 1) {
      try {
        const url = new URL(start);
        url.searchParams.set(config.page_param.trim(), String(page));
        pages.push(url.toString());
      } catch {
        break;
      }
    }
    return pages;
  }

  const pages = [start];
  const extra = Array.isArray(config.list_urls) ? config.list_urls : [];
  for (const candidate of extra) {
    if (pages.length >= maxPages) {
      break;
    }
    const absolute = toAbsoluteUrl(String(candidate), start);
    if (absolute) {
      pages.push(absolute);
    }
  }
  return pages.slice(0, maxPages);
}

/**
 * Extrahiert alle application/ld+json-Objekte einer Seite (auch Arrays).
 *
 * @param {string} html
 * @returns {any[]} ungeparste JSON-LD-Objekte (fehlerhafte Bloecke werden uebersprungen)
 */
export function extractJsonLdObjects(html) {
  const $ = load(String(html ?? ''));
  const objects = [];
  $('script[type="application/ld+json"]').each((_, element) => {
    const raw = $(element).text();
    if (collapseWhitespace(raw) === '') {
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        objects.push(...parsed);
      } else {
        objects.push(parsed);
      }
    } catch {
      // Kaputter JSON-LD-Block: ignorieren (kommt auf echten Seiten vor).
    }
  });
  return objects;
}

/**
 * Sammelt rekursiv alle JobPosting-Objekte (inkl. @graph, Arrays, ItemList).
 *
 * @param {any[]} objects
 * @returns {object[]}
 */
export function collectJobPostings(objects) {
  /** @type {object[]} */
  const found = [];
  const seen = new Set();

  function walk(node) {
    if (Array.isArray(node)) {
      node.forEach(walk);
      return;
    }
    if (!node || typeof node !== 'object') {
      return;
    }
    const type = node['@type'];
    const types = Array.isArray(type) ? type : type ? [type] : [];
    if (types.some((entry) => String(entry).toLowerCase() === 'jobposting') && !seen.has(node)) {
      seen.add(node);
      found.push(node);
    }
    for (const value of Object.values(node)) {
      if (value && typeof value === 'object') {
        walk(value);
      }
    }
  }

  walk(objects);
  return found;
}

const DEFAULT_JOB_KEYWORDS = [
  'job',
  'stelle',
  'stellen',
  'karriere',
  'career',
  'position',
  'stelleangebot',
  'stellenangebot',
  'vacature',
  'offre',
];

/** Keywords, die als ganzer Hostname-Label Karriere-URL signalisieren. */
const CAREER_HOST_LABELS = ['job', 'jobs', 'stellen', 'karriere', 'career', 'position'];

/**
 * Erkennt Karriere-URLs auch dann, wenn das Keyword ein Hostname-Label ist
 * (https://jobs.mercedes-benz.com/ -> "jobs" vor dem Punkt) statt ein
 * Pfadsegment (/karriere/...). Frueher wurde nur der Pfad geprueft – reine
 * SPA-Startseiten auf Karriere-Subdomains fielen dadurch durch.
 *
 * @param {unknown} rawUrl
 * @returns {boolean}
 */
export function looksLikeCareerUrl(rawUrl) {
  const text = String(rawUrl ?? '');
  let pathname = text;
  let labels = [];
  try {
    const url = new URL(text);
    pathname = `${url.pathname}${url.search}`;
    labels = url.hostname.toLowerCase().split('.');
  } catch {
    // Keine absolute URL – nur am Pfad pruefen (Verhalten wie bisher).
  }
  if (/(^|\/)(jobs?|stellen|karriere|career|position)(\/|$|\?|#)/i.test(pathname)) {
    return true;
  }
  return labels.some((label) => CAREER_HOST_LABELS.includes(label));
}

/**
 * Findet Stellenlinks auf einer Uebersichtsseite per Heuristik:
 * a[href] mit Job-Keyword im Pfad/Query oder im Linktext. Optionaler
 * link_selector (adapter_config.link_selector) erzwingt eine CSS-Selektion.
 *
 * @param {string} html
 * @param {string} baseUrl
 * @param {{linkSelector?: string|null, keywords?: string[]}} [options]
 * @returns {Array<{url: string, text: string}>}
 */
export function jobLinksFromHtml(html, baseUrl, { linkSelector = null, keywords = DEFAULT_JOB_KEYWORDS } = {}) {
  const $ = load(String(html ?? ''));
  const out = [];
  const seen = new Set();
  const nodes = linkSelector ? $(linkSelector).toArray() : $('a[href]').toArray();

  for (const element of nodes) {
    const href = $(element).attr('href');
    const absolute = toAbsoluteUrl(href, baseUrl);
    if (!absolute) {
      continue;
    }
    let parsed;
    try {
      parsed = new URL(absolute);
    } catch {
      continue;
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      continue;
    }
    // Nur Links auf derselben Domain (inkl. Subdomains); Footer/Nav zu anderen
    // Hosts (LinkedIn etc.) sind keine Stellenanzeigen.
    try {
      const baseHost = new URL(baseUrl).hostname.toLowerCase().replace(/^www\./, '');
      const linkHost = parsed.hostname.toLowerCase().replace(/^www\./, '');
      if (linkHost !== baseHost && !linkHost.endsWith(`.${baseHost}`) && !baseHost.endsWith(`.${linkHost}`)) {
        continue;
      }
    } catch {
      continue;
    }
    if (absolute.split('#')[0] === String(baseUrl).split('#')[0]) {
      continue;
    }
    const text = collapseWhitespace($(element).text());
    const haystack = `${parsed.pathname} ${parsed.search} ${text}`.toLowerCase();
    if (linkSelector === null && !keywords.some((keyword) => haystack.includes(keyword))) {
      continue;
    }
    if (seen.has(absolute)) {
      continue;
    }
    seen.add(absolute);
    out.push({ url: absolute, text });
  }
  return out;
}

/**
 * Leitet den Greenhouse board_token aus adapter_config oder career_url ab
 * (boards.greenhouse.io/{token}, job-boards.greenhouse.io/{token}, embed?for={token}).
 * Pfad-Ableitung NUR auf Greenhouse-Hosts – sonst haetten fremde Karriere-URLs
 * plötzlich ein "board_token" und der Crawler wuerde die API aufrufen.
 *
 * @param {object} careerSource
 * @returns {string|null}
 */
export function greenhouseBoardToken(careerSource) {
  const config = careerSource.adapter_config ?? {};
  const configured = nullIfEmpty(config.board_token);
  if (configured) {
    return configured;
  }
  try {
    const url = new URL(String(careerSource.career_url));
    const forParam = nullIfEmpty(url.searchParams.get('for'));
    if (forParam) {
      return forParam;
    }
    const host = url.hostname.toLowerCase();
    const isGreenhouseHost =
      host.endsWith('.greenhouse.io') || host === 'greenhouse.io';
    if (!isGreenhouseHost) {
      return null;
    }
    const segments = url.pathname.split('/').filter(Boolean);
    const first = nullIfEmpty(segments[0]);
    if (first && !['embed', 'jobs', 'job'].includes(first.toLowerCase())) {
      return first;
    }
    if (host.endsWith('.greenhouse.io')) {
      const sub = host.slice(0, -'.greenhouse.io'.length);
      if (sub && !['boards', 'job-boards', 'boards-api', 'www'].includes(sub)) {
        return sub;
      }
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Leitet den Lever-Company-Slug aus adapter_config oder career_url ab
 * (jobs.lever.co/{company}/...). Pfad-Ableitung NUR auf Lever-Hosts.
 *
 * @param {object} careerSource
 * @returns {string|null}
 */
export function leverCompany(careerSource) {
  const config = careerSource.adapter_config ?? {};
  const configured = nullIfEmpty(config.company);
  if (configured) {
    return configured;
  }
  try {
    const url = new URL(String(careerSource.career_url));
    const host = url.hostname.toLowerCase();
    if (!(host.endsWith('.lever.co') || host === 'lever.co')) {
      return null;
    }
    return nullIfEmpty(url.pathname.split('/').filter(Boolean)[0]);
  } catch {
    return null;
  }
}

/**
 * Leitet das Personio-Subdomain aus adapter_config oder career_url ab
 * ({subdomain}.jobs.personio.de/xml).
 *
 * @param {object} careerSource
 * @returns {string|null}
 */
export function personioSubdomain(careerSource) {
  const config = careerSource.adapter_config ?? {};
  const configured = nullIfEmpty(config.subdomain);
  if (configured) {
    return configured;
  }
  try {
    const url = new URL(String(careerSource.career_url));
    const host = url.hostname.toLowerCase();
    const suffix = '.jobs.personio.de';
    if (host.endsWith(suffix)) {
      return nullIfEmpty(host.slice(0, -suffix.length));
    }
    if (host === 'jobs.personio.de') {
      return nullIfEmpty(url.pathname.split('/').filter(Boolean)[0]);
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Gemeinsame ATS-Erkennung ueber URL-Muster + HTML-Marker. Das URL-Muster
 * wird gegen die volle URL und gegen den Hostnamen geprueft.
 *
 * @param {object} params
 * @param {string} params.url
 * @param {string|null} params.html
 * @param {string} params.provider
 * @param {string} params.adapterType
 * @param {RegExp} params.urlPattern
 * @param {RegExp} params.htmlPattern
 * @param {string} params.urlLabel
 * @param {string} params.htmlLabel
 * @returns {{ats_provider: string, adapter_type: string, confidence: number, evidence: string[]}|null}
 */
export function detectByUrlAndHtml({ url, html, provider, adapterType, urlPattern, htmlPattern, urlLabel, htmlLabel }) {
  const evidence = [];
  let confidence = 0;
  const urlText = String(url);
  let hostname = '';
  try {
    hostname = new URL(urlText).hostname.toLowerCase();
  } catch {
    hostname = '';
  }
  if (urlPattern.test(urlText) || (hostname !== '' && urlPattern.test(hostname))) {
    confidence = 0.95;
    evidence.push(urlLabel);
  }
  if (html && htmlPattern.test(html)) {
    confidence = Math.max(confidence, 0.7);
    evidence.push(htmlLabel);
  }
  if (evidence.length === 0) {
    return null;
  }
  if (evidence.length > 1) {
    confidence = 0.97;
  }
  return { ats_provider: provider, adapter_type: adapterType, confidence, evidence };
}

export { DEFAULT_JOB_KEYWORDS };
