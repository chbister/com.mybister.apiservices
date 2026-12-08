/**
 * Normalisierungs-Helfer fuer die Adapter: HTML -> Text, Whitespace kollabieren,
 * relative -> absolute URLs, Datums-Parsing nach ISO-8601, NULL statt ''.
 *
 * Bewusst OHNE inhaltliche Normalisierung (kein Umsortieren von Textbausteinen,
 * keine Kanonisierung von Werten) – das macht spaeter die Management-App.
 */
import { load } from 'cheerio';

/**
 * Kollabiert alle Whitespace-Laeufe zu einem einzelnen Leerzeichen.
 *
 * @param {unknown} value
 * @returns {string}
 */
export function collapseWhitespace(value) {
  return String(value ?? '').replace(/\s+/g, ' ').trim();
}

/**
 * HTML -> Klartext (script/style/noscript entfernt, Whitespace kollabiert).
 * Gibt null zurueck, wenn kein Text uebrig bleibt.
 *
 * @param {unknown} html
 * @returns {string|null}
 */
export function htmlToText(html) {
  if (html === null || html === undefined) {
    return null;
  }
  const raw = String(html);
  if (collapseWhitespace(raw) === '') {
    return null;
  }
  const $ = load(raw);
  $('script, style, noscript').remove();
  // Blockelemente mit Leerzeichen trennen, damit z. B. Listeneintraege beim
  // Text-Extrakt nicht aneinanderkleben; Whitespaces kollabieren danach.
  $('br, p, div, li, ul, ol, h1, h2, h3, h4, h5, h6, tr, section, article').each((_, element) => {
    $(element).after(' ');
  });
  const text = collapseWhitespace($.root().text());
  return text === '' ? null : text;
}

/**
 * Leere Werte -> null (nie leere Strings ins Ergebnis).
 *
 * @param {unknown} value
 * @returns {string|null}
 */
export function nullIfEmpty(value) {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value === 'number') {
    return Number.isFinite(value) ? String(value) : null;
  }
  if (typeof value !== 'string') {
    return null;
  }
  const trimmed = value.trim();
  return trimmed === '' ? null : trimmed;
}

/**
 * Relative -> absolute URL. Gibt null zurueck, wenn unloesbar oder kein http(s).
 *
 * @param {string} href
 * @param {string} base
 * @returns {string|null}
 */
export function toAbsoluteUrl(href, base) {
  const raw = nullIfEmpty(href);
  if (!raw) {
    return null;
  }
  try {
    const url = new URL(raw, base);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') {
      return null;
    }
    return url.toString();
  } catch {
    return null;
  }
}

/**
 * Datums-Parsing -> ISO-8601-String oder null. Akzeptiert: ISO/RFC-Strings,
 * deutsche Datumsformate (DD.MM.YYYY[.]), Epoch-Millis (Zahl) und Date-Objekte.
 *
 * @param {unknown} value
 * @returns {string|null}
 */
export function toIsoDate(value) {
  if (value === null || value === undefined || value === '') {
    return null;
  }
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value.toISOString();
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      return null;
    }
    // Sekunden-Epochs haben <= 11 Stellen, Millis >= 12.
    const millis = value < 1e12 ? value * 1000 : value;
    const date = new Date(millis);
    return Number.isNaN(date.getTime()) ? null : date.toISOString();
  }
  if (typeof value !== 'string') {
    return null;
  }
  const raw = value.trim();
  if (raw === '') {
    return null;
  }
  if (/^\d{12,}$/.test(raw)) {
    return toIsoDate(Number(raw));
  }
  const de = /^(\d{1,2})\.(\d{1,2})\.(\d{4})(?:\D|$)/.exec(raw);
  if (de) {
    const date = new Date(Date.UTC(Number(de[3]), Number(de[2]) - 1, Number(de[1])));
    return Number.isNaN(date.getTime()) ? null : date.toISOString();
  }
  const parsed = Date.parse(raw);
  if (Number.isNaN(parsed)) {
    return null;
  }
  return new Date(parsed).toISOString();
}

/**
 * Entfernt Duplikate und leere Eintraege aus einer String-Liste.
 *
 * @param {unknown[]} values
 * @returns {string[]}
 */
export function uniqueStrings(values) {
  const out = [];
  const seen = new Set();
  for (const value of values ?? []) {
    const text = nullIfEmpty(value);
    if (text && !seen.has(text)) {
      seen.add(text);
      out.push(text);
    }
  }
  return out;
}

/**
 * Verbindet Werte mit einem Separator; null, wenn nichts uebrig bleibt.
 *
 * @param {unknown[]} values
 * @param {string} separator
 * @returns {string|null}
 */
export function joinOrNull(values, separator = ', ') {
  const parts = uniqueStrings(values);
  return parts.length > 0 ? parts.join(separator) : null;
}

/**
 * Rendert Gehaltsangaben unterschiedlicher ATS zu einem kurzen Quelltext
 * (z. B. "50000-70000 EUR yearly"). Strukturierte Werte werden 1:1 uebernommen,
 * nicht umgerechnet. Gibt null zurueck, wenn keine Angabe erkennbar ist.
 *
 * @param {unknown} salary
 * @returns {string|null}
 */
export function formatSalary(salary) {
  if (salary === null || salary === undefined) {
    return null;
  }
  if (typeof salary === 'string') {
    return nullIfEmpty(salary);
  }
  if (Array.isArray(salary)) {
    return joinOrNull(salary.map((entry) => formatSalary(entry)), ' | ');
  }
  if (typeof salary !== 'object') {
    return null;
  }
  const parts = [];
  let min = null;
  let max = null;
  let unit = null;
  let currency = null;
  if (salary.value && typeof salary.value === 'object') {
    // schema.org baseSalary: { currency, value: { minValue, maxValue, unitText } }
    min = salary.value.minValue ?? null;
    max = salary.value.maxValue ?? null;
    if (min === null && max === null && salary.value.value !== undefined) {
      min = salary.value.value;
    }
    unit = salary.value.unitText ?? null;
    currency = salary.value.currency ?? salary.currency ?? null;
  } else {
    // z. B. Personio salaryInformation: { min, max, currencyCode, type }
    min = salary.min ?? salary.minValue ?? null;
    max = salary.max ?? salary.maxValue ?? null;
    unit = salary.type ?? salary.unitText ?? null;
    currency = salary.currencyCode ?? salary.currency ?? null;
    if (min === null && max === null && salary.value !== undefined) {
      min = salary.value;
    }
  }
  const range = [min, max].filter((part) => part !== null && part !== undefined && part !== '');
  if (range.length > 0) {
    parts.push(range.join('-'));
  }
  const currencyText = nullIfEmpty(currency);
  if (currencyText) {
    parts.push(currencyText);
  }
  const unitText = nullIfEmpty(unit);
  if (unitText) {
    parts.push(unitText);
  }
  return parts.length > 0 ? parts.join(' ') : null;
}

const SOURCE_DEFAULTS = {
  job_title: null,
  job_description: null,
  responsibilities: null,
  requirements: null,
  benefits: null,
  department: null,
  business_unit: null,
  employment_type: null,
  seniority_level: null,
  location: null,
  locations: [],
  country: null,
  remote_policy: null,
  salary_information: null,
  language: null,
  published_date: null,
  expiration_date: null,
  application_url: null,
};

const DERIVED_DEFAULTS = {
  canonical_url: null,
  normalized_language: null,
  adapter_type: null,
};

/**
 * Baut einen UnifiedJob-Skelett (contracts/unified-job.v1.schema.json) und
 * fuellt alle fehlenden Angaben mit null – es werden nie Werte erfunden.
 *
 * @param {object} input
 * @returns {object} UnifiedJob
 */
export function createUnifiedJob(input) {
  const sourceInput = input.source ?? {};
  const source = { ...SOURCE_DEFAULTS };
  for (const [key, value] of Object.entries(sourceInput)) {
    if (!(key in SOURCE_DEFAULTS)) {
      continue;
    }
    if (key === 'locations') {
      source.locations = uniqueStrings(value);
      continue;
    }
    source[key] = value === undefined ? null : value;
  }

  const observedInput = input.observed ?? {};
  return {
    schema_version: '1.0',
    source_job_id: String(input.source_job_id),
    original_url: String(input.original_url),
    external_reference_number: nullIfEmpty(input.external_reference_number),
    source,
    observed: {
      crawled_at: String(observedInput.crawled_at),
      original_url: String(observedInput.original_url),
      http_status: observedInput.http_status ?? null,
      content_type: observedInput.content_type ?? null,
      listed_on_url: observedInput.listed_on_url ?? null,
    },
    derived: { ...DERIVED_DEFAULTS, ...(input.derived ?? {}) },
    source_metadata: input.source_metadata ?? {},
  };
}
