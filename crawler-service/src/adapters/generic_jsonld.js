/**
 * Generischer JSON-LD-Adapter: extrahiert JobPosting-Objekte aus
 * application/ld+json-Bloecken (auch Arrays, @graph und ItemList).
 *
 * Pagination nur ueber max_pages aus der Start-URL bzw. adapter_config
 * (list_urls bzw. page_param) – KEINE Link-Folge ueber die Listing-Seiten
 * hinaus; gefolgt werden ausschliesslich JobPosting-Detail-URLs.
 */
import {
  collectJobPostings,
  detectByUrlAndHtml,
  extractJsonLdObjects,
  listingPages,
} from './common.js';
import {
  createUnifiedJob,
  formatSalary,
  htmlToText,
  joinOrNull,
  nullIfEmpty,
  toIsoDate,
  uniqueStrings,
} from '../normalize.js';

const TYPE = 'generic_jsonld';

/**
 * Formatiert eine schema.org-Adresse zu einem Ortsstring.
 *
 * @param {object} address
 * @returns {string|null}
 */
function formatAddress(address) {
  if (!address || typeof address !== 'object') {
    return null;
  }
  return joinOrNull([
    address.streetAddress,
    address.addressLocality,
    address.addressRegion,
    address.postalCode,
    address.addressCountry,
  ]);
}

/**
 * Liefert die JobLocation(s) eines JobPostings als Strings.
 *
 * @param {object} posting
 * @returns {string[]}
 */
function jobLocations(posting) {
  const raw = posting.jobLocation;
  const locations = Array.isArray(raw) ? raw : raw ? [raw] : [];
  return uniqueStrings(locations.map((entry) => formatAddress(entry?.address ?? entry)));
}

/**
 * Identifikator eines JobPostings (url bevorzugt, sonst identifier).
 *
 * @param {object} posting
 * @param {string} fallback
 * @returns {string}
 */
function postingId(posting, fallback) {
  const url = nullIfEmpty(posting.url);
  if (url) {
    return url;
  }
  const identifier = posting.identifier;
  if (typeof identifier === 'string' && identifier.trim() !== '') {
    return identifier.trim();
  }
  if (identifier && typeof identifier === 'object') {
    const value = nullIfEmpty(identifier.value) ?? nullIfEmpty(identifier.name);
    if (value) {
      return value;
    }
  }
  return fallback;
}

export default {
  type: TYPE,

  /**
   * @param {object} ctx
   * @param {string} url
   * @param {{html: string|null}|null} page
   */
  async detect(ctx, url, page = null) {
    const evidence = [];
    let confidence = 0;
    const html = page?.html ?? null;
    if (html) {
      const postings = collectJobPostings(extractJsonLdObjects(html));
      if (postings.length > 0) {
        confidence = 0.8;
        evidence.push(`JSON-LD JobPosting-Block gefunden (${postings.length})`);
      }
    }
    if (confidence === 0 && /\/(jobs?|stellen|karriere|career|position)(\/|$|\?)/i.test(String(url))) {
      confidence = 0.3;
      evidence.push('URL-Muster: Karrierepfad ohne ATS-Signale');
    }
    if (evidence.length === 0) {
      return null;
    }
    return { ats_provider: 'json-ld', adapter_type: TYPE, confidence, evidence };
  },

  /**
   * @param {object} config adapter_config
   * @returns {{valid: boolean, errors: string[]}}
   */
  validateConfiguration(config = {}) {
    const errors = [];
    if (config.page_param !== undefined && typeof config.page_param !== 'string') {
      errors.push('adapter_config.page_param muss ein String sein');
    }
    if (config.list_urls !== undefined && !Array.isArray(config.list_urls)) {
      errors.push('adapter_config.list_urls muss ein Array sein');
    }
    return { valid: errors.length === 0, errors };
  },

  /**
   * @param {object} ctx
   * @returns {Promise<Array<{source_job_id: string, url: string|null, raw: object}>>}
   */
  async discoverJobs(ctx) {
    const pages = listingPages(ctx.careerSource);
    const refs = [];
    const seen = new Set();

    for (const pageUrl of pages) {
      let response;
      try {
        response = await ctx.http.get(pageUrl);
      } catch (err) {
        ctx.errors.push({
          stage: 'discover',
          error_class: err.errorClass ?? 'NetworkError',
          message: `Listing-Seite nicht abrufbar: ${String(err.message ?? err)}`,
          url: pageUrl,
        });
        continue;
      }
      if (response.notModified) {
        ctx.errors.push({
          stage: 'discover',
          error_class: 'NotModified',
          message: 'Listing-Seite nicht veraendert (bedingter Abruf)',
          url: pageUrl,
        });
        continue;
      }
      if (!response.ok) {
        ctx.errors.push({
          stage: 'discover',
          error_class: 'HttpStatus',
          message: `Listing-Seite antwortet mit status ${response.status}`,
          url: pageUrl,
        });
        continue;
      }

      const postings = collectJobPostings(extractJsonLdObjects(response.body ?? ''));
      postings.forEach((posting, index) => {
        const sourceJobId = postingId(posting, `${response.url}#jobposting-${index}`);
        if (seen.has(sourceJobId)) {
          return;
        }
        seen.add(sourceJobId);
        refs.push({
          source_job_id: sourceJobId,
          url: nullIfEmpty(posting.url),
          raw: posting,
          listedOnUrl: response.url,
          http: { status: response.status, content_type: response.contentType, url: response.url },
        });
      });
    }
    return refs;
  },

  /**
   * Laedt die Detail-Seite (falls vorhanden) und bevorzugt deren JSON-LD;
   * bei Fehlern faellt der Job auf die Listing-Rohdaten zurueck.
   *
   * @param {object} ctx
   * @param {object} ref
   */
  async fetchJob(ctx, ref) {
    if (!ref.url || ref.url === ref.listedOnUrl) {
      return {
        raw: ref.raw,
        http: ref.http ?? { status: null, content_type: null, url: ref.url },
        listedOnUrl: ref.listedOnUrl ?? null,
      };
    }
    try {
      const response = await ctx.http.get(ref.url);
      if (response.ok && response.body) {
        await ctx.artifacts.add({
          artifactType: 'html',
          body: response.body,
          mimeType: 'text/html',
          sourceUrl: response.url,
          sourceJobId: ref.source_job_id,
        });
        const postings = collectJobPostings(extractJsonLdObjects(response.body));
        const detail = postings.find((posting) => nullIfEmpty(posting.url) === ref.url) ?? postings[0];
        return {
          raw: detail ?? ref.raw,
          http: {
            status: response.status,
            content_type: response.contentType,
            url: response.url,
          },
          listedOnUrl: ref.listedOnUrl ?? null,
        };
      }
      ctx.errors.push({
        stage: 'fetch',
        error_class: 'HttpStatus',
        message: `Detail-Seite antwortet mit status ${response.status} – Listing-Daten werden verwendet`,
        url: ref.url,
      });
    } catch (err) {
      ctx.errors.push({
        stage: 'fetch',
        error_class: err.errorClass ?? 'NetworkError',
        message: `Detail-Seite nicht abrufbar – Listing-Daten werden verwendet: ${String(err.message ?? err)}`,
        url: ref.url,
      });
    }
    return {
      raw: ref.raw,
      http: ref.http ?? { status: null, content_type: null, url: ref.url },
      listedOnUrl: ref.listedOnUrl ?? null,
    };
  },

  /**
   * @param {object} raw JobPosting (schema.org)
   * @param {object} meta
   * @returns {object} UnifiedJob
   */
  normalizeJob(raw, meta) {
    const originalUrl = nullIfEmpty(raw.url) ?? meta.http.url;
    const locations = jobLocations(raw);
    const salary = formatSalary(raw.baseSalary);
    const employmentType = Array.isArray(raw.employmentType)
      ? joinOrNull(raw.employmentType)
      : nullIfEmpty(raw.employmentType);
    const country =
      nullIfEmpty(raw.jobLocation?.address?.addressCountry) ??
      nullIfEmpty(raw.applicantLocationRequirements?.address?.addressCountry);

    return createUnifiedJob({
      source_job_id: postingId(raw, originalUrl),
      original_url: originalUrl,
      external_reference_number:
        typeof raw.identifier === 'string'
          ? nullIfEmpty(raw.identifier)
          : nullIfEmpty(raw.identifier?.value) ?? nullIfEmpty(raw.identifier?.name),
      source: {
        job_title: nullIfEmpty(raw.title),
        job_description: htmlToText(raw.description),
        responsibilities: htmlToText(raw.responsibilities),
        requirements: htmlToText(raw.qualifications),
        benefits: htmlToText(raw.benefits),
        employment_type: employmentType,
        location: locations[0] ?? null,
        locations,
        country,
        remote_policy: nullIfEmpty(raw.jobLocationType),
        salary_information: salary,
        language: Array.isArray(raw.inLanguage) ? joinOrNull(raw.inLanguage) : nullIfEmpty(raw.inLanguage),
        published_date: toIsoDate(raw.datePosted),
        expiration_date: toIsoDate(raw.validThrough),
        // directApply: false heisst, die Bewerbung laeuft ueber einen
        // externen Kanal – dann gibt es keine eigene Bewerbungs-URL.
        application_url: raw.directApply === false ? null : originalUrl,
      },
      observed: {
        crawled_at: meta.crawledAt,
        original_url: originalUrl,
        http_status: meta.http.status ?? null,
        content_type: meta.http.content_type ?? null,
        listed_on_url: meta.listedOnUrl ?? null,
      },
      derived: {
        canonical_url: originalUrl,
        normalized_language: null,
        adapter_type: TYPE,
      },
      source_metadata: raw,
    });
  },

  /**
   * @param {object} ctx
   * @returns {Promise<{ok: boolean, message: string}>}
   */
  async healthCheck(ctx) {
    try {
      const response = await ctx.http.get(ctx.careerSource.career_url);
      return { ok: response.ok, message: `Karriereseite status ${response.status}` };
    } catch (err) {
      return { ok: false, message: String(err.message ?? err) };
    }
  },
};
