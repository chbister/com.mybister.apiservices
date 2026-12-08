/**
 * Lever-Adapter (Postings API):
 * https://api.lever.co/v0/postings/{company}?mode=json
 *
 * Wie Greenhouse liefert der Listen-Endpunkt bereits die vollstaendigen
 * Postings (descriptionPlain, lists, categories, ...); fetchJob nutzt die
 * Discovery-Rohdaten ohne zweiten Abruf pro Posting.
 */
import {
  AdapterError,
  detectByUrlAndHtml,
  leverCompany,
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

const TYPE = 'lever';

/**
 * Rendert die Listen-Sektionen eines Lever-Postings (Titel + Bullets) zu Text.
 *
 * @param {Array<{text?: string, content?: unknown}>} lists
 * @returns {string|null}
 */
function renderLists(lists) {
  if (!Array.isArray(lists) || lists.length === 0) {
    return null;
  }
  const sections = lists.map((list) => {
    const title = nullIfEmpty(list?.text);
    const items = (Array.isArray(list?.content) ? list.content : [list?.content])
      .map((item) => htmlToText(item))
      .filter(Boolean);
    return joinOrNull([title, ...items], '\n');
  });
  return joinOrNull(sections, '\n\n');
}

export default {
  type: TYPE,

  /**
   * @param {object} ctx
   * @param {string} url
   * @param {{html: string|null}|null} page
   */
  async detect(ctx, url, page = null) {
    return detectByUrlAndHtml({
      url,
      html: page?.html ?? null,
      provider: 'lever',
      adapterType: TYPE,
      urlPattern: /(^|\.)(jobs\.lever\.co|dev\.lever\.co|api\.lever\.co|lever\.co)([:/]|$)/i,
      htmlPattern: /(jobs\.lever\.co|data-lever|lever[-_]co|api\.lever\.co)/i,
      urlLabel: 'URL-Muster: Lever-Host in der URL',
      htmlLabel: 'HTML-Marker: Lever-Script/Widget im Markup',
    });
  },

  /**
   * @param {object} config adapter_config
   * @returns {{valid: boolean, errors: string[]}}
   */
  validateConfiguration(config = {}) {
    const errors = [];
    const company = config.company;
    if (company !== undefined && company !== null) {
      if (typeof company !== 'string' || company.trim() === '') {
        errors.push('adapter_config.company muss ein nicht-leerer String sein');
      } else if (!/^[A-Za-z0-9_-]+$/.test(company.trim())) {
        errors.push('adapter_config.company enthaelt ungueltige Zeichen');
      }
    }
    return { valid: errors.length === 0, errors };
  },

  /**
   * @param {object} ctx
   * @returns {Promise<Array<{source_job_id: string, url: string|null, raw: object}>>}
   */
  async discoverJobs(ctx) {
    const company = leverCompany(ctx.careerSource);
    if (!company) {
      throw new AdapterError(
        'adapter_config.company fehlt und aus career_url liess sich kein Company-Slug ableiten',
        'InvalidAdapterConfig'
      );
    }
    const url = `https://api.lever.co/v0/postings/${encodeURIComponent(company)}?mode=json`;
    const response = await ctx.http.get(url);
    if (response.notModified) {
      throw new AdapterError('Not Modified (bedingter Abruf)', 'NotModified');
    }
    if (!response.ok) {
      throw new AdapterError(`Lever-API antwortet mit status ${response.status}`, 'HttpStatus');
    }
    await ctx.artifacts.add({
      artifactType: 'api_response',
      body: response.body ?? '',
      mimeType: 'application/json',
      sourceUrl: url,
    });

    let data;
    try {
      data = JSON.parse(response.body ?? '[]');
    } catch (err) {
      throw new AdapterError(`ungueltiges JSON von der Lever-API: ${err.message}`, 'InvalidJson');
    }
    const postings = Array.isArray(data) ? data : [];
    return postings
      .filter((posting) => posting && (posting.id !== undefined || nullIfEmpty(posting.hostedUrl)))
      .map((posting) => ({
        source_job_id: String(posting.id ?? posting.hostedUrl),
        url: nullIfEmpty(posting.hostedUrl),
        raw: posting,
        listedOnUrl: url,
        http: { status: response.status, content_type: response.contentType, url },
      }));
  },

  /**
   * @param {object} ctx
   * @param {object} ref
   */
  async fetchJob(ctx, ref) {
    return {
      raw: ref.raw,
      http: ref.http ?? { status: 200, content_type: 'application/json', url: ref.url },
      listedOnUrl: ref.listedOnUrl ?? null,
    };
  },

  /**
   * @param {object} raw Lever-Posting
   * @param {object} meta
   * @returns {object} UnifiedJob
   */
  normalizeJob(raw, meta) {
    const originalUrl = nullIfEmpty(raw.hostedUrl) ?? meta.http.url;
    const categories = raw.categories ?? {};
    const description = joinOrNull([nullIfEmpty(raw.descriptionPlain), renderLists(raw.lists)], '\n\n');
    return createUnifiedJob({
      source_job_id: String(raw.id ?? originalUrl),
      original_url: originalUrl,
      external_reference_number: null,
      source: {
        job_title: nullIfEmpty(raw.text),
        job_description: description,
        department: nullIfEmpty(categories.department),
        business_unit: nullIfEmpty(categories.team),
        employment_type: nullIfEmpty(categories.commitment),
        seniority_level: nullIfEmpty(categories.level),
        location: nullIfEmpty(categories.location),
        locations: uniqueStrings([
          categories.location,
          ...(Array.isArray(categories.allLocations) ? categories.allLocations : []),
        ]),
        country: nullIfEmpty(raw.country),
        remote_policy: nullIfEmpty(raw.workplaceType),
        salary_information: formatSalary(raw.salaryRange),
        published_date: toIsoDate(raw.createdAt),
        expiration_date: toIsoDate(raw.expiresAt ?? raw.validThrough),
        application_url: nullIfEmpty(raw.applyUrl),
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
    const company = leverCompany(ctx.careerSource);
    if (!company) {
      return { ok: false, message: 'company nicht ermittelbar' };
    }
    try {
      const response = await ctx.http.get(
        `https://api.lever.co/v0/postings/${encodeURIComponent(company)}?mode=json`
      );
      return { ok: response.ok, message: `Lever-API status ${response.status}` };
    } catch (err) {
      return { ok: false, message: String(err.message ?? err) };
    }
  },
};
