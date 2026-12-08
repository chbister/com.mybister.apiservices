/**
 * Greenhouse-Adapter (Job Board API):
 * https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true
 *
 * Der Listen-Endpunkt liefert mit content=true bereits die vollstaendigen
 * Jobdaten (inkl. content/departments/offices) – ein zweiter Abruf pro Job
 * waere nur Zusatzlast, daher stammt fetchJob aus den Discovery-Rohdaten.
 */
import {
  AdapterError,
  detectByUrlAndHtml,
  greenhouseBoardToken,
} from './common.js';
import {
  createUnifiedJob,
  htmlToText,
  nullIfEmpty,
  toIsoDate,
  uniqueStrings,
} from '../normalize.js';

const TYPE = 'greenhouse';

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
      provider: 'greenhouse',
      adapterType: TYPE,
      urlPattern: /(^|\.)(boards(-api)?\.greenhouse\.io|job-boards\.greenhouse\.io|greenhouse\.io)([:/]|$)/i,
      htmlPattern: /(boards(-api)?\.greenhouse\.io|grnhse_app|data-greenhouse|gh_src)/i,
      urlLabel: 'URL-Muster: Greenhouse-Host in der URL',
      htmlLabel: 'HTML-Marker: Greenhouse-Script/Widget im Markup',
    });
  },

  /**
   * @param {object} config adapter_config
   * @returns {{valid: boolean, errors: string[]}}
   */
  validateConfiguration(config = {}) {
    const errors = [];
    const token = config.board_token;
    if (token !== undefined && token !== null) {
      if (typeof token !== 'string' || token.trim() === '') {
        errors.push('adapter_config.board_token muss ein nicht-leerer String sein');
      } else if (!/^[A-Za-z0-9_-]+$/.test(token.trim())) {
        errors.push('adapter_config.board_token enthaelt ungueltige Zeichen');
      }
    }
    return { valid: errors.length === 0, errors };
  },

  /**
   * @param {object} ctx
   * @returns {Promise<Array<{source_job_id: string, url: string|null, raw: object}>>}
   */
  async discoverJobs(ctx) {
    const token = greenhouseBoardToken(ctx.careerSource);
    if (!token) {
      throw new AdapterError(
        'adapter_config.board_token fehlt und aus career_url liess sich kein board_token ableiten',
        'InvalidAdapterConfig'
      );
    }
    const url = `https://boards-api.greenhouse.io/v1/boards/${encodeURIComponent(token)}/jobs?content=true`;
    const response = await ctx.http.get(url);
    if (response.notModified) {
      throw new AdapterError('Not Modified (bedingter Abruf)', 'NotModified');
    }
    if (!response.ok) {
      throw new AdapterError(`Greenhouse-API antwortet mit status ${response.status}`, 'HttpStatus');
    }
    await ctx.artifacts.add({
      artifactType: 'api_response',
      body: response.body ?? '',
      mimeType: 'application/json',
      sourceUrl: url,
    });

    let data;
    try {
      data = JSON.parse(response.body ?? '{}');
    } catch (err) {
      throw new AdapterError(`ungueltiges JSON von der Greenhouse-API: ${err.message}`, 'InvalidJson');
    }
    const jobs = Array.isArray(data.jobs) ? data.jobs : [];
    return jobs
      .filter((job) => job && (job.id !== undefined || nullIfEmpty(job.absolute_url)))
      .map((job) => ({
        source_job_id: String(job.id ?? job.absolute_url),
        url: nullIfEmpty(job.absolute_url),
        raw: job,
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
   * @param {object} raw Greenhouse-Job (Listen-Endpunkt)
   * @param {object} meta
   * @returns {object} UnifiedJob
   */
  normalizeJob(raw, meta) {
    const originalUrl = nullIfEmpty(raw.absolute_url) ?? meta.http.url;
    return createUnifiedJob({
      source_job_id: String(raw.id ?? originalUrl),
      original_url: originalUrl,
      external_reference_number: nullIfEmpty(raw.requisition_id),
      source: {
        job_title: nullIfEmpty(raw.title),
        job_description: htmlToText(raw.content),
        department: (Array.isArray(raw.departments) ? raw.departments : [])
          .map((entry) => nullIfEmpty(entry?.name))
          .filter(Boolean)
          .join(', ') || null,
        location: nullIfEmpty(raw.location?.name),
        locations: uniqueStrings([
          raw.location?.name,
          ...(Array.isArray(raw.offices) ? raw.offices.map((office) => office?.name) : []),
        ]),
        language: nullIfEmpty(raw.language),
        published_date: toIsoDate(raw.first_published),
        expiration_date: toIsoDate(raw.application_deadline),
        application_url: originalUrl,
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
    const token = greenhouseBoardToken(ctx.careerSource);
    if (!token) {
      return { ok: false, message: 'board_token nicht ermittelbar' };
    }
    try {
      const response = await ctx.http.get(
        `https://boards-api.greenhouse.io/v1/boards/${encodeURIComponent(token)}`
      );
      return { ok: response.ok, message: `Greenhouse-API status ${response.status}` };
    } catch (err) {
      return { ok: false, message: String(err.message ?? err) };
    }
  },
};
