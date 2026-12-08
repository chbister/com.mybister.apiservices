/**
 * Taleo-Adapter (Oracle Taleo Enterprise, "TAS").
 *
 * Primärquelle ist die Job-Board-API
 * `POST {origin}/careersection/rest/jobboard/search` (Pagination ueber
 * limit/offset + hasMoreResults) — auf vielen Taleo-Deployment oeffentlich
 * erreichbar. Einzelne Deployment (z. B. tas-daimler.taleo.net) haben die
 * REST-API geschlossen (404); dann endet der Lauf mit dem klaren Fehler
 * "ApiUnavailable" und dem Hinweis, fuer diese Quelle den Adapter
 * `generic_playwright` zu verwenden — es werden keine Daten erfunden.
 *
 * Job-Detailseite `careersection/jobview.ftl?job={id}` ist bei Taleo
 * server-seitig gerendert und wird direkt per HTTP + cheerio ausgelesen.
 */
import { load } from 'cheerio';
import {
  AdapterError,
  detectByUrlAndHtml,
  MAX_PAGES_CAP,
} from './common.js';
import {
  createUnifiedJob,
  htmlToText,
  nullIfEmpty,
  toIsoDate,
  uniqueStrings,
} from '../normalize.js';

const TYPE = 'taleo';
const DEFAULT_PAGE_SIZE = 50;

/**
 * Liefert die Origin der Career-URL (Schema + Host).
 *
 * @param {string} careerUrl
 * @returns {string|null}
 */
function originOf(careerUrl) {
  try {
    return new URL(String(careerUrl)).origin;
  } catch {
    return null;
  }
}

/**
 * Extrahiert Titel und Beschreibungstext einer jobview.ftl-Detailseite.
 *
 * @param {string} html
 * @returns {{title: string|null, description: string|null}}
 */
export function parseJobDetail(html) {
  const $ = load(String(html ?? ''));
  // Formular-STEUERELEMENTE entfernen, aber keine form-Tags: Taleo schliesst
  // die Job-Inhalte in Formulare ein.
  $('script, style, nav, header, footer, iframe, noscript, input, button, select, textarea').remove();

  const title = nullIfEmpty($('h1').first().text()) ?? nullIfEmpty($('title').first().text());

  const candidates = ['#requisitionDescriptionViewPage', '#content', 'main', 'article', '.job-detail-hero', 'body'];
  let description = null;
  for (const selector of candidates) {
    const text = htmlToText($(selector).first().html() ?? '');
    if (nullIfEmpty(text)) {
      description = nullIfEmpty(text);
      break;
    }
  }

  return { title, description };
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
      provider: 'taleo',
      adapterType: TYPE,
      urlPattern: /(^|\.)([a-z0-9-]+\.)*taleo\.net([:/]|$)/i,
      htmlPattern: /(jobdetail\.ftl|jobview\.ftl|careersection\/rest\/jobboard|taleo\.net\/careersection)/i,
      urlLabel: 'URL-Muster: taleo.net-Career-Section in der URL',
      htmlLabel: 'HTML-Marker: Taleo-Career-Section-Links im Markup',
    });
  },

  /**
   * @param {object} config adapter_config
   * @returns {{valid: boolean, errors: string[]}}
   */
  validateConfiguration(config = {}) {
    const errors = [];
    const endpoint = config.search_endpoint;
    if (endpoint !== undefined && endpoint !== null) {
      if (typeof endpoint !== 'string' || endpoint.trim() === '') {
        errors.push('adapter_config.search_endpoint muss ein nicht-leerer String sein');
      } else {
        try {
          const parsed = new URL(endpoint.trim());
          if (!['http:', 'https:'].includes(parsed.protocol)) {
            errors.push('adapter_config.search_endpoint muss eine http(s)-URL sein');
          }
        } catch {
          errors.push('adapter_config.search_endpoint ist keine gueltige URL');
        }
      }
    }
    return { valid: errors.length === 0, errors };
  },

  /**
   * Ermittelt die Stellen ueber die Taleo Job-Board-API (mit Pagination).
   *
   * @param {object} ctx
   * @returns {Promise<Array<{source_job_id: string, url: string|null, raw: object, listedOnUrl: string, http: object}>>}
   */
  async discoverJobs(ctx) {
    const origin = originOf(ctx.careerSource.career_url);
    if (!origin) {
      throw new AdapterError('career_url ist keine gueltige URL', 'InvalidAdapterConfig');
    }

    const endpoint =
      nullIfEmpty(ctx.careerSource.adapter_config?.search_endpoint) ??
      `${origin}/careersection/rest/jobboard/search`;

    const requested = Number(ctx.careerSource.max_pages ?? 10);
    const maxPages = Math.min(Number.isFinite(requested) && requested >= 1 ? Math.floor(requested) : 10, MAX_PAGES_CAP);

    const refs = [];
    let offset = 0;

    for (let page = 0; page < maxPages; page += 1) {
      const response = await ctx.http.postJson(
        endpoint,
        { limit: DEFAULT_PAGE_SIZE, offset, searchText: '' },
        { headers: { Referer: String(ctx.careerSource.career_url) } }
      );

      if (response.status === 404 || response.status === 410) {
        throw new AdapterError(
          `Taleo Job-Board-API ist auf diesem Deployment nicht verfuegbar (HTTP ${response.status}): ${endpoint}. ` +
            'Fuer geschlossene Deployments den adapter_type "generic_playwright" verwenden.',
          'ApiUnavailable'
        );
      }
      if (response.notModified) {
        throw new AdapterError('Not Modified (bedingter Abruf)', 'NotModified');
      }
      if (!response.ok) {
        throw new AdapterError(`Taleo-API antwortet mit status ${response.status}`, 'HttpStatus');
      }

      await ctx.artifacts.add({
        artifactType: 'api_response',
        body: response.body ?? '',
        mimeType: 'application/json',
        sourceUrl: endpoint,
      });

      let data;
      try {
        data = JSON.parse(response.body ?? '{}');
      } catch (err) {
        throw new AdapterError(`ungueltiges JSON von der Taleo-API: ${err.message}`, 'InvalidJson');
      }

      const requisitions = Array.isArray(data?.requisitionList) ? data.requisitionList : [];
      for (const requisition of requisitions) {
        if (!requisition || requisition.id === undefined || requisition.id === null) {
          continue;
        }
        const jobId = String(requisition.id);
        refs.push({
          source_job_id: jobId,
          url: nullIfEmpty(requisition.applyUrl) ?? `${origin}/careersection/jobview.ftl?job=${encodeURIComponent(jobId)}`,
          raw: requisition,
          listedOnUrl: endpoint,
          http: { status: response.status, content_type: response.contentType, url: endpoint },
        });
      }

      offset += DEFAULT_PAGE_SIZE;
      if (data?.hasMoreResults !== true || requisitions.length === 0) {
        break;
      }
    }

    return refs;
  },

  /**
   * Laedt die server-seitig gerenderte Detailseite (jobview.ftl).
   * Schlaegt der Abruf fehl, bleiben die Listendaten die Grundlage.
   *
   * @param {object} ctx
   * @param {object} ref
   */
  async fetchJob(ctx, ref) {
    const origin = originOf(ctx.careerSource.career_url);
    const detailUrl = nullIfEmpty(ref.url) ?? `${origin}/careersection/jobview.ftl?job=${encodeURIComponent(ref.source_job_id)}`;

    try {
      const response = await ctx.http.get(detailUrl);
      if (response.ok) {
        await ctx.artifacts.add({
          artifactType: 'html',
          body: response.body ?? '',
          mimeType: 'text/html',
          sourceUrl: detailUrl,
        });
        return {
          raw: { listing: ref.raw, detailHtml: response.body ?? '' },
          http: { status: response.status, content_type: response.contentType, url: detailUrl },
          listedOnUrl: ref.listedOnUrl ?? null,
        };
      }
    } catch {
      // Detailabruf fehlgeschlagen: Listendaten als Fallback verwenden.
    }

    return {
      raw: { listing: ref.raw, detailHtml: null },
      http: ref.http ?? { status: null, content_type: null, url: detailUrl },
      listedOnUrl: ref.listedOnUrl ?? null,
    };
  },

  /**
   * @param {object} raw {listing, detailHtml}
   * @param {object} meta
   * @returns {object} UnifiedJob
   */
  normalizeJob(raw, meta) {
    const listing = raw?.listing ?? {};
    const detail = raw?.detailHtml ? parseJobDetail(raw.detailHtml) : { title: null, description: null };

    const originalUrl = nullIfEmpty(meta?.http?.url) ?? nullIfEmpty(meta?.listedOnUrl) ?? '';
    const locations = uniqueStrings(
      [nullIfEmpty(listing.primaryLocation), ...(Array.isArray(listing.additionalLocations) ? listing.additionalLocations : [])]
        .map((value) => nullIfEmpty(value))
        .filter(Boolean)
    );

    return createUnifiedJob({
      source_job_id: String(listing.id ?? ''),
      external_reference_number: nullIfEmpty(listing.requisitionNo),
      original_url: originalUrl,
      source: {
        job_title: nullIfEmpty(listing.title) ?? detail.title,
        job_description: detail.description,
        department: nullIfEmpty(listing.jobCategory),
        employment_type: nullIfEmpty(listing.jobType),
        location: nullIfEmpty(listing.primaryLocation),
        locations,
        published_date: toIsoDate(listing.postedDate),
        application_url: nullIfEmpty(listing.applyUrl),
      },
      observed: {
        crawled_at: meta?.crawledAt ?? new Date().toISOString(),
        original_url: originalUrl,
        http_status: meta?.http?.status ?? null,
        content_type: meta?.http?.content_type ?? null,
        listed_on_url: meta?.listedOnUrl ?? null,
      },
      derived: {
        canonical_url: originalUrl,
        normalized_language: null,
        adapter_type: TYPE,
      },
      source_metadata: {
        taleo_requisition: listing,
      },
    });
  },

  /**
   * @param {object} ctx
   * @returns {Promise<{ok: boolean, message: string}>}
   */
  async healthCheck(ctx) {
    const origin = originOf(ctx.careerSource.career_url);
    if (!origin) {
      return { ok: false, message: 'career_url ist keine gueltige URL' };
    }
    try {
      const response = await ctx.http.get(`${origin}/careersection/jobsearch.ftl`);
      return { ok: response.ok, message: response.ok ? 'Taleo-Career-Section erreichbar' : `HTTP ${response.status}` };
    } catch (err) {
      return { ok: false, message: err.message };
    }
  },
};
