/**
 * Generischer HTML-Adapter: Uebersichtsseite statisch laden (cheerio),
 * Stellenlinks heuristisch finden, Detailseiten laden und
 * Titel/Beschreibung/Datum per Heuristik extrahieren.
 */
import { load } from 'cheerio';
import {
  jobLinksFromHtml,
  listingPages,
  detectByUrlAndHtml,
  looksLikeCareerUrl,
} from './common.js';
import { sitemapJobUrls, validateSitemapConfig } from '../lib/sitemap.js';
import {
  createUnifiedJob,
  htmlToText,
  nullIfEmpty,
  toIsoDate,
} from '../normalize.js';

const TYPE = 'generic_html';

/**
 * Extrahiert Titel/Beschreibung/Datum aus einer gerenderten Detailseite.
 *
 * @param {string} html
 * @param {string} url
 * @returns {{title: string|null, description: string|null, publishedDate: string|null, dateRaw: string|null}}
 */
export function extractHtmlJobFields(html) {
  const $ = load(String(html ?? ''));
  $('script, style, noscript').remove();

  const title =
    nullIfEmpty($('h1').first().text()) ??
    nullIfEmpty($('h2').first().text()) ??
    nullIfEmpty($('title').first().text());

  let descriptionSource = null;
  const main = $('main').first();
  const article = $('article').first();
  if (main.length > 0) {
    descriptionSource = main.html();
  } else if (article.length > 0) {
    descriptionSource = article.html();
  } else {
    descriptionSource = $('body').first().html();
  }
  const description = htmlToText(descriptionSource);

  const dateRaw = nullIfEmpty($('time[datetime]').first().attr('datetime'));
  return {
    title: nullIfEmpty(title),
    description,
    publishedDate: toIsoDate(dateRaw),
    dateRaw,
  };
}

/**
 * Baut aus einer gerenderten Detailseite einen UnifiedJob. Wird von
 * generic_html und generic_playwright gemeinsam genutzt.
 *
 * @param {object} raw {html, url, screenshot?}
 * @param {object} meta
 * @param {string} adapterType
 * @returns {object} UnifiedJob
 */
export function normalizeHtmlJob(raw, meta, adapterType = TYPE) {
  const originalUrl = raw.url ?? meta.http.url;
  const fields = extractHtmlJobFields(raw.html ?? '');
  return createUnifiedJob({
    source_job_id: String(raw.source_job_id ?? originalUrl),
    original_url: originalUrl,
    external_reference_number: null,
    source: {
      job_title: fields.title,
      job_description: fields.description,
      published_date: fields.publishedDate,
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
      adapter_type: adapterType,
    },
    source_metadata: {
      title: fields.title,
      date_raw: fields.dateRaw,
      description_excerpt: fields.description ? fields.description.slice(0, 500) : null,
    },
  });
}

export default {
  type: TYPE,

  /**
   * @param {object} ctx
   * @param {string} url
   * @param {{html: string|null}|null} page
   */
  async detect(ctx, url, page = null) {
    const html = page?.html ?? null;
    const evidence = [];
    let confidence = 0;
    if (html) {
      const links = jobLinksFromHtml(html, String(url));
      if (links.length >= 2) {
        confidence = 0.5;
        evidence.push(`Stellenlinks im Markup gefunden (${links.length})`);
      } else if (links.length === 1) {
        confidence = 0.4;
        evidence.push('Stellenlink im Markup gefunden (1)');
      }
    }
    if (confidence === 0 && looksLikeCareerUrl(url)) {
      confidence = 0.3;
      evidence.push('URL-Muster: Karrierepfad ohne ATS-Signale');
    }
    if (evidence.length === 0) {
      return null;
    }
    return { ats_provider: 'generic-html', adapter_type: TYPE, confidence, evidence };
  },

  /**
   * @param {object} config adapter_config
   * @returns {{valid: boolean, errors: string[]}}
   */
  validateConfiguration(config = {}) {
    const errors = [];
    if (config.link_selector !== undefined && typeof config.link_selector !== 'string') {
      errors.push('adapter_config.link_selector muss ein String sein');
    }
    if (config.list_urls !== undefined && !Array.isArray(config.list_urls)) {
      errors.push('adapter_config.list_urls muss ein Array sein');
    }
    errors.push(...validateSitemapConfig(config));
    return { valid: errors.length === 0, errors };
  },

  /**
   * @param {object} ctx
   * @returns {Promise<Array<{source_job_id: string, url: string, raw: object}>>}
   */
  async discoverJobs(ctx) {
    // Sitemap-Pfad (adapter_config.sitemap oder career_url endet auf .xml):
    // Detail-URLs aus der Sitemap, wenn die Listenseite leer/SPA ist.
    const sitemapUrls = await sitemapJobUrls(ctx);
    if (sitemapUrls !== null) {
      return sitemapUrls.map((loc) => ({
        source_job_id: loc,
        url: loc,
        raw: { linkText: null },
        listedOnUrl: null,
      }));
    }

    const pages = listingPages(ctx.careerSource);
    const linkSelector = ctx.careerSource.adapter_config?.link_selector ?? null;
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
      if (!response.ok) {
        ctx.errors.push({
          stage: 'discover',
          error_class: 'HttpStatus',
          message: `Listing-Seite antwortet mit status ${response.status}`,
          url: pageUrl,
        });
        continue;
      }
      const links = jobLinksFromHtml(response.body ?? '', response.url, { linkSelector });
      for (const link of links) {
        if (seen.has(link.url)) {
          continue;
        }
        seen.add(link.url);
        refs.push({
          source_job_id: link.url,
          url: link.url,
          raw: { linkText: link.text },
          listedOnUrl: response.url,
        });
      }
    }
    return refs;
  },

  /**
   * @param {object} ctx
   * @param {object} ref
   */
  async fetchJob(ctx, ref) {
    const response = await ctx.http.get(ref.url);
    if (!response.ok) {
      throw Object.assign(new Error(`Detail-Seite antwortet mit status ${response.status}`), {
        errorClass: 'HttpStatus',
      });
    }
    await ctx.artifacts.add({
      artifactType: 'html',
      body: response.body ?? '',
      mimeType: 'text/html',
      sourceUrl: response.url,
      sourceJobId: ref.source_job_id,
    });
    return {
      raw: {
        html: response.body ?? '',
        url: response.url,
        source_job_id: ref.source_job_id,
        linkText: ref.raw?.linkText ?? null,
      },
      http: { status: response.status, content_type: response.contentType, url: response.url },
      listedOnUrl: ref.listedOnUrl ?? null,
    };
  },

  /**
   * @param {object} raw
   * @param {object} meta
   * @returns {object} UnifiedJob
   */
  normalizeJob(raw, meta) {
    return normalizeHtmlJob(raw, meta, TYPE);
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
