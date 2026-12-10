/**
 * Generischer Playwright-Adapter: wie generic_html, aber Seiten werden per
 * Playwright gerendert (dynamisches JS). Playwright wird NUR lazy geladen;
 * wenn es nicht verfuegbar ist (nicht installiert/PLAYWRIGHT_ENABLED=false),
 * landet "Playwright nicht verfuegbar" in errors[] und der Task endet
 * partial/failed.
 *
 * Listing-Links per adapter_config.link_selector oder Heuristik;
 * optional adapter_config.detail_selector fuer den Beschreibungs-Bereich.
 * Screenshots nur, wenn career_source.capture_screenshots gesetzt ist.
 */
import { load } from 'cheerio';
import {
  AdapterError,
  jobLinksFromHtml,
  listingPages,
} from './common.js';
import { normalizeHtmlJob } from './generic_html.js';
import { htmlToText } from '../normalize.js';

const TYPE = 'generic_playwright';
const NAV_TIMEOUT_MS = 20_000;

/**
 * Laedt Playwright lazy. In Tests ueber ctx.loadPlaywright austauschbar.
 *
 * @returns {Promise<any>}
 */
async function defaultLoadPlaywright() {
  return await import('playwright');
}

/**
 * Startet einen Browser oder wirft AdapterError("Playwright nicht verfuegbar").
 *
 * @param {object} ctx
 * @returns {Promise<any>} Browser-Instanz
 */
async function launchBrowser(ctx) {
  const enabled = String(process.env.PLAYWRIGHT_ENABLED ?? '').toLowerCase();
  if (enabled === 'false' || enabled === '0') {
    throw new AdapterError('Playwright nicht verfuegbar (PLAYWRIGHT_ENABLED=false)', 'PlaywrightUnavailable');
  }
  const loader = ctx.loadPlaywright ?? defaultLoadPlaywright;
  let playwright;
  try {
    playwright = await loader();
  } catch (err) {
    throw new AdapterError(`Playwright nicht verfuegbar: ${String(err.message ?? err)}`, 'PlaywrightUnavailable');
  }
  if (!playwright?.chromium) {
    throw new AdapterError('Playwright nicht verfuegbar (kein chromium-Treiber)', 'PlaywrightUnavailable');
  }
  try {
    return await playwright.chromium.launch({ headless: true });
  } catch (err) {
    throw new AdapterError(`Playwright nicht verfuegbar: ${String(err.message ?? err)}`, 'PlaywrightUnavailable');
  }
}

export default {
  type: TYPE,

  /**
   * Erkennung: JS-App-Marker OHNE statische Stellenlinks – dann ist Rendering
   * per Playwright sinnvoll. Explizites adapter_type bleibt der Hauptweg.
   *
   * @param {object} ctx
   * @param {string} url
   * @param {{html: string|null}|null} page
   */
  async detect(ctx, url, page = null) {
    const html = page?.html ?? null;
    if (!html) {
      return null;
    }
    // JS-App-Marker: React (root/__next), Angular (ng-app), Vue/Nuxt
    // (__nuxt, data-nuxt) – Nuxt-Seiten wie jobs.mercedes-benz.com fielen
    // frueher durch, weil nur root/app/__next bekannt waren.
    const looksLikeJsApp = /(<div[^>]+id=["'](root|app|__next|__nuxt)["']|data-nuxt|__NEXT_DATA__|ng-app|data-reactroot)/i.test(html);
    const staticLinks = jobLinksFromHtml(html, String(url));
    if (looksLikeJsApp && staticLinks.length === 0) {
      return {
        ats_provider: 'generic-playwright',
        adapter_type: TYPE,
        confidence: 0.35,
        evidence: ['JS-App ohne statische Stellenlinks – Rendering per Playwright sinnvoll'],
      };
    }
    return null;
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
    if (config.detail_selector !== undefined && typeof config.detail_selector !== 'string') {
      errors.push('adapter_config.detail_selector muss ein String sein');
    }
    if (config.list_urls !== undefined && !Array.isArray(config.list_urls)) {
      errors.push('adapter_config.list_urls muss ein Array sein');
    }
    return { valid: errors.length === 0, errors };
  },

  /**
   * @param {object} ctx
   * @returns {Promise<Array<{source_job_id: string, url: string, raw: object}>>}
   */
  async discoverJobs(ctx) {
    const pages = listingPages(ctx.careerSource);
    const linkSelector = ctx.careerSource.adapter_config?.link_selector ?? null;
    const browser = await launchBrowser(ctx);
    const refs = [];
    const seen = new Set();

    try {
      for (const pageUrl of pages) {
        const page = await browser.newPage();
        try {
          await page.goto(pageUrl, { waitUntil: 'domcontentloaded', timeout: NAV_TIMEOUT_MS });
          const html = await page.content();
          const links = jobLinksFromHtml(html, pageUrl, { linkSelector });
          for (const link of links) {
            if (seen.has(link.url)) {
              continue;
            }
            seen.add(link.url);
            refs.push({
              source_job_id: link.url,
              url: link.url,
              raw: { linkText: link.text },
              listedOnUrl: pageUrl,
            });
          }
        } catch (err) {
          if (err instanceof AdapterError) {
            throw err;
          }
          ctx.errors.push({
            stage: 'discover',
            error_class: err.errorClass ?? 'NetworkError',
            message: `Listing-Seite konnte nicht gerendert werden: ${String(err.message ?? err)}`,
            url: pageUrl,
          });
        } finally {
          await page.close().catch(() => {});
        }
      }
    } finally {
      await browser.close().catch(() => {});
    }
    return refs;
  },

  /**
   * Rendert die Detail-Seite, legt optional einen Screenshot ab und nutzt
   * adapter_config.detail_selector fuer den Beschreibungs-Bereich.
   *
   * @param {object} ctx
   * @param {object} ref
   */
  async fetchJob(ctx, ref) {
    const browser = await launchBrowser(ctx);
    try {
      const page = await browser.newPage();
      try {
        await page.goto(ref.url, { waitUntil: 'domcontentloaded', timeout: NAV_TIMEOUT_MS });
        const html = await page.content();
        await ctx.artifacts.add({
          artifactType: 'html',
          body: html,
          mimeType: 'text/html',
          sourceUrl: ref.url,
          sourceJobId: ref.source_job_id,
        });

        let screenshot = null;
        if (ctx.careerSource.capture_screenshots === true) {
          try {
            screenshot = await page.screenshot({ fullPage: true });
            await ctx.artifacts.add({
              artifactType: 'screenshot',
              body: screenshot,
              mimeType: 'image/png',
              sourceUrl: ref.url,
              sourceJobId: ref.source_job_id,
            });
          } catch (err) {
            ctx.errors.push({
              stage: 'fetch',
              error_class: 'ScreenshotFailed',
              message: `Screenshot fehlgeschlagen: ${String(err.message ?? err)}`,
              url: ref.url,
            });
          }
        }

        const detailSelector = ctx.careerSource.adapter_config?.detail_selector ?? null;
        let detailHtml = html;
        if (detailSelector) {
          const $ = load(html);
          const detail = $(detailSelector).first();
          detailHtml = detail.length > 0 ? detail.html() ?? html : html;
        }
        return {
          raw: {
            html,
            detailHtml,
            url: ref.url,
            source_job_id: ref.source_job_id,
            screenshot,
            linkText: ref.raw?.linkText ?? null,
          },
          http: { status: 200, content_type: 'text/html', url: ref.url },
          listedOnUrl: ref.listedOnUrl ?? null,
        };
      } finally {
        await page.close().catch(() => {});
      }
    } finally {
      await browser.close().catch(() => {});
    }
  },

  /**
   * @param {object} raw
   * @param {object} meta
   * @returns {object} UnifiedJob
   */
  normalizeJob(raw, meta) {
    const base = normalizeHtmlJob(raw, meta, TYPE);
    // detailSelector-Bereich hat Vorrang vor der Seiten-Heuristik.
    if (raw.detailHtml && raw.detailHtml !== raw.html) {
      base.source.job_description = htmlToText(raw.detailHtml) ?? base.source.job_description;
    }
    return base;
  },

  /**
   * @param {object} ctx
   * @returns {Promise<{ok: boolean, message: string}>}
   */
  async healthCheck(ctx) {
    let browser;
    try {
      browser = await launchBrowser(ctx);
    } catch (err) {
      return { ok: false, message: String(err.message ?? err) };
    }
    await browser.close().catch(() => {});
    return { ok: true, message: 'Playwright verfuegbar' };
  },
};
