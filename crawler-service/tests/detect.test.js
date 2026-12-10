import { describe, expect, it } from 'vitest';
import { adapterTypes, allAdapters, detectAdapter, getAdapter } from '../src/adapters/index.js';
import { createHttpClient } from '../src/lib/http.js';
import { fixture, makeAdapterCtx, stubFetch, stubHttpClient } from './helpers.js';

describe('Adapter-Registry', () => {
  it('kennt alle adapter_type-Werte', () => {
    expect(adapterTypes().sort()).toEqual(
      ['generic_html', 'generic_jsonld', 'generic_playwright', 'greenhouse', 'lever', 'personio', 'taleo'].sort()
    );
    expect(getAdapter('greenhouse').type).toBe('greenhouse');
    expect(getAdapter('unbekannt')).toBeNull();
  });

  it('jeder Adapter implementiert das Interface', () => {
    for (const adapter of allAdapters()) {
      expect(typeof adapter.type, adapter.type).toBe('string');
      expect(typeof adapter.detect, adapter.type).toBe('function');
      expect(typeof adapter.validateConfiguration, adapter.type).toBe('function');
      expect(typeof adapter.discoverJobs, adapter.type).toBe('function');
      expect(typeof adapter.fetchJob, adapter.type).toBe('function');
      expect(typeof adapter.normalizeJob, adapter.type).toBe('function');
      expect(typeof adapter.healthCheck, adapter.type).toBe('function');
    }
  });
});

describe('detectAdapter', () => {
  /**
   * Fuehrt die Erkennung mit einer Stub-Seite aus.
   *
   * @param {string} url
   * @param {string} html
   * @param {string[]} [redirectChain]
   */
  async function detect(url, html, redirectChain = null) {
    const http = stubHttpClient({
      [url]: { status: 200, body: html, redirectChain },
    });
    return detectAdapter(makeAdapterCtx({ http }), url);
  }

  it('erkennt Greenhouse je Fixture', async () => {
    const result = await detect('https://boards.greenhouse.io/vaulttec', fixture('greenhouse-page.html'));
    expect(result.ats_provider).toBe('greenhouse');
    expect(result.adapter_type).toBe('greenhouse');
    expect(result.confidence).toBeGreaterThan(0.9);
    expect(result.evidence.length).toBeGreaterThan(0);
  });

  it('erkennt Lever je Fixture', async () => {
    const result = await detect('https://jobs.lever.co/acme', fixture('lever-page.html'));
    expect(result.ats_provider).toBe('lever');
    expect(result.adapter_type).toBe('lever');
    expect(result.confidence).toBeGreaterThan(0.9);
  });

  it('erkennt Personio je Fixture', async () => {
    const result = await detect('https://acme.jobs.personio.de/', fixture('personio-page.html'));
    expect(result.ats_provider).toBe('personio');
    expect(result.adapter_type).toBe('personio');
  });

  it('erkennt JSON-LD-JobPostings je Fixture', async () => {
    const result = await detect('https://acme.example/karriere', fixture('jsonld-page.html'));
    expect(result.adapter_type).toBe('generic_jsonld');
    expect(result.confidence).toBeGreaterThan(0.7);
  });

  it('erkennt generische HTML-Listen je Fixture', async () => {
    const result = await detect('https://acme.example/jobs', fixture('html-listing.html'));
    expect(result.adapter_type).toBe('generic_html');
    expect(result.confidence).toBeGreaterThanOrEqual(0.5);
  });

  it('erkennt JS-Apps als Playwright-Kandidaten je Fixture', async () => {
    const result = await detect('https://acme.example/karriere', fixture('js-app-page.html'));
    expect(result.adapter_type).toBe('generic_playwright');
  });

  it('erkennt Nuxt-SPA-Shells (__nuxt) als Playwright-Kandidaten', async () => {
    const result = await detect('https://acme.example/karriere', fixture('nuxt-shell.html'));
    expect(result.adapter_type).toBe('generic_playwright');
    expect(result.confidence).toBe(0.35);
    expect(result.evidence.join(' ')).toContain('JS-App');
  });

  it('erkennt Karriere-URLs, deren Keyword ein Hostname-Label ist', async () => {
    // https://jobs.example.com/: "jobs" steht vor dem Punkt – der alte
    // Pfad-Regex (/jobs/ o. a.) traf nicht, Confidence war 0.
    const result = await detect('https://jobs.example.com/', '<p>Willkommen bei Acme.</p>');
    expect(result.adapter_type).not.toBeNull();
    expect(result.confidence).toBeGreaterThanOrEqual(0.3);
    expect(result.evidence.join(' ')).toContain('Karrierepfad');
  });

  it('bevorzugt generic_jsonld bei robots-Sitemap-Hinweis (Mercedes-Fall)', async () => {
    // SPA-Shell ohne JSON-LD, aber robots.txt nennt eine Sitemap:
    // jsonld 0.4 schlaegt playwright 0.35 – der richtige Adapter fuer
    // SSR-Detailseiten, die ueber die Sitemap discoverbar sind.
    const robots = {
      isAllowed: async () => true,
      getSitemaps: async () => ['https://jobs.example.com/sitemap.xml'],
    };
    const http = stubHttpClient({
      'https://jobs.example.com/': { status: 200, body: fixture('nuxt-shell.html') },
    });
    const result = await detectAdapter(makeAdapterCtx({ http, robots }), 'https://jobs.example.com/');
    expect(result.adapter_type).toBe('generic_jsonld');
    expect(result.confidence).toBe(0.4);
    expect(result.evidence.join(' ')).toContain('Sitemap');
  });

  it('laesst ohne Sitemap-Hinweis den Playwright-Kandidaten gewinnen', async () => {
    // Gleiche Shell, aber robots.txt ohne Sitemap: jsonld faellt auf den
    // URL-Fallback 0.3, playwright (0.35) bleibt die beste Confidence.
    const robots = { isAllowed: async () => true, getSitemaps: async () => [] };
    const http = stubHttpClient({
      'https://jobs.example.com/': { status: 200, body: fixture('nuxt-shell.html') },
    });
    const result = await detectAdapter(makeAdapterCtx({ http, robots }), 'https://jobs.example.com/');
    expect(result.adapter_type).toBe('generic_playwright');
    expect(result.confidence).toBe(0.35);
  });

  it('gibt die Redirect-Kette zurueck', async () => {
    const chain = ['https://93.184.216.34/karriere', 'https://boards.greenhouse.io/vaulttec'];
    const result = await detectAdapter(
      makeAdapterCtx({
        http: stubHttpClient({
          'https://93.184.216.34/karriere': {
            status: 200,
            body: fixture('greenhouse-page.html'),
            redirectChain: chain,
          },
        }),
      }),
      'https://93.184.216.34/karriere'
    );
    expect(result.redirect_chain).toEqual(chain);
  });

  it('meldet "keine Signale" fuer neutrale Seiten', async () => {
    const result = await detect('https://acme.example/ueber-uns', '<p>Willkommen bei Acme.</p>');
    expect(result.ats_provider).toBeNull();
    expect(result.adapter_type).toBeNull();
    expect(result.confidence).toBe(0);
    expect(result.evidence).toContain('Keine ATS-Signale erkannt');
  });

  it('wirft SsrfError bei blockierten URLs (echter Client mit SSRF-Guard)', async () => {
    const http = createHttpClient({ fetchImpl: stubFetch({}), sleep: async () => {} });
    await expect(detectAdapter(makeAdapterCtx({ http }), 'file:///etc/passwd')).rejects.toMatchObject({
      errorClass: 'SsrfBlocked',
    });
    await expect(detectAdapter(makeAdapterCtx({ http }), 'http://127.0.0.1/')).rejects.toMatchObject({
      errorClass: 'SsrfBlocked',
    });
  });
});
