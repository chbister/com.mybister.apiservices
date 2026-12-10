import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MAX_JOBS,
  MAX_JOBS_CAP,
  discoverSitemapEntries,
  normalizeUrlKey,
  parseSitemapXml,
  sitemapJobUrls,
  sitemapMaxJobs,
  sitemapSettings,
  validateSitemapConfig,
} from '../src/lib/sitemap.js';
import { fixture, makeAdapterCtx, stubHttpClient } from './helpers.js';

const CAREER_URL = 'https://jobs.example.com/de';
const SITEMAP_URL = 'https://jobs.example.com/sitemap.xml';
const EN_SITEMAP = [
  '<?xml version="1.0" encoding="UTF-8"?>',
  '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
  '  <url><loc>https://jobs.example.com/en/alpha-role-1001-ex0001</loc><lastmod>2026-11-30T14:01:26Z</lastmod></url>',
  '  <url><loc>https://jobs.example.com/en/epsilon-role-1004-ex0004</loc><lastmod>2026-11-28T09:00:00Z</lastmod></url>',
  '</urlset>',
].join('\n');

/**
 * HTTP-Stub mit robots.txt-Hinweis + Index + beiden Sub-Sitemaps.
 *
 * @returns {object} stubHttpClient
 */
function sitemapHttp() {
  return stubHttpClient({
    'https://jobs.example.com/robots.txt': {
      status: 200,
      contentType: 'text/plain',
      body: ['User-agent: *', 'Allow: /', '', `Sitemap: ${SITEMAP_URL}`].join('\n'),
    },
    [SITEMAP_URL]: { status: 200, contentType: 'application/xml', body: fixture('sitemap-index.xml') },
    'https://jobs.example.com/de-sitemap.xml': { status: 200, contentType: 'application/xml', body: fixture('sitemap-de.xml') },
    'https://jobs.example.com/en-sitemap.xml': { status: 200, contentType: 'application/xml', body: EN_SITEMAP },
  });
}

describe('parseSitemapXml', () => {
  it('liest einen sitemapindex mit Sub-Sitemap-URLs', () => {
    const doc = parseSitemapXml(fixture('sitemap-index.xml'));
    expect(doc.type).toBe('index');
    expect(doc.entries.map((entry) => entry.loc)).toEqual([
      'https://jobs.example.com/de-sitemap.xml',
      'https://jobs.example.com/en-sitemap.xml',
    ]);
  });

  it('liest urlset-Eintraege mit lastmod', () => {
    const doc = parseSitemapXml(fixture('sitemap-de.xml'));
    expect(doc.type).toBe('urlset');
    expect(doc.entries).toHaveLength(4);
    expect(doc.entries[1]).toEqual({
      loc: 'https://jobs.example.com/de/gamma-role-1003-ex0003',
      lastmod: '2026-11-30T14:01:26Z',
    });
    expect(doc.entries.every((entry) => entry.lastmod !== undefined)).toBe(true);
  });

  it('normalisiert Eintrags-Arrays bei Einzelknoten', () => {
    const doc = parseSitemapXml('<urlset><url><loc>https://acme.example/jobs/1</loc></url></urlset>');
    expect(doc.type).toBe('urlset');
    expect(doc.entries).toEqual([{ loc: 'https://acme.example/jobs/1', lastmod: null }]);
  });

  it('loest relative locs gegen die Sitemap-Basis auf', () => {
    const doc = parseSitemapXml('<urlset><url><loc>/jobs/1</loc></url></urlset>', 'https://acme.example/sitemap.xml');
    expect(doc.entries[0].loc).toBe('https://acme.example/jobs/1');
  });

  it('gibt bei leerem/ungueltigem XML {type: null} zurueck', () => {
    expect(parseSitemapXml('')).toEqual({ type: null, entries: [] });
    expect(parseSitemapXml('   ')).toEqual({ type: null, entries: [] });
    expect(parseSitemapXml('<!DOCTYPE html><html><body>keine Sitemap</body></html>')).toEqual({
      type: null,
      entries: [],
    });
    expect(parseSitemapXml(null)).toEqual({ type: null, entries: [] });
  });

  it('ignoriert Knoten ohne loc', () => {
    const doc = parseSitemapXml('<urlset><url><lastmod>2026-01-01</lastmod></url><url><loc>https://acme.example/jobs/2</loc></url></urlset>');
    expect(doc.entries).toEqual([{ loc: 'https://acme.example/jobs/2', lastmod: null }]);
  });
});

describe('sitemapSettings / sitemapMaxJobs', () => {
  it('ist ohne Konfiguration inaktiv (normale Listing-Adapter bleiben)', () => {
    expect(sitemapSettings({ career_url: 'https://acme.example/karriere' })).toEqual({
      enabled: false,
      seed: null,
    });
  });

  it('sitemap: true aktiviert mit robots.txt-Auto-Suche (seed = null)', () => {
    expect(sitemapSettings({ career_url: CAREER_URL, adapter_config: { sitemap: true } })).toEqual({
      enabled: true,
      seed: null,
    });
  });

  it('sitemap: false deaktiviert auch bei .xml-career_url', () => {
    expect(
      sitemapSettings({ career_url: 'https://acme.example/sitemap.xml', adapter_config: { sitemap: false } })
    ).toEqual({ enabled: false, seed: null });
  });

  it('entnimmt einen expliziten Sitemap-URL (relativ zur career_url)', () => {
    expect(
      sitemapSettings({ career_url: CAREER_URL, adapter_config: { sitemap: '/sitemap_index.xml' } })
    ).toEqual({ enabled: true, seed: 'https://jobs.example.com/sitemap_index.xml' });
    expect(
      sitemapSettings({ career_url: CAREER_URL, adapter_config: { sitemap: 'https://cdn.example/s.xml' } })
    ).toEqual({ enabled: true, seed: 'https://cdn.example/s.xml' });
  });

  it('aktiviert automatisch, wenn die career_url selbst eine .xml-Datei ist', () => {
    expect(sitemapSettings({ career_url: 'https://acme.example/jobs.xml' })).toEqual({
      enabled: true,
      seed: 'https://acme.example/jobs.xml',
    });
  });

  it('ignoriert ungueltige Typen (validateConfiguration meldet das)', () => {
    expect(sitemapSettings({ career_url: CAREER_URL, adapter_config: { sitemap: 42 } }).enabled).toBe(false);
  });

  it('max_jobs: Default 50, konfigurierbar, hart gedeckelt', () => {
    expect(sitemapMaxJobs({ career_url: CAREER_URL })).toBe(DEFAULT_MAX_JOBS);
    expect(sitemapMaxJobs({ career_url: CAREER_URL, adapter_config: { max_jobs: 10 } })).toBe(10);
    expect(sitemapMaxJobs({ career_url: CAREER_URL, adapter_config: { max_jobs: '15' } })).toBe(15);
    expect(sitemapMaxJobs({ career_url: CAREER_URL, adapter_config: { max_jobs: 999999 } })).toBe(MAX_JOBS_CAP);
    expect(sitemapMaxJobs({ career_url: CAREER_URL, adapter_config: { max_jobs: -3 } })).toBe(DEFAULT_MAX_JOBS);
  });
});

describe('normalizeUrlKey', () => {
  it('normalisiert Hostgroesse und abschliessenden Slash', () => {
    expect(normalizeUrlKey('https://Jobs.Example.com/de/')).toBe('https://jobs.example.com/de');
    expect(normalizeUrlKey('https://jobs.example.com/de')).toBe('https://jobs.example.com/de');
    expect(normalizeUrlKey('https://jobs.example.com/de?x=1')).toBe('https://jobs.example.com/de?x=1');
  });

  it('laesst ungueltige Werte unveraendert', () => {
    expect(normalizeUrlKey('  /relativ  ')).toBe('/relativ');
    expect(normalizeUrlKey(null)).toBe('');
  });
});

describe('discoverSitemapEntries', () => {
  it('loest robots.txt-Hinweis -> Index -> Sub-Sitemaps auf, sortiert und dedupliziert', async () => {
    const http = sitemapHttp();
    const ctx = makeAdapterCtx({
      careerSource: { career_url: CAREER_URL, adapter_type: 'generic_jsonld', adapter_config: { sitemap: true } },
      http,
    });
    const entries = await discoverSitemapEntries(ctx);
    expect(entries).toHaveLength(6); // 4 de (inkl. Startseite) + 2 en
    const locs = entries.map((entry) => entry.loc);
    expect(locs).toEqual([...locs].sort());
    expect(locs).toContain('https://jobs.example.com/de/alpha-role-1001-ex0001');
    expect(ctx.errors).toHaveLength(0);
  });

  it('greift ohne robots-Hinweis auf /sitemap.xml zurueck', async () => {
    const http = stubHttpClient({
      'https://jobs.example.com/sitemap.xml': { status: 200, contentType: 'application/xml', body: fixture('sitemap-de.xml') },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: CAREER_URL, adapter_type: 'generic_jsonld', adapter_config: { sitemap: true } },
      http, // robots-Stub OHNE getSitemaps -> Fallback /sitemap.xml
    });
    const entries = await discoverSitemapEntries(ctx);
    expect(entries).toHaveLength(4);
    expect(http.calls[0].url).toBe('https://jobs.example.com/sitemap.xml');
  });

  it('liest eine direkte urlset-career_url ohne Index', async () => {
    const http = stubHttpClient({
      'https://acme.example/jobs.xml': { status: 200, contentType: 'application/xml', body: fixture('sitemap-de.xml') },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: 'https://acme.example/jobs.xml', adapter_type: 'generic_jsonld' },
      http,
    });
    const entries = await discoverSitemapEntries(ctx);
    expect(entries).toHaveLength(4);
    expect(http.calls).toHaveLength(1);
  });

  it('traegt Seed-Fehler in ctx.errors und liefert []', async () => {
    const http = stubHttpClient({
      'https://jobs.example.com/sitemap.xml': { status: 500, body: 'boom' },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: CAREER_URL, adapter_type: 'generic_jsonld', adapter_config: { sitemap: true } },
      http,
    });
    expect(await discoverSitemapEntries(ctx)).toEqual([]);
    expect(ctx.errors).toHaveLength(1);
    expect(ctx.errors[0]).toMatchObject({ stage: 'discover', error_class: 'HttpStatus' });
  });

  it('traegt Parse-Fehler fuer nicht-Sitemap-XML ein', async () => {
    const http = stubHttpClient({
      'https://jobs.example.com/sitemap.xml': { status: 200, body: '<!DOCTYPE html><html>hi</html>' },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: CAREER_URL, adapter_type: 'generic_jsonld', adapter_config: { sitemap: true } },
      http,
    });
    expect(await discoverSitemapEntries(ctx)).toEqual([]);
    expect(ctx.errors[0]).toMatchObject({ stage: 'discover', error_class: 'ParseError' });
  });

  it('markiert Sub-Sitemaps, die keine urlsets sind, und macht weiter', async () => {
    const http = stubHttpClient({
      'https://jobs.example.com/sitemap.xml': { status: 200, body: fixture('sitemap-index.xml') },
      'https://jobs.example.com/de-sitemap.xml': { status: 200, body: fixture('sitemap-de.xml') },
      'https://jobs.example.com/en-sitemap.xml': { status: 200, body: '<html>kein Sitemap</html>' },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: CAREER_URL, adapter_type: 'generic_jsonld', adapter_config: { sitemap: true } },
      http,
    });
    const entries = await discoverSitemapEntries(ctx);
    expect(entries).toHaveLength(4); // de-Sitemap trotzdem verarbeitet
    expect(ctx.errors).toHaveLength(1);
    expect(ctx.errors[0]).toMatchObject({ stage: 'discover', error_class: 'ParseError' });
  });
});

describe('sitemapJobUrls (Limit + Fortsetzung ueber Laeufe)', () => {
  /**
   * @param {object} [overrides]
   * @returns {object} careerSource
   */
  function source(overrides = {}) {
    return {
      career_url: CAREER_URL,
      adapter_type: 'generic_jsonld',
      adapter_config: { sitemap: true, ...overrides },
    };
  }

  it('gibt null zurueck, wenn der Sitemap-Pfad inaktiv ist', async () => {
    const ctx = makeAdapterCtx({ careerSource: { career_url: 'https://acme.example/karriere' }, http: stubHttpClient({}) });
    expect(await sitemapJobUrls(ctx)).toBeNull();
  });

  it('schliesst die Startseite aus (ist keine Stellenanzeige)', async () => {
    const ctx = makeAdapterCtx({ careerSource: source({ max_jobs: 50 }), http: sitemapHttp() });
    const urls = await sitemapJobUrls(ctx);
    expect(urls).not.toContain(CAREER_URL);
    expect(urls).toHaveLength(5); // 3 de + 2 en Jobs, Startseite raus
  });

  it('kappt auf max_jobs in deterministischer Reihenfolge', async () => {
    const ctx = makeAdapterCtx({ careerSource: source({ max_jobs: 2 }), http: sitemapHttp() });
    expect(await sitemapJobUrls(ctx)).toEqual([
      'https://jobs.example.com/de/alpha-role-1001-ex0001',
      'https://jobs.example.com/de/beta-role-1002-ex0002',
    ]);
  });

  it('mehrere Laeufe mit seen_urls decken gemeinsam den vollen Satz', async () => {
    // Lauf 1: erstes Drittel
    const run1 = makeAdapterCtx({ careerSource: source({ max_jobs: 2 }), http: sitemapHttp() });
    const urls1 = await sitemapJobUrls(run1);
    expect(urls1).toHaveLength(2);

    // Lauf 2: Caller schickt die bisher gesehenen original_url mit.
    const run2 = makeAdapterCtx({
      careerSource: source({ max_jobs: 2, seen_urls: urls1 }),
      http: sitemapHttp(),
    });
    const urls2 = await sitemapJobUrls(run2);
    expect(urls2).toHaveLength(2);
    expect(urls2.some((url) => urls1.includes(url))).toBe(false);

    // Lauf 3: Rest
    const run3 = makeAdapterCtx({
      careerSource: source({ max_jobs: 50, seen_urls: [...urls1, ...urls2] }),
      http: sitemapHttp(),
    });
    const urls3 = await sitemapJobUrls(run3);

    const all = [...urls1, ...urls2, ...urls3];
    expect(all).toHaveLength(5);
    expect(new Set(all).size).toBe(5); // keine Dubletten
    expect(all).toContain('https://jobs.example.com/de/gamma-role-1003-ex0003');
    expect(all).toContain('https://jobs.example.com/en/epsilon-role-1004-ex0004');
    // Vollstaendigkeit: kein weiterer Lauf mehr noetig.
    const run4 = makeAdapterCtx({
      careerSource: source({ seen_urls: all }),
      http: sitemapHttp(),
    });
    expect(await sitemapJobUrls(run4)).toEqual([]);
  });

  it('seen_urls toleriert Slash-/Host-Unterschiede (normalisiert)', async () => {
    const ctx = makeAdapterCtx({
      careerSource: source({
        max_jobs: 50,
        seen_urls: ['https://jobs.example.com/de/alpha-role-1001-ex0001/'],
      }),
      http: sitemapHttp(),
    });
    const urls = await sitemapJobUrls(ctx);
    expect(urls).not.toContain('https://jobs.example.com/de/alpha-role-1001-ex0001');
    expect(urls).toHaveLength(4);
  });

  it('filtert ueber sitemap_url_pattern', async () => {
    const ctx = makeAdapterCtx({
      careerSource: source({ max_jobs: 50, sitemap_url_pattern: '/de/' }),
      http: sitemapHttp(),
    });
    const urls = await sitemapJobUrls(ctx);
    expect(urls).toHaveLength(3);
    expect(urls.every((url) => url.includes('/de/'))).toBe(true);
  });
});

describe('validateSitemapConfig', () => {
  it('laesst gueltige Werte durch', () => {
    expect(
      validateSitemapConfig({
        sitemap: true,
        max_jobs: 100,
        seen_urls: ['https://acme.example/jobs/1'],
        sitemap_url_pattern: '/jobs/',
      })
    ).toEqual([]);
    expect(validateSitemapConfig({})).toEqual([]);
    // Ziffer-String (Filament-Formularfeld) ist gueltig wie die Ganzzahl.
    expect(validateSitemapConfig({ max_jobs: '15' })).toEqual([]);
  });

  it('meldet Typfehler', () => {
    expect(validateSitemapConfig({ sitemap: 42 })[0]).toContain('sitemap');
    expect(validateSitemapConfig({ max_jobs: 0 })[0]).toContain('max_jobs');
    expect(validateSitemapConfig({ max_jobs: 1.5 })[0]).toContain('max_jobs');
    expect(validateSitemapConfig({ max_jobs: 'viel' })[0]).toContain('max_jobs');
    expect(validateSitemapConfig({ max_jobs: '-3' })[0]).toContain('max_jobs');
    expect(validateSitemapConfig({ seen_urls: ['ok', 42] })[0]).toContain('seen_urls');
    expect(validateSitemapConfig({ seen_urls: 'https://x' })[0]).toContain('seen_urls');
    expect(validateSitemapConfig({ sitemap_url_pattern: '[' })[0]).toContain('RegExp');
    expect(validateSitemapConfig({ sitemap_url_pattern: 7 })[0]).toContain('sitemap_url_pattern');
  });
});
