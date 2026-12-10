import { describe, expect, it } from 'vitest';
import genericJsonld from '../src/adapters/generic_jsonld.js';
import { collectJobPostings, extractJsonLdObjects, listingPages } from '../src/adapters/common.js';
import { validateUnifiedJob } from '../src/lib/schemas.js';
import { fixture, makeAdapterCtx, stubArtifacts, stubHttpClient } from './helpers.js';

const START_URL = 'https://acme.example/karriere';
const meta = {
  crawledAt: '2026-11-30T12:00:00.000Z',
  http: { status: 200, content_type: 'text/html', url: START_URL },
  listedOnUrl: START_URL,
};

describe('JSON-LD-Extraktion', () => {
  it('findet JobPostings in Arrays, @graph und ItemList', () => {
    const objects = extractJsonLdObjects(fixture('jsonld-page.html'));
    const postings = collectJobPostings(objects);
    expect(postings).toHaveLength(3);
    const titles = postings.map((posting) => posting.title).sort();
    expect(titles).toEqual(['Data Engineer (m/w/d)', 'Office Manager (m/w/d)', 'Werkstudent Marketing']);
  });

  it('ueberspringt kaputte JSON-LD-Bloecke', () => {
    const html = '<script type="application/ld+json">{kaputt</script><script type="application/ld+json">{"@type":"JobPosting","title":"X"}</script>';
    const postings = collectJobPostings(extractJsonLdObjects(html));
    expect(postings).toHaveLength(1);
  });
});

describe('generic_jsonld.discoverJobs', () => {
  it('sammelt Referenzen ueber alle Listing-Seiten', async () => {
    const http = stubHttpClient({
      [START_URL]: { status: 200, body: fixture('jsonld-page.html') },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: START_URL, adapter_type: 'generic_jsonld' },
      http,
      artifacts: stubArtifacts(),
    });
    const refs = await genericJsonld.discoverJobs(ctx);
    expect(refs).toHaveLength(3);
    expect(refs.map((ref) => ref.source_job_id)).toContain('https://acme.example/jobs/data-engineer');
  });

  it('begrenzt Pagination auf max_pages (keine Link-Folge)', async () => {
    const pages = listingPages({
      career_url: START_URL,
      max_pages: 2,
      adapter_config: {
        list_urls: [
          'https://acme.example/karriere?page=2',
          'https://acme.example/karriere?page=3',
          'https://acme.example/karriere?page=4',
        ],
      },
    });
    expect(pages).toEqual([START_URL, 'https://acme.example/karriere?page=2']);

    const http = stubHttpClient({
      [START_URL]: { status: 200, body: fixture('jsonld-page.html') },
      'https://acme.example/karriere?page=2': { status: 200, body: fixture('jsonld-page.html') },
    });
    const ctx = makeAdapterCtx({
      careerSource: {
        career_url: START_URL,
        adapter_type: 'generic_jsonld',
        max_pages: 2,
        adapter_config: {
          list_urls: [
            'https://acme.example/karriere?page=2',
            'https://acme.example/karriere?page=3',
            'https://acme.example/karriere?page=4',
          ],
        },
      },
      http,
      artifacts: stubArtifacts(),
    });
    const refs = await genericJsonld.discoverJobs(ctx);
    expect(http.calls.map((call) => call.url)).toEqual([START_URL, 'https://acme.example/karriere?page=2']);
    // Gleiche Jobs auf beiden Seiten -> dedupliziert.
    expect(refs).toHaveLength(3);
  });

  it('traegt Fehler kaputter Listing-Seiten ein und macht weiter', async () => {
    const http = stubHttpClient({
      [START_URL]: { status: 500, body: 'boom' },
      'https://acme.example/karriere?page=2': { status: 200, body: fixture('jsonld-page.html') },
    });
    const ctx = makeAdapterCtx({
      careerSource: {
        career_url: START_URL,
        adapter_type: 'generic_jsonld',
        max_pages: 2,
        adapter_config: { list_urls: ['https://acme.example/karriere?page=2'] },
      },
      http,
      artifacts: stubArtifacts(),
    });
    const refs = await genericJsonld.discoverJobs(ctx);
    expect(refs).toHaveLength(3);
    expect(ctx.errors).toHaveLength(1);
    expect(ctx.errors[0]).toMatchObject({ stage: 'discover', error_class: 'HttpStatus' });
  });
});

describe('generic_jsonld.discoverJobs ueber Sitemap', () => {
  /** @returns {object} Stub-http mit robots-Hinweis, Index und Sub-Sitemaps */
  function sitemapHttp() {
    return stubHttpClient({
      'https://jobs.example.com/robots.txt': {
        status: 200,
        contentType: 'text/plain',
        body: 'User-agent: *\nAllow: /\nSitemap: https://jobs.example.com/sitemap.xml',
      },
      'https://jobs.example.com/sitemap.xml': { status: 200, body: fixture('sitemap-index.xml') },
      'https://jobs.example.com/de-sitemap.xml': { status: 200, body: fixture('sitemap-de.xml') },
      'https://jobs.example.com/en-sitemap.xml': {
        status: 200,
        body: '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://jobs.example.com/en/epsilon-role-1004-ex0004</loc></url></urlset>',
      },
    });
  }

  const SITEMAP_SOURCE = {
    career_url: 'https://jobs.example.com/de',
    adapter_type: 'generic_jsonld',
    adapter_config: { sitemap: true },
  };

  it('findet Detail-URLs ueber robots.txt -> Index -> Sub-Sitemaps', async () => {
    const ctx = makeAdapterCtx({ careerSource: SITEMAP_SOURCE, http: sitemapHttp() });
    const refs = await genericJsonld.discoverJobs(ctx);
    const urls = refs.map((ref) => ref.url);
    expect(urls).toEqual([
      'https://jobs.example.com/de/alpha-role-1001-ex0001',
      'https://jobs.example.com/de/beta-role-1002-ex0002',
      'https://jobs.example.com/de/gamma-role-1003-ex0003',
      'https://jobs.example.com/en/epsilon-role-1004-ex0004',
    ]);
    expect(refs.every((ref) => ref.needsDetail === true)).toBe(true);
    expect(urls).not.toContain('https://jobs.example.com/de'); // Startseite
    expect(ctx.errors).toHaveLength(0);
  });

  it('ruft nur die Sitemap-URLs ab, nicht die (leere) Listenseite', async () => {
    const http = sitemapHttp();
    const ctx = makeAdapterCtx({ careerSource: SITEMAP_SOURCE, http });
    await genericJsonld.discoverJobs(ctx);
    expect(http.calls.map((call) => call.url)).not.toContain('https://jobs.example.com/de');
  });

  it('parst die SSR-Detailseite (JSON-LD @graph) und validiert den Job', async () => {
    const http = stubHttpClient({
      'https://jobs.example.com/de/alpha-role-1001-ex0001': {
        status: 200,
        body: fixture('jsonld-graph-detail.html'),
      },
    });
    const ctx = makeAdapterCtx({ careerSource: SITEMAP_SOURCE, http, artifacts: stubArtifacts() });
    const ref = {
      source_job_id: 'https://jobs.example.com/de/alpha-role-1001-ex0001',
      url: 'https://jobs.example.com/de/alpha-role-1001-ex0001',
      raw: { url: 'https://jobs.example.com/de/alpha-role-1001-ex0001' },
      listedOnUrl: null,
      needsDetail: true,
    };
    const fetched = await genericJsonld.fetchJob(ctx, ref);
    const job = genericJsonld.normalizeJob(fetched.raw, {
      crawledAt: '2026-11-30T12:00:00.000Z',
      http: fetched.http,
      listedOnUrl: null,
    });
    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source.job_title).toBe('Access Modules Engineer (m/w/d)');
    expect(job.source.job_description).toContain('Zugangs- und Systemkomponenten');
    expect(job.original_url).toBe('https://jobs.example.com/de/alpha-role-1001-ex0001');
    expect(job.derived.adapter_type).toBe('generic_jsonld');
  });

  it('liefert raw: null, wenn die Detailseite kein JobPosting hat (stiller Uebersprung)', async () => {
    const http = stubHttpClient({
      'https://jobs.example.com/de': { status: 200, body: fixture('html-detail.html') },
    });
    const ctx = makeAdapterCtx({ careerSource: SITEMAP_SOURCE, http });
    const ref = {
      source_job_id: 'https://jobs.example.com/de',
      url: 'https://jobs.example.com/de',
      raw: { url: 'https://jobs.example.com/de' },
      listedOnUrl: null,
      needsDetail: true,
    };
    const fetched = await genericJsonld.fetchJob(ctx, ref);
    expect(fetched.raw).toBeNull();
    expect(ctx.errors).toHaveLength(0);
  });

  it('wirft HttpStatus, wenn die Detailseite 500 liefert (kein Leer-Job)', async () => {
    const http = stubHttpClient({
      'https://jobs.example.com/de/alpha-role-1001-ex0001': { status: 500, body: 'boom' },
    });
    const ctx = makeAdapterCtx({ careerSource: SITEMAP_SOURCE, http });
    const ref = {
      source_job_id: 'https://jobs.example.com/de/alpha-role-1001-ex0001',
      url: 'https://jobs.example.com/de/alpha-role-1001-ex0001',
      raw: { url: 'https://jobs.example.com/de/alpha-role-1001-ex0001' },
      listedOnUrl: null,
      needsDetail: true,
    };
    await expect(genericJsonld.fetchJob(ctx, ref)).rejects.toMatchObject({ errorClass: 'HttpStatus' });
  });

  it('validiert die Sitemap-spezifische adapter_config', () => {
    expect(genericJsonld.validateConfiguration({ sitemap: true, max_jobs: 250 })).toEqual({
      valid: true,
      errors: [],
    });
    expect(genericJsonld.validateConfiguration({ sitemap: 7 })).toMatchObject({
      valid: false,
      errors: expect.arrayContaining([expect.stringContaining('sitemap')]),
    });
    expect(genericJsonld.validateConfiguration({ seen_urls: [42] })).toMatchObject({ valid: false });
    expect(genericJsonld.validateConfiguration({ max_jobs: 'viel' })).toMatchObject({ valid: false });
  });
});

describe('generic_jsonld.normalizeJob', () => {
  const postings = collectJobPostings(extractJsonLdObjects(fixture('jsonld-page.html')));

  it('mapt ein vollstaendiges JobPosting und validiert gegen unified-job.v1', () => {
    const job = genericJsonld.normalizeJob(postings[0], meta);

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source_job_id).toBe('https://acme.example/jobs/data-engineer');
    expect(job.external_reference_number).toBe('DE-4711');
    expect(job.source.job_title).toBe('Data Engineer (m/w/d)');
    expect(job.source.job_description).toContain('Data Platform');
    expect(job.source.responsibilities).toContain('Data-Pipelines bauen');
    expect(job.source.requirements).toContain('Python');
    expect(job.source.benefits).toContain('Lernbudget');
    expect(job.source.employment_type).toBe('FULL_TIME');
    expect(job.source.location).toBe('Musterstr. 1, Hamburg, HH, DE');
    expect(job.source.country).toBe('DE');
    expect(job.source.language).toBe('de');
    expect(job.source.published_date).toBe('2026-11-02T00:00:00.000Z');
    expect(job.source.expiration_date).toBe('2027-01-15T00:00:00.000Z');
    expect(job.source.salary_information).toBe('60000-80000 EUR YEAR');
    expect(job.derived.adapter_type).toBe('generic_jsonld');
  });

  it('mapt @graph-JobPostings mit jobLocationType/Array-EmploymentType', () => {
    const job = genericJsonld.normalizeJob(postings[1], meta);

    expect(validateUnifiedJob(job)).toBe(true);
    expect(job.source.employment_type).toBe('PART_TIME');
    expect(job.source.remote_policy).toBe('TELECOMMUTE');
    expect(job.source.country).toBe('DE');
    expect(job.source.job_description).toContain('Organisation des Büros');
    expect(job.source.expiration_date).toBeNull();
    expect(job.source.salary_information).toBeNull();
  });

  it('laesst fehlende Werte null (minimaler JSON-LD-Block)', () => {
    const job = genericJsonld.normalizeJob(postings[2], meta);

    expect(validateUnifiedJob(job)).toBe(true);
    expect(job.source.published_date).toBe('2026-11-18T00:00:00.000Z');
    expect(job.source.responsibilities).toBeNull();
    expect(job.source.requirements).toBeNull();
    expect(job.source.benefits).toBeNull();
    expect(job.source.location).toBeNull();
    expect(job.source.locations).toEqual([]);
    expect(job.source.country).toBeNull();
    expect(job.source.language).toBeNull();
    expect(job.source.salary_information).toBeNull();
    // directApply: false -> keine eigene Bewerbungs-URL
    expect(job.source.application_url).toBeNull();
    expect(job.original_url).toBe('https://acme.example/jobs/werkstudent-marketing');
  });

  it('nutzt die Original-URL als source_job_id, wenn keine ID existiert', () => {
    const job = genericJsonld.normalizeJob(
      { '@type': 'JobPosting', title: 'Ohne URL', description: 'x' },
      meta
    );
    expect(validateUnifiedJob(job)).toBe(true);
    expect(job.source_job_id).toBe(START_URL);
    expect(job.original_url).toBe(START_URL);
    expect(job.source.job_title).toBe('Ohne URL');
    expect(job.source.job_description).toBe('x');
    expect(job.source.published_date).toBeNull();
  });
});

describe('generic_jsonld.detect', () => {
  it('erkennt JSON-LD-JobPostings', async () => {
    const result = await genericJsonld.detect({}, START_URL, { html: fixture('jsonld-page.html') });
    expect(result.adapter_type).toBe('generic_jsonld');
    expect(result.confidence).toBeGreaterThan(0.7);
    expect(result.evidence[0]).toContain('JSON-LD');
  });
});
