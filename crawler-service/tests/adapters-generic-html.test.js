import { describe, expect, it } from 'vitest';
import genericHtml, { extractHtmlJobFields } from '../src/adapters/generic_html.js';
import { jobLinksFromHtml } from '../src/adapters/common.js';
import { validateUnifiedJob } from '../src/lib/schemas.js';
import { fixture, makeAdapterCtx, stubArtifacts, stubHttpClient } from './helpers.js';

const START_URL = 'https://acme.example/karriere';
const DETAIL_URL = 'https://acme.example/jobs/software-engineer';

describe('jobLinksFromHtml (Link-Heuristik)', () => {
  it('findet Stellenlinks und ignoriert Navigation/Footer/externe Links', () => {
    const links = jobLinksFromHtml(fixture('html-listing.html'), START_URL);
    expect(links.map((link) => link.url).sort()).toEqual([
      'https://acme.example/jobs/software-engineer',
      'https://acme.example/karriere/praktikum-hr',
      'https://acme.example/stellenangebote/projektleiter-in',
    ]);
    expect(links.find((link) => link.url === DETAIL_URL).text).toBe('Software Engineer (m/w/d)');
  });

  it('unterstuetzt einen expliziten link_selector', () => {
    const links = jobLinksFromHtml(fixture('html-listing.html'), START_URL, { linkSelector: 'ul.job-list a' });
    expect(links).toHaveLength(3);
  });
});

describe('extractHtmlJobFields', () => {
  it('extrahiert Titel/Beschreibung/Datum per Heuristik', () => {
    const fields = extractHtmlJobFields(fixture('html-detail.html'));
    expect(fields.title).toBe('Software Engineer (m/w/d)');
    expect(fields.description).toContain('Wir suchen Verstärkung');
    expect(fields.description).toContain('Entwicklung neuer Features');
    expect(fields.description).not.toContain('<');
    expect(fields.publishedDate).toBe('2026-11-12T00:00:00.000Z');
    expect(fields.dateRaw).toBe('2026-11-12');
  });
});

describe('generic_html.discoverJobs', () => {
  it('liefert Refs je gefundenem Stellenlink', async () => {
    const http = stubHttpClient({
      [START_URL]: { status: 200, body: fixture('html-listing.html') },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: START_URL, adapter_type: 'generic_html' },
      http,
      artifacts: stubArtifacts(),
    });
    const refs = await genericHtml.discoverJobs(ctx);
    expect(refs).toHaveLength(3);
    expect(refs.map((ref) => ref.url)).toContain(DETAIL_URL);
  });

  it('begrenzt auf max_pages und traegt Fehler ein', async () => {
    const http = stubHttpClient({
      [START_URL]: { status: 200, body: fixture('html-listing.html') },
    });
    const ctx = makeAdapterCtx({
      careerSource: {
        career_url: START_URL,
        adapter_type: 'generic_html',
        max_pages: 1,
        adapter_config: { list_urls: ['https://acme.example/karriere?page=2'] },
      },
      http,
      artifacts: stubArtifacts(),
    });
    await genericHtml.discoverJobs(ctx);
    expect(http.calls).toHaveLength(1);
  });
});

describe('generic_html.normalizeJob', () => {
  const meta = {
    crawledAt: '2026-11-30T12:00:00.000Z',
    http: { status: 200, content_type: 'text/html', url: DETAIL_URL },
    listedOnUrl: START_URL,
  };

  it('validiert gegen unified-job.v1 und setzt beobachtete Fakten', async () => {
    const http = stubHttpClient({
      [DETAIL_URL]: { status: 200, body: fixture('html-detail.html') },
    });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: START_URL, adapter_type: 'generic_html' },
      http,
      artifacts: stubArtifacts(),
    });
    const fetched = await genericHtml.fetchJob(ctx, { source_job_id: DETAIL_URL, url: DETAIL_URL, listedOnUrl: START_URL });
    const job = genericHtml.normalizeJob(fetched.raw, meta);

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source_job_id).toBe(DETAIL_URL);
    expect(job.original_url).toBe(DETAIL_URL);
    expect(job.source.job_title).toBe('Software Engineer (m/w/d)');
    expect(job.source.published_date).toBe('2026-11-12T00:00:00.000Z');
    expect(job.observed.listed_on_url).toBe(START_URL);
    expect(job.observed.http_status).toBe(200);
    expect(job.derived.adapter_type).toBe('generic_html');
    expect(job.source.expiration_date).toBeNull();
    expect(job.source.location).toBeNull();
    expect(job.source.employment_type).toBeNull();
    expect(job.source_metadata).toMatchObject({ title: 'Software Engineer (m/w/d)' });
  });

  it('legt die Detailseite als html-Artefakt ab', async () => {
    const artifacts = stubArtifacts();
    const ctx = makeAdapterCtx({
      careerSource: { career_url: START_URL, adapter_type: 'generic_html' },
      http: stubHttpClient({ [DETAIL_URL]: { status: 200, body: fixture('html-detail.html') } }),
      artifacts,
    });
    await genericHtml.fetchJob(ctx, { source_job_id: DETAIL_URL, url: DETAIL_URL, listedOnUrl: START_URL });
    expect(artifacts.added[0]).toMatchObject({ artifactType: 'html', sourceUrl: DETAIL_URL });
  });
});

describe('generic_html.detect', () => {
  it('erkennt Stellenlinks im Markup', async () => {
    const result = await genericHtml.detect({}, START_URL, { html: fixture('html-listing.html') });
    expect(result.adapter_type).toBe('generic_html');
    expect(result.confidence).toBeGreaterThanOrEqual(0.5);
    expect(result.evidence[0]).toContain('Stellenlinks');
  });
});
