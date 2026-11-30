import { describe, expect, it } from 'vitest';
import taleo, { parseJobDetail } from '../src/adapters/taleo.js';
import { validateUnifiedJob } from '../src/lib/schemas.js';
import { fixture, makeAdapterCtx, stubArtifacts, stubHttpClient } from './helpers.js';

const ORIGIN = 'https://tas-daimler.taleo.net';
const SEARCH_URL = `${ORIGIN}/careersection/rest/jobboard/search`;
const CAREER_URL = `${ORIGIN}/careersection/jobsearch.ftl`;
const DETAIL_URL = `${ORIGIN}/careersection/jobview.ftl?job=293847`;

const baseSource = (extra = {}) => ({
  career_url: CAREER_URL,
  adapter_type: 'taleo',
  adapter_config: {},
  max_pages: 10,
  ...extra,
});

describe('taleo.validateConfiguration', () => {
  it('akzeptiert fehlenden und gueltigen search_endpoint', () => {
    expect(taleo.validateConfiguration({}).valid).toBe(true);
    expect(taleo.validateConfiguration({ search_endpoint: 'https://x.taleo.net/careersection/rest/jobboard/search' }).valid).toBe(true);
    expect(taleo.validateConfiguration({ search_endpoint: 'file:///etc/passwd' }).valid).toBe(false);
    expect(taleo.validateConfiguration({ search_endpoint: 42 }).valid).toBe(false);
  });
});

describe('taleo.detect', () => {
  it('erkennt taleo.net-Career-Sections ueber die URL', async () => {
    const ctx = makeAdapterCtx({ careerSource: baseSource(), http: stubHttpClient({}), artifacts: stubArtifacts() });
    const result = await taleo.detect(ctx, CAREER_URL, null);
    expect(result.ats_provider).toBe('taleo');
    expect(result.adapter_type).toBe('taleo');
    expect(result.confidence).toBeGreaterThan(0.5);
  });

  it('erkennt Taleo ueber HTML-Marker', async () => {
    const ctx = makeAdapterCtx({ careerSource: baseSource(), http: stubHttpClient({}), artifacts: stubArtifacts() });
    const result = await taleo.detect(ctx, 'https://karriere.example.com/jobs', {
      html: '<a href="https://x.taleo.net/careersection/jobdetail.ftl?job=1">Job</a>',
    });
    expect(result.ats_provider).toBe('taleo');
    expect(result.evidence.length).toBeGreaterThan(0);
  });
});

describe('taleo.discoverJobs', () => {
  it('seitelt durch die Job-Board-API und liefert Refs', async () => {
    const http = stubHttpClient({
      [SEARCH_URL]: (url, { body }) => ({
        status: 200,
        body: body?.offset > 0 ? fixture('taleo-search-page2.json') : fixture('taleo-search-page1.json'),
        contentType: 'application/json',
      }),
    });
    const ctx = makeAdapterCtx({ careerSource: baseSource(), http, artifacts: stubArtifacts() });

    const refs = await taleo.discoverJobs(ctx);

    expect(refs).toHaveLength(3);
    expect(http.calls[0].method).toBe('POST');
    expect(http.calls[0].body).toEqual({ limit: 50, offset: 0, searchText: '' });
    expect(http.calls[1].body.offset).toBe(50);
    expect(refs[0].source_job_id).toBe('293847');
    expect(refs[0].url).toBe(DETAIL_URL);
    expect(refs[0].raw.requisitionNo).toBe('MB-2026-1234');
    expect(refs[0].listedOnUrl).toBe(SEARCH_URL);
  });

  it('bricht ab, wenn die Board-API geschlossen ist (404) und nennt den Ausweg', async () => {
    const http = stubHttpClient({
      [SEARCH_URL]: { status: 404, body: 'Not Found', contentType: 'text/plain' },
    });
    const ctx = makeAdapterCtx({ careerSource: baseSource(), http, artifacts: stubArtifacts() });

    await expect(taleo.discoverJobs(ctx)).rejects.toMatchObject({ errorClass: 'ApiUnavailable' });
  });

  it('nutzt adapter_config.search_endpoint als Ueberschreibung', async () => {
    const custom = 'https://tas-daimler.taleo.net/careersection/rest/jobboard/search-custom';
    const http = stubHttpClient({
      [custom]: { status: 200, body: fixture('taleo-search-page2.json'), contentType: 'application/json' },
    });
    const ctx = makeAdapterCtx({
      careerSource: baseSource({ adapter_config: { search_endpoint: custom } }),
      http,
      artifacts: stubArtifacts(),
    });

    const refs = await taleo.discoverJobs(ctx);
    expect(http.calls[0].url).toBe(custom);
    expect(refs).toHaveLength(1);
  });
});

describe('taleo.fetchJob', () => {
  it('laedt die server-seitig gerenderte Detailseite', async () => {
    const http = stubHttpClient({
      [DETAIL_URL]: { status: 200, body: fixture('taleo-jobview.html'), contentType: 'text/html' },
    });
    const ctx = makeAdapterCtx({ careerSource: baseSource(), http, artifacts: stubArtifacts() });

    const fetched = await taleo.fetchJob(ctx, {
      source_job_id: '293847',
      url: DETAIL_URL,
      raw: { id: '293847', title: 'Software Engineer (m/w/d) Embedded Systems' },
      listedOnUrl: SEARCH_URL,
      http: { status: 200, content_type: 'application/json', url: SEARCH_URL },
    });

    expect(fetched.http.url).toBe(DETAIL_URL);
    expect(fetched.raw.detailHtml).toContain('requisitionDescriptionViewPage');
    expect(fetched.listedOnUrl).toBe(SEARCH_URL);
  });

  it('faellt auf die Listendaten zurueck, wenn die Detailseite fehlt', async () => {
    const http = stubHttpClient({
      [DETAIL_URL]: { status: 404, body: 'gone', contentType: 'text/html' },
    });
    const ctx = makeAdapterCtx({ careerSource: baseSource(), http, artifacts: stubArtifacts() });

    const fetched = await taleo.fetchJob(ctx, {
      source_job_id: '293847',
      url: DETAIL_URL,
      raw: { id: '293847', title: 'Alt' },
    });

    expect(fetched.raw.detailHtml).toBeNull();
    expect(fetched.raw.listing.title).toBe('Alt');
  });
});

describe('taleo.normalizeJob', () => {
  const meta = {
    crawledAt: '2026-11-30T12:00:00.000Z',
    http: { status: 200, content_type: 'text/html', url: DETAIL_URL },
    listedOnUrl: SEARCH_URL,
  };

  it('liefert ein schema-konformes UnifiedJob mit null statt erfundenen Werten', () => {
    const listing = JSON.parse(fixture('taleo-search-page1.json')).requisitionList[0];
    const job = taleo.normalizeJob({ listing, detailHtml: fixture('taleo-jobview.html') }, meta);

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source_job_id).toBe('293847');
    expect(job.external_reference_number).toBe('MB-2026-1234');
    expect(job.source.job_title).toBe('Software Engineer (m/w/d) Embedded Systems');
    expect(job.source.department).toBe('Engineering');
    expect(job.source.employment_type).toBe('Permanent');
    expect(job.source.location).toBe('Stuttgart-Untertürkheim');
    expect(job.source.locations).toEqual(['Stuttgart-Untertürkheim', 'Berlin']);
    // toIsoDate parst lokal — der UTC-Wert kann um bis zu einen Tag abweichen.
    expect(Math.abs(Date.parse(job.source.published_date) - Date.parse('2026-11-01'))).toBeLessThan(86_400_000);
    expect(job.source.salary_information).toBeNull();
    expect(job.source.requirements).toBeNull();
    expect(job.source.job_description).toContain('Aufgaben');
    expect(job.derived.adapter_type).toBe('taleo');
    expect(job.observed.original_url).toBe(DETAIL_URL);
    expect(job.observed.listed_on_url).toBe(SEARCH_URL);
    expect(job.source_metadata.taleo_requisition.id).toBe('293847');
  });

  it('laesst unvollstaendige Listeneintraege ohne erfundene Felder zu', () => {
    const job = taleo.normalizeJob(
      { listing: { id: '1', title: 'Nur Titel' }, detailHtml: null },
      { crawledAt: '2026-11-30T12:00:00.000Z', http: { status: 200, content_type: 'application/json', url: SEARCH_URL }, listedOnUrl: SEARCH_URL }
    );

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source.job_description).toBeNull();
    expect(job.source.published_date).toBeNull();
    expect(job.source.location).toBeNull();
  });
});

describe('parseJobDetail', () => {
  it('extrahiert Titel und Beschreibungstext der jobview-Seite', () => {
    const { title, description } = parseJobDetail(fixture('taleo-jobview.html'));
    expect(title).toBe('Software Engineer (m/w/d) Embedded Systems');
    expect(description).toContain('Entwicklung eingebetteter Software');
    expect(description).toContain('Qualifikationen');
  });
});
