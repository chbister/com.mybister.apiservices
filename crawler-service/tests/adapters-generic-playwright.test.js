import { describe, expect, it } from 'vitest';
import genericPlaywright from '../src/adapters/generic_playwright.js';
import { validateUnifiedJob } from '../src/lib/schemas.js';
import { fixture, makeAdapterCtx, stubArtifacts } from './helpers.js';

const START_URL = 'https://acme.example/karriere';
const DETAIL_URL = 'https://acme.example/jobs/software-engineer';

/**
 * Playwright-Stub: gleiche Oberflaeche wie das echte Modul, liefert
 * Fixture-HTML statt eines Browsers.
 */
function stubPlaywright(pages, { screenshots = [] } = {}) {
  const rendered = [];
  const closed = { browsers: 0, pages: 0 };
  return {
    rendered,
    closed,
    module: {
      chromium: {
        launch: async () => ({
          newPage: async () => {
            let currentUrl = null;
            return {
              goto: async (url) => {
                currentUrl = String(url);
                rendered.push(currentUrl);
              },
              content: async () => pages[currentUrl] ?? '<html></html>',
              screenshot: async () => {
                screenshots.push(currentUrl);
                return Buffer.from('png-bytes');
              },
              close: async () => {
                closed.pages += 1;
              },
            };
          },
          close: async () => {
            closed.browsers += 1;
          },
        }),
      },
    },
  };
}

function ctxWithPlaywright({ careerSource, stub, artifacts = null, errors = [] }) {
  return makeAdapterCtx({
    careerSource,
    artifacts: artifacts ?? stubArtifacts(),
    errors,
    loadPlaywright: async () => stub.module,
  });
}

describe('generic_playwright.discoverJobs', () => {
  it('wirft "Playwright nicht verfuegbar", wenn der Loader fehlschlaegt', async () => {
    const ctx = makeAdapterCtx({
      careerSource: {
        career_url: START_URL,
        adapter_type: 'generic_playwright',
        max_pages: 3,
        adapter_config: { list_urls: ['https://acme.example/karriere?page=2'] },
      },
      loadPlaywright: async () => {
        throw new Error("Cannot find package 'playwright'");
      },
    });
    await expect(genericPlaywright.discoverJobs(ctx)).rejects.toThrow(/Playwright nicht verfuegbar/);
    await expect(genericPlaywright.discoverJobs(ctx)).rejects.toMatchObject({
      errorClass: 'PlaywrightUnavailable',
    });
  });

  it('rendert Seiten und findet Links ueber Heuristik/link_selector', async () => {
    const stub = stubPlaywright({
      [START_URL]: fixture('html-listing.html'),
      'https://acme.example/karriere?page=2': fixture('html-listing.html'),
    });
    const ctx = ctxWithPlaywright({
      careerSource: {
        career_url: START_URL,
        adapter_type: 'generic_playwright',
        max_pages: 2,
        adapter_config: {
          list_urls: ['https://acme.example/karriere?page=2', 'https://acme.example/karriere?page=3'],
        },
      },
      stub,
    });
    const refs = await genericPlaywright.discoverJobs(ctx);
    // max_pages = 2 begrenzt die gerenderten Seiten.
    expect(stub.rendered).toEqual([START_URL, 'https://acme.example/karriere?page=2']);
    expect(refs).toHaveLength(3);
    expect(stub.closed.browsers).toBe(1);
    expect(stub.closed.pages).toBe(2);
  });

  it('nutzt adapter_config.link_selector fuer JS-Apps', async () => {
    const listing = '<div id="root"></div><a class="job" href="/jobs/1">Stelle A</a><a class="job" href="/jobs/2">Stelle B</a>';
    const stub = stubPlaywright({ [START_URL]: listing });
    const ctx = ctxWithPlaywright({
      careerSource: {
        career_url: START_URL,
        adapter_type: 'generic_playwright',
        adapter_config: { link_selector: 'a.job' },
      },
      stub,
    });
    const refs = await genericPlaywright.discoverJobs(ctx);
    expect(refs.map((ref) => ref.url)).toEqual([
      'https://acme.example/jobs/1',
      'https://acme.example/jobs/2',
    ]);
  });
});

describe('generic_playwright.fetchJob/normalizeJob', () => {
  it('rendert die Detailseite, validiert gegen unified-job.v1 und screent optional', async () => {
    const screenshots = [];
    const stub = stubPlaywright({ [DETAIL_URL]: fixture('html-detail.html') }, { screenshots });
    const artifacts = stubArtifacts();
    const ctx = ctxWithPlaywright({
      careerSource: {
        career_url: START_URL,
        adapter_type: 'generic_playwright',
        capture_screenshots: true,
      },
      stub,
      artifacts,
    });
    const fetched = await genericPlaywright.fetchJob(ctx, {
      source_job_id: DETAIL_URL,
      url: DETAIL_URL,
      listedOnUrl: START_URL,
    });
    const job = genericPlaywright.normalizeJob(fetched.raw, {
      crawledAt: '2026-11-30T12:00:00.000Z',
      http: fetched.http,
      listedOnUrl: START_URL,
    });

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.derived.adapter_type).toBe('generic_playwright');
    expect(job.source.job_title).toBe('Software Engineer (m/w/d)');
    expect(screenshots).toEqual([DETAIL_URL]);
    const types = artifacts.added.map((entry) => entry.artifactType);
    expect(types).toContain('html');
    expect(types).toContain('screenshot');
  });

  it('macht ohne capture_screenshots keine Screenshots', async () => {
    const screenshots = [];
    const stub = stubPlaywright({ [DETAIL_URL]: fixture('html-detail.html') }, { screenshots });
    const ctx = ctxWithPlaywright({
      careerSource: { career_url: START_URL, adapter_type: 'generic_playwright' },
      stub,
    });
    await genericPlaywright.fetchJob(ctx, { source_job_id: DETAIL_URL, url: DETAIL_URL, listedOnUrl: START_URL });
    expect(screenshots).toEqual([]);
  });
});

describe('generic_playwright.detect', () => {
  it('erkennt JS-Apps ohne statische Stellenlinks', async () => {
    const result = await genericPlaywright.detect({}, START_URL, { html: fixture('js-app-page.html') });
    expect(result.adapter_type).toBe('generic_playwright');
    expect(result.confidence).toBeGreaterThan(0.3);
    expect(result.evidence[0]).toContain('Playwright');
  });

  it('liefert null bei statisch auswertbaren Seiten', async () => {
    expect(
      await genericPlaywright.detect({}, START_URL, { html: fixture('html-listing.html') })
    ).toBeNull();
  });
});
