import { describe, expect, it } from 'vitest';
import {
  formatAjvErrors,
  unifiedJobSchema,
  validateCrawlResult,
  validateCrawlTask,
  validateUnifiedJob,
} from '../src/lib/schemas.js';
import { createUnifiedJob } from '../src/normalize.js';

const validTask = {
  task_id: '7f6b1b8e-2f1c-4c64-9c9c-6f9a2c1d0001',
  callback_url: 'https://mgmt.example/hooks/crawl',
  career_source: {
    career_url: 'https://boards.greenhouse.io/vaulttec',
    adapter_type: 'greenhouse',
  },
};

const validJob = () =>
  createUnifiedJob({
    source_job_id: '127817',
    original_url: 'https://boards.greenhouse.io/vaulttec/jobs/127817',
    source: {
      job_title: 'Senior Vault Designer (m/w/d)',
      job_description: 'Wir suchen eine erfahrene Persoenlichkeit.',
      published_date: '2026-10-02T08:00:00.000Z',
    },
    observed: {
      crawled_at: '2026-11-30T12:00:00.000Z',
      original_url: 'https://boards.greenhouse.io/vaulttec/jobs/127817',
      http_status: 200,
      content_type: 'application/json',
      listed_on_url: 'https://boards-api.greenhouse.io/v1/boards/vaulttec/jobs?content=true',
    },
    derived: { adapter_type: 'greenhouse' },
  });

describe('crawl-task.v1', () => {
  it('akzeptiert einen minimalen gueltigen Task', () => {
    expect(validateCrawlTask(validTask)).toBe(true);
  });

  it('akzeptiert einen vollstaendigen Task', () => {
    expect(
      validateCrawlTask({
        ...validTask,
        context: { company_id: 'c1', career_source_id: 'cs1' },
        known_etags: { 'https://x.example/': { etag: 'W/"1"', last_modified: 'Mon, 01 Jan 2026 00:00:00 GMT' } },
        career_source: {
          ...validTask.career_source,
          base_url: 'https://vaulttec.example',
          adapter_config: { board_token: 'vaulttec' },
          country_filter: ['DE'],
          language_filter: ['de'],
          max_pages: 5,
          capture_screenshots: true,
          user_agent: 'MyBot/2.0',
        },
      })
    ).toBe(true);
  });

  it('lehnt fehlende Pflichtfelder ab', () => {
    expect(validateCrawlTask({})).toBe(false);
    expect(validateCrawlTask({ ...validTask, callback_url: undefined })).toBe(false);
    expect(validateCrawlTask({ ...validTask, career_source: { career_url: 'https://x.example' } })).toBe(false);
  });

  it('lehnt max_pages < 1 und unbekannte Felder ab', () => {
    expect(
      validateCrawlTask({
        ...validTask,
        career_source: { ...validTask.career_source, max_pages: 0 },
      })
    ).toBe(false);
    expect(validateCrawlTask({ ...validTask, unerlaubt: true })).toBe(false);
  });

  it('formatiert Fehlerlisten fuer 400-Antworten', () => {
    validateCrawlTask({});
    const errors = formatAjvErrors(validateCrawlTask.errors);
    expect(errors.length).toBeGreaterThan(0);
    expect(errors[0]).toHaveProperty('path');
    expect(errors[0]).toHaveProperty('message');
  });
});

describe('unified-job.v1', () => {
  it('validiert einen Job mit null-Werten', () => {
    const job = validJob();
    expect(validateUnifiedJob(job)).toBe(true);
  });

  it('verlangt die Pflichtfelder', () => {
    const job = validJob();
    delete job.observed;
    expect(validateUnifiedJob(job)).toBe(false);
  });

  it('verbietet unbekannte Felder (additionalProperties)', () => {
    const job = validJob();
    job.ueberraschung = 1;
    expect(validateUnifiedJob(job)).toBe(false);
    const source = validJob();
    source.source.unerlaubt = 'x';
    expect(validateUnifiedJob(source)).toBe(false);
  });

  it('verlangt original_url auf Top-Level-Ebene', () => {
    const job = validJob();
    delete job.original_url;
    expect(validateUnifiedJob(job)).toBe(false);
  });

  it('definiert alle required-Properties im Vertrag', () => {
    // required ohne property-Definition waere bei additionalProperties:false
    // unerfuellbar (ex-Vertrags-Bug fuer original_url).
    const missing = unifiedJobSchema.required.filter((key) => !(key in unifiedJobSchema.properties));
    expect(missing).toEqual([]);
  });
});

describe('crawl-result.v1', () => {
  const baseResult = {
    task_id: 't1',
    status: 'succeeded',
    started_at: '2026-11-30T12:00:00.000Z',
    finished_at: '2026-11-30T12:00:05.000Z',
    jobs: [],
    errors: [],
  };

  it('validiert ein Result mit eingebetteten Jobs ($ref unified-job)', () => {
    const result = { ...baseResult, jobs: [validJob()], stats: { pages_fetched: 1, jobs_found: 1 } };
    expect(validateCrawlResult(result)).toBe(true);
  });

  it('validiert Artefakte und Fehler nach Vertrag', () => {
    const result = {
      ...baseResult,
      status: 'partial',
      artifacts: [
        {
          artifact_type: 'html',
          storage_key: 'ri-artifacts/ab/abcdef',
          sha256: 'abcdef',
          file_size: 12,
          mime_type: 'text/html',
          source_url: 'https://acme.example/jobs/1',
          source_job_id: '1',
          captured_at: '2026-11-30T12:00:01.000Z',
        },
      ],
      errors: [
        {
          stage: 'fetch',
          error_class: 'RobotsDisallowed',
          message: 'robots.txt verbietet den Zugriff',
          url: 'https://acme.example/jobs/2',
        },
      ],
    };
    expect(validateCrawlResult(result)).toBe(true);
  });

  it('lehnt fehlerhafte Jobs und fehlerhafte Stages ab', () => {
    const badJob = validJob();
    delete badJob.source_job_id;
    expect(validateCrawlResult({ ...baseResult, jobs: [badJob] })).toBe(false);
    expect(
      validateCrawlResult({
        ...baseResult,
        errors: [{ stage: 'unbekannt', message: 'x' }],
      })
    ).toBe(false);
  });
});
