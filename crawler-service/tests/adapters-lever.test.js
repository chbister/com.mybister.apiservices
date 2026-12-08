import { describe, expect, it } from 'vitest';
import lever from '../src/adapters/lever.js';
import { validateUnifiedJob } from '../src/lib/schemas.js';
import { fixture, makeAdapterCtx, stubArtifacts, stubHttpClient } from './helpers.js';

const LIST_URL = 'https://api.lever.co/v0/postings/acme?mode=json';
const fixtureJson = () => JSON.parse(fixture('lever-postings.json'));

describe('lever.validateConfiguration', () => {
  it('akzeptiert fehlendes und gueltiges company', () => {
    expect(lever.validateConfiguration({}).valid).toBe(true);
    expect(lever.validateConfiguration({ company: 'acme-2' }).valid).toBe(true);
    expect(lever.validateConfiguration({ company: 'mit leerzeichen' }).valid).toBe(false);
  });
});

describe('lever.discoverJobs', () => {
  it('baut die API-URL und liefert Refs mit hostedUrl', async () => {
    const http = stubHttpClient({
      [LIST_URL]: { status: 200, body: fixture('lever-postings.json'), contentType: 'application/json' },
    });
    const ctx = makeAdapterCtx({
      careerSource: {
        career_url: 'https://jobs.lever.co/acme',
        adapter_type: 'lever',
        adapter_config: { company: 'acme' },
      },
      http,
      artifacts: stubArtifacts(),
    });
    const refs = await lever.discoverJobs(ctx);
    expect(http.calls[0].url).toBe(LIST_URL);
    expect(refs).toHaveLength(2);
    expect(refs[0].source_job_id).toBe('ad208490-4052-4f91-a57e-433f2d1e484b');
    expect(refs[0].url).toBe('https://jobs.lever.co/acme/ad208490-4052-4f91-a57e-433f2d1e484b');
  });
});

describe('lever.normalizeJob', () => {
  const meta = {
    crawledAt: '2026-11-30T12:00:00.000Z',
    http: { status: 200, content_type: 'application/json', url: LIST_URL },
    listedOnUrl: LIST_URL,
  };

  it('mapt categories/list/workplaceType und validiert gegen unified-job.v1', () => {
    const raw = fixtureJson()[0];
    const job = lever.normalizeJob(raw, meta);

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source.job_title).toBe('Customer Success Manager (m/w/d)');
    expect(job.source.department).toBe('Customer Success');
    expect(job.source.business_unit).toBe('Customer Success Team');
    expect(job.source.employment_type).toBe('Regular Full Time (Salary)');
    expect(job.source.remote_policy).toBe('hybrid');
    expect(job.source.location).toBe('Atlanta, Georgia');
    expect(job.source.locations).toEqual(['Atlanta, Georgia', 'Remote']);
    expect(job.source.country).toBe('US');
    // createdAt (Epoch-Millis) -> ISO
    expect(job.source.published_date).toBe('2026-08-31T18:12:19.703Z');
    expect(job.source.application_url).toBe(
      'https://jobs.lever.co/acme/ad208490-4052-4f91-a57e-433f2d1e484b/apply'
    );
    expect(job.source.salary_information).toBe('70000-95000 USD');
    // descriptionPlain + Listen-Sektionen
    expect(job.source.job_description).toContain('tight-knit team');
    expect(job.source.job_description).toContain('Skill Set:');
    expect(job.source.job_description).toContain('Solutions and results-oriented mindset');
    expect(job.derived.adapter_type).toBe('lever');
  });

  it('laesst fehlende Werte null', () => {
    const raw = fixtureJson()[1];
    const job = lever.normalizeJob(raw, meta);

    expect(validateUnifiedJob(job)).toBe(true);
    expect(job.external_reference_number).toBeNull();
    expect(job.source.salary_information).toBeNull();
    expect(job.source.seniority_level).toBeNull();
    expect(job.source.published_date).toBe('2026-06-21T00:00:00.000Z');
  });
});

describe('lever.detect', () => {
  it('erkennt Lever an URL und HTML-Marker', async () => {
    const result = await lever.detect({}, 'https://jobs.lever.co/acme', { html: fixture('lever-page.html') });
    expect(result.adapter_type).toBe('lever');
    expect(result.confidence).toBeGreaterThan(0.9);
    expect(result.evidence.length).toBeGreaterThanOrEqual(2);
  });

  it('liefert null ohne Signale', async () => {
    expect(await lever.detect({}, 'https://acme.example/karriere', { html: '<p>hi</p>' })).toBeNull();
  });
});
