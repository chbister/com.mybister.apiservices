import { describe, expect, it } from 'vitest';
import greenhouse from '../src/adapters/greenhouse.js';
import { validateUnifiedJob } from '../src/lib/schemas.js';
import { fixture, makeAdapterCtx, stubArtifacts, stubHttpClient } from './helpers.js';

const LIST_URL = 'https://boards-api.greenhouse.io/v1/boards/vaulttec/jobs?content=true';
const fixtureJson = () => JSON.parse(fixture('greenhouse-jobs.json'));

describe('greenhouse.validateConfiguration', () => {
  it('akzeptiert fehlendes und gueltiges board_token', () => {
    expect(greenhouse.validateConfiguration({}).valid).toBe(true);
    expect(greenhouse.validateConfiguration({ board_token: 'vaulttec-2026' }).valid).toBe(true);
    expect(greenhouse.validateConfiguration({ board_token: 'ungueltig mit leerzeichen' }).valid).toBe(false);
    expect(greenhouse.validateConfiguration({ board_token: '' }).valid).toBe(false);
  });
});

describe('greenhouse.discoverJobs', () => {
  it('baut die API-URL aus adapter_config.board_token', async () => {
    const http = stubHttpClient({ [LIST_URL]: { status: 200, body: fixture('greenhouse-jobs.json'), contentType: 'application/json' } });
    const ctx = makeAdapterCtx({
      careerSource: {
        career_url: 'https://boards.greenhouse.io/vaulttec',
        adapter_type: 'greenhouse',
        adapter_config: { board_token: 'vaulttec' },
      },
      http,
      artifacts: stubArtifacts(),
    });
    const refs = await greenhouse.discoverJobs(ctx);
    expect(http.calls[0].url).toBe(LIST_URL);
    expect(refs).toHaveLength(2);
    expect(refs[0].source_job_id).toBe('127817');
    expect(refs[0].url).toBe('https://boards.greenhouse.io/vaulttec/jobs/127817');
  });

  it('leitet board_token aus der career_url ab', async () => {
    const http = stubHttpClient({ [LIST_URL]: { status: 200, body: fixture('greenhouse-jobs.json'), contentType: 'application/json' } });
    const ctx = makeAdapterCtx({
      careerSource: { career_url: 'https://boards.greenhouse.io/vaulttec', adapter_type: 'greenhouse' },
      http,
      artifacts: stubArtifacts(),
    });
    await greenhouse.discoverJobs(ctx);
    expect(http.calls[0].url).toBe(LIST_URL);
  });

  it('legt die API-Rohantwort als api_response-Artefakt ab', async () => {
    const artifacts = stubArtifacts();
    const ctx = makeAdapterCtx({
      careerSource: { career_url: 'https://boards.greenhouse.io/vaulttec', adapter_type: 'greenhouse' },
      http: stubHttpClient({ [LIST_URL]: { status: 200, body: fixture('greenhouse-jobs.json'), contentType: 'application/json' } }),
      artifacts,
    });
    await greenhouse.discoverJobs(ctx);
    expect(artifacts.added).toHaveLength(1);
    expect(artifacts.added[0].artifactType).toBe('api_response');
  });

  it('wirft InvalidAdapterConfig ohne ermittelbaren board_token', async () => {
    const ctx = makeAdapterCtx({
      careerSource: { career_url: 'https://acme.example/karriere', adapter_type: 'greenhouse' },
    });
    await expect(greenhouse.discoverJobs(ctx)).rejects.toMatchObject({ errorClass: 'InvalidAdapterConfig' });
  });
});

describe('greenhouse.normalizeJob', () => {
  const meta = {
    crawledAt: '2026-11-30T12:00:00.000Z',
    http: { status: 200, content_type: 'application/json', url: LIST_URL },
    listedOnUrl: LIST_URL,
  };

  it('mapt die Greenhouse-Felder und validiert gegen unified-job.v1', () => {
    const raw = fixtureJson().jobs[0];
    const job = greenhouse.normalizeJob(raw, meta);

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source_job_id).toBe('127817');
    expect(job.original_url).toBe('https://boards.greenhouse.io/vaulttec/jobs/127817');
    expect(job.external_reference_number).toBe('REQ-50');
    expect(job.source.job_title).toBe('Senior Vault Designer (m/w/d)');
    // HTML -> Text (kein Markup im Ergebnis)
    expect(job.source.job_description).toContain('Wir suchen eine erfahrene');
    expect(job.source.job_description).not.toContain('<');
    // departments werden uebernommen, nicht uminterpretiert
    expect(job.source.department).toBe('Engineering, Vault Systems');
    expect(job.source.location).toBe('Berlin');
    expect(job.source.locations).toEqual(expect.arrayContaining(['Berlin', 'East Coast', 'New York City']));
    expect(job.source.language).toBe('de');
    expect(job.source.published_date).toBe('2026-10-02T08:00:00.000Z');
    expect(job.source.expiration_date).toBe('2027-01-31T23:59:59.000Z');
    expect(job.derived.adapter_type).toBe('greenhouse');
    expect(job.source_metadata).toMatchObject({ id: 127817 });
  });

  it('laesst fehlende Werte null (keine erfundenen Angaben)', () => {
    const raw = fixtureJson().jobs[1];
    const job = greenhouse.normalizeJob(raw, meta);

    expect(validateUnifiedJob(job)).toBe(true);
    expect(job.external_reference_number).toBeNull();
    expect(job.source.published_date).toBeNull();
    expect(job.source.expiration_date).toBeNull();
    expect(job.source.department).toBeNull();
    expect(job.source.responsibilities).toBeNull();
    expect(job.source.requirements).toBeNull();
    expect(job.source.benefits).toBeNull();
    expect(job.source.salary_information).toBeNull();
    expect(job.source.country).toBeNull();
    expect(job.source.remote_policy).toBeNull();
    expect(job.source.employment_type).toBeNull();
    expect(job.source.seniority_level).toBeNull();
    expect(job.source.locations).toEqual(['Remote']);
  });
});

describe('greenhouse.detect', () => {
  it('erkennt Greenhouse an URL und HTML-Marker', async () => {
    const result = await greenhouse.detect({}, 'https://boards.greenhouse.io/vaulttec', {
      html: fixture('greenhouse-page.html'),
    });
    expect(result.adapter_type).toBe('greenhouse');
    expect(result.ats_provider).toBe('greenhouse');
    expect(result.confidence).toBeGreaterThan(0.9);
    expect(result.evidence.length).toBeGreaterThanOrEqual(2);
  });

  it('liefert null ohne Signale', async () => {
    expect(await greenhouse.detect({}, 'https://acme.example/karriere', { html: '<p>hi</p>' })).toBeNull();
  });
});
