import { describe, expect, it } from 'vitest';
import personio, { parsePersonioXml } from '../src/adapters/personio.js';
import { validateUnifiedJob } from '../src/lib/schemas.js';
import { fixture, makeAdapterCtx, stubArtifacts, stubHttpClient } from './helpers.js';

const XML_URL = 'https://acme.jobs.personio.de/xml';

describe('parsePersonioXml', () => {
  it('parst Positionen inkl. jobDescriptions/Sektionen und additionalOffices', () => {
    const positions = parsePersonioXml(fixture('personio.xml'));
    expect(positions).toHaveLength(2);

    const first = positions[0];
    expect(first.id).toBe('2908898');
    expect(first.name).toBe('Software Engineer Frontend (m/w/d)');
    expect(first.subcompany).toBe('Acme SE & Co. KG');
    expect(first.office).toBe('Munich');
    expect(first.additionalOffices).toEqual(['Berlin']);
    expect(first.department).toBe('Product and Tech');
    expect(first.seniority).toBe('experienced');
    expect(first.schedule).toBe('full-time');
    expect(first.employmentType).toBe('permanent');
    expect(first.createdAt).toBe('2026-11-26T16:55:38+00:00');
    expect(first.salaryInformation).toMatchObject({ min: '70000.00', currencyCode: 'EUR', type: 'yearly' });
    expect(first.jobDescriptions).toHaveLength(2);
    expect(first.jobDescriptions[0].name).toBe('Deine Aufgaben');
    expect(first.jobDescriptions[0].sections[0]).toContain('Design-System-Komponenten');

    const second = positions[1];
    expect(second.jobDescriptions).toEqual([]);
    expect(second.additionalOffices).toEqual([]);
    expect(second.salaryInformation).toBeNull();
  });
});

describe('personio.discoverJobs', () => {
  it('baut die XML-URL und leitet die Job-URL aus id ab', async () => {
    const http = stubHttpClient({
      [XML_URL]: { status: 200, body: fixture('personio.xml'), contentType: 'application/xml' },
    });
    const ctx = makeAdapterCtx({
      careerSource: {
        career_url: XML_URL,
        adapter_type: 'personio',
        adapter_config: { subdomain: 'acme' },
      },
      http,
      artifacts: stubArtifacts(),
    });
    const refs = await personio.discoverJobs(ctx);
    expect(refs).toHaveLength(2);
    expect(refs[0].source_job_id).toBe('2908898');
    expect(refs[0].url).toBe('https://acme.jobs.personio.de/job/2908898');
  });

  it('wirft InvalidAdapterConfig ohne ermittelbare Subdomain', async () => {
    const ctx = makeAdapterCtx({
      careerSource: { career_url: 'https://acme.example/karriere', adapter_type: 'personio' },
    });
    await expect(personio.discoverJobs(ctx)).rejects.toMatchObject({ errorClass: 'InvalidAdapterConfig' });
  });
});

describe('personio.normalizeJob', () => {
  const meta = {
    crawledAt: '2026-11-30T12:00:00.000Z',
    http: { status: 200, content_type: 'application/xml', url: XML_URL },
    listedOnUrl: XML_URL,
  };

  it('mapt die Personio-Felder und validiert gegen unified-job.v1', () => {
    const position = parsePersonioXml(fixture('personio.xml'))[0];
    const job = personio.normalizeJob({ ...position, url: 'https://acme.jobs.personio.de/job/2908898' }, meta);

    expect(validateUnifiedJob(job), JSON.stringify(validateUnifiedJob.errors)).toBe(true);
    expect(job.source_job_id).toBe('2908898');
    expect(job.original_url).toBe('https://acme.jobs.personio.de/job/2908898');
    expect(job.source.job_title).toBe('Software Engineer Frontend (m/w/d)');
    // Beide jobDescriptions landen mit Sektionsnamen im Beschreibungstext.
    expect(job.source.job_description).toContain('Deine Aufgaben');
    expect(job.source.job_description).toContain('Dein Profil');
    expect(job.source.job_description).not.toContain('<');
    expect(job.source.department).toBe('Product and Tech');
    expect(job.source.business_unit).toBe('Acme SE & Co. KG');
    expect(job.source.employment_type).toBe('full-time');
    expect(job.source.seniority_level).toBe('experienced');
    expect(job.source.location).toBe('Munich');
    expect(job.source.locations).toEqual(['Munich', 'Berlin']);
    expect(job.source.published_date).toBe('2026-11-26T16:55:38.000Z');
    expect(job.source.salary_information).toBe('70000.00-90000.00 EUR yearly');
    expect(job.derived.adapter_type).toBe('personio');
  });

  it('laesst fehlende Werte null', () => {
    const position = parsePersonioXml(fixture('personio.xml'))[1];
    const job = personio.normalizeJob({ ...position, url: 'https://acme.jobs.personio.de/job/2903246' }, meta);

    expect(validateUnifiedJob(job)).toBe(true);
    expect(job.source.job_description).toBeNull();
    expect(job.source.salary_information).toBeNull();
    expect(job.source.business_unit).toBeNull();
    expect(job.source.seniority_level).toBe('entry-level');
    expect(job.source.employment_type).toBe('full-or-part-time');
    expect(job.source.expiration_date).toBeNull();
    expect(job.external_reference_number).toBeNull();
    expect(job.source.locations).toEqual(['Amsterdam']);
  });
});

describe('personio.detect', () => {
  it('erkennt Personio an URL und HTML-Marker', async () => {
    const result = await personio.detect({}, XML_URL, { html: fixture('personio-page.html') });
    expect(result.adapter_type).toBe('personio');
    expect(result.confidence).toBeGreaterThan(0.9);
  });

  it('liefert null ohne Signale', async () => {
    expect(await personio.detect({}, 'https://acme.example/karriere', { html: '<p>hi</p>' })).toBeNull();
  });
});
