import { describe, expect, it } from 'vitest';
import {
  collapseWhitespace,
  createUnifiedJob,
  formatSalary,
  htmlToText,
  joinOrNull,
  nullIfEmpty,
  toAbsoluteUrl,
  toIsoDate,
  uniqueStrings,
} from '../src/normalize.js';

describe('collapseWhitespace', () => {
  it('kollabiert Whitespace-Laeufe', () => {
    expect(collapseWhitespace('  a \n\t b  ')).toBe('a b');
    expect(collapseWhitespace('')).toBe('');
  });
});

describe('htmlToText', () => {
  it('entfernt Markup und kollabiert Whitespace', () => {
    expect(htmlToText('<p>Hello <b>World</b></p><script>evil()</script>')).toBe('Hello World');
    expect(htmlToText('<ul><li>a</li><li>b</li></ul>')).toBe('a b');
  });

  it('liefert null statt leerem String', () => {
    expect(htmlToText('')).toBeNull();
    expect(htmlToText(null)).toBeNull();
    expect(htmlToText('<p>   </p>')).toBeNull();
  });
});

describe('nullIfEmpty', () => {
  it('mappt leere Werte auf null', () => {
    expect(nullIfEmpty('')).toBeNull();
    expect(nullIfEmpty('   ')).toBeNull();
    expect(nullIfEmpty(null)).toBeNull();
    expect(nullIfEmpty(undefined)).toBeNull();
    expect(nullIfEmpty(5)).toBe('5');
    expect(nullIfEmpty('x')).toBe('x');
  });
});

describe('toAbsoluteUrl', () => {
  it('lost relative URLs auf', () => {
    expect(toAbsoluteUrl('/jobs/1', 'https://acme.example/karriere')).toBe('https://acme.example/jobs/1');
    expect(toAbsoluteUrl('https://other.example/x', 'https://acme.example/')).toBe('https://other.example/x');
    expect(toAbsoluteUrl('//cdn.example/x', 'https://acme.example/')).toBe('https://cdn.example/x');
  });

  it('lehnt nicht-http(s) und Unsinn ab', () => {
    expect(toAbsoluteUrl('javascript:void(0)', 'https://acme.example/')).toBeNull();
    expect(toAbsoluteUrl('mailto:a@b.c', 'https://acme.example/')).toBeNull();
    expect(toAbsoluteUrl('', 'https://acme.example/')).toBeNull();
    expect(toAbsoluteUrl(null, 'https://acme.example/')).toBeNull();
    expect(toAbsoluteUrl('relative-ohne-base', 'not-a-url')).toBeNull();
  });
});

describe('toIsoDate', () => {
  it('parst ISO, deutsche Datumsformate und Epoch-Millis', () => {
    expect(toIsoDate('2026-11-02')).toBe('2026-11-02T00:00:00.000Z');
    expect(toIsoDate('2026-11-26T16:55:38+00:00')).toBe('2026-11-26T16:55:38.000Z');
    expect(toIsoDate('13.05.2026')).toBe('2026-05-13T00:00:00.000Z');
    expect(toIsoDate(1788199939703)).toBe('2026-08-31T18:12:19.703Z');
    expect(toIsoDate('1788199939703')).toBe('2026-08-31T18:12:19.703Z');
  });

  it('liefert null bei ungueltigen Werten', () => {
    expect(toIsoDate(null)).toBeNull();
    expect(toIsoDate('')).toBeNull();
    expect(toIsoDate('kein datum')).toBeNull();
    expect(toIsoDate({})).toBeNull();
    expect(toIsoDate(NaN)).toBeNull();
  });
});

describe('uniqueStrings/joinOrNull', () => {
  it('entfernt Duplikate und Leerwerte', () => {
    expect(uniqueStrings(['a', '', null, 'a', 'b'])).toEqual(['a', 'b']);
    expect(joinOrNull(['a', null, 'b'], '\n')).toBe('a\nb');
    expect(joinOrNull([])).toBeNull();
  });
});

describe('formatSalary', () => {
  it('rendert strukturierte Gehaltsangaben ohne Umrechnung', () => {
    expect(formatSalary({ min: 70000, max: 95000, currency: 'USD' })).toBe('70000-95000 USD');
    expect(
      formatSalary({ value: { minValue: 60000, maxValue: 80000, currency: 'EUR', unitText: 'YEAR' } })
    ).toBe('60000-80000 EUR YEAR');
    expect(formatSalary(null)).toBeNull();
  });
});

describe('createUnifiedJob', () => {
  const base = {
    source_job_id: '123',
    original_url: 'https://acme.example/jobs/1',
    observed: {
      crawled_at: '2026-11-30T12:00:00.000Z',
      original_url: 'https://acme.example/jobs/1',
      http_status: 200,
      content_type: 'text/html',
      listed_on_url: 'https://acme.example/karriere',
    },
  };

  it('fuellt alle fehlenden Quellangaben mit null', () => {
    const job = createUnifiedJob({ ...base, source: { job_title: 'X' } });
    expect(job.schema_version).toBe('1.0');
    expect(job.source.job_title).toBe('X');
    expect(job.source.job_description).toBeNull();
    expect(job.source.responsibilities).toBeNull();
    expect(job.source.requirements).toBeNull();
    expect(job.source.benefits).toBeNull();
    expect(job.source.department).toBeNull();
    expect(job.source.employment_type).toBeNull();
    expect(job.source.location).toBeNull();
    expect(job.source.country).toBeNull();
    expect(job.source.salary_information).toBeNull();
    expect(job.source.published_date).toBeNull();
    expect(job.source.expiration_date).toBeNull();
    expect(job.source.application_url).toBeNull();
    expect(job.source.locations).toEqual([]);
    expect(job.external_reference_number).toBeNull();
    expect(job.derived).toEqual({
      canonical_url: null,
      normalized_language: null,
      adapter_type: null,
    });
  });

  it('uebernimmt beobachtete Fakten und lehnt unbekannte source-Felder ab', () => {
    const job = createUnifiedJob({
      ...base,
      source: { job_title: 'X', nicht_im_vertrag: 'y' },
      derived: { adapter_type: 'generic_html' },
    });
    expect(job.source.nicht_im_vertrag).toBeUndefined();
    expect(job.derived.adapter_type).toBe('generic_html');
    expect(job.observed.listed_on_url).toBe('https://acme.example/karriere');
    expect(job.observed.crawled_at).toBe('2026-11-30T12:00:00.000Z');
    expect(job.source_metadata).toEqual({});
  });
});
