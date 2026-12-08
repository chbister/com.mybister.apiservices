import { describe, expect, it } from 'vitest';
import { artifactKey, createArtifactStore, DEFAULT_ARTIFACT_PREFIX, readArtifactConfig } from '../src/lib/artifacts.js';
import { validateCrawlResult } from '../src/lib/schemas.js';
import { createTestLogger } from './helpers.js';

describe('readArtifactConfig', () => {
  it('liest die S3-Env-Variablen mit Default-Prefix', () => {
    const config = readArtifactConfig({
      S3_BUCKET: 'ri-bucket',
      S3_ENDPOINT: 'https://s3.example',
      S3_REGION: 'eu-central-1',
      S3_ACCESS_KEY_ID: 'key',
      S3_SECRET_ACCESS_KEY: 'secret',
    });
    expect(config).toMatchObject({
      bucket: 'ri-bucket',
      endpoint: 'https://s3.example',
      region: 'eu-central-1',
      accessKeyId: 'key',
      secretAccessKey: 'secret',
      prefix: DEFAULT_ARTIFACT_PREFIX,
    });
    expect(readArtifactConfig({}).bucket).toBeNull();
  });
});

describe('artifactKey', () => {
  it('bildet content-addressable Keys (Prefix + sha256.slice(0,2) + sha256)', () => {
    const buffer = Buffer.from('hello', 'utf8');
    const { sha256, storageKey } = artifactKey(buffer);
    expect(sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(storageKey).toBe(`${DEFAULT_ARTIFACT_PREFIX}${sha256.slice(0, 2)}/${sha256}`);
    // Gleicher Inhalt -> gleicher Key.
    expect(artifactKey(Buffer.from('hello', 'utf8')).storageKey).toBe(storageKey);
    expect(artifactKey(Buffer.from('other', 'utf8')).storageKey).not.toBe(storageKey);
  });
});

describe('createArtifactStore', () => {
  it('ohne S3-Konfiguration: kein Upload, artifacts = []', async () => {
    const store = createArtifactStore({ config: readArtifactConfig({}) });
    expect(store.enabled).toBe(false);
    expect(await store.add({ artifactType: 'html', body: '<p>x</p>', mimeType: 'text/html' })).toBeNull();
  });

  it('mit Konfiguration: Upload und Deskriptor nach crawl-result.v1', async () => {
    const uploads = [];
    const store = createArtifactStore({
      config: readArtifactConfig({ S3_BUCKET: 'ri-bucket' }),
      upload: async (job) => {
        uploads.push(job);
      },
      logger: createTestLogger().logger,
      now: () => new Date('2026-11-30T12:00:00.000Z'),
    });

    const descriptor = await store.add({
      artifactType: 'html',
      body: '<p>Job</p>',
      mimeType: 'text/html',
      sourceUrl: 'https://acme.example/jobs/1',
      sourceJobId: '1',
    });

    expect(store.enabled).toBe(true);
    expect(uploads).toHaveLength(1);
    expect(uploads[0].key).toBe(descriptor.storage_key);
    expect(descriptor).toMatchObject({
      artifact_type: 'html',
      mime_type: 'text/html',
      source_url: 'https://acme.example/jobs/1',
      source_job_id: '1',
      captured_at: '2026-11-30T12:00:00.000Z',
    });
    expect(descriptor.file_size).toBe(Buffer.byteLength('<p>Job</p>'));
    expect(descriptor.sha256).toMatch(/^[0-9a-f]{64}$/);

    // Deskriptor ist vertragstreu.
    const result = {
      task_id: 't',
      status: 'succeeded',
      started_at: '2026-11-30T12:00:00.000Z',
      finished_at: '2026-11-30T12:00:01.000Z',
      jobs: [],
      artifacts: [descriptor],
      errors: [],
    };
    expect(validateCrawlResult(result), JSON.stringify(validateCrawlResult.errors)).toBe(true);
  });

  it('meldet Upload-Fehler und liefert keinen Deskriptor', async () => {
    const { logger, lines } = createTestLogger();
    const store = createArtifactStore({
      config: readArtifactConfig({ S3_BUCKET: 'ri-bucket' }),
      upload: async () => {
        throw new Error('S3 nicht erreichbar');
      },
      logger,
    });
    expect(await store.add({ artifactType: 'text', body: 'x', mimeType: 'text/plain' })).toBeNull();
    expect(lines.some((line) => line.level === 'warn')).toBe(true);
  });
});
