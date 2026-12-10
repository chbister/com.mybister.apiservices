import fs from 'node:fs';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { FetchInbox, InboxResponse } from '../src/adapters/instagram-comments.js';
import { api, createTestApp, packageRoot, type TestEnv } from './helpers.js';

const fixtureRaw = fs.readFileSync(
  path.join(packageRoot, 'tests', 'fixtures', 'news-inbox.json'),
  'utf8',
);

const okInbox: InboxResponse = {
  status: 200,
  contentType: 'application/json; charset=utf-8',
  body: fixtureRaw,
};

/** Erfolg: injizierter Inbox-Fetcher zählt Aufrufe (Single-Scan-Guard-Test). */
function countingFetcher(counter: { calls: number; active: number; maxActive: number }): FetchInbox {
  return async () => {
    counter.calls += 1;
    counter.active += 1;
    counter.maxActive = Math.max(counter.maxActive, counter.active);
    await new Promise((r) => setTimeout(r, 100));
    counter.active -= 1;
    return okInbox;
  };
}

let env: TestEnv;
const counter = { calls: 0, active: 0, maxActive: 0 };

beforeAll(async () => {
  env = await createTestApp({}, { fetchInbox: countingFetcher(counter) });
  const start = await api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl });
  expect(start.status).toBe(200);
});

afterAll(async () => {
  await env.close();
});

describe('GET /comments – mit laufendem Browser (injizierter Inbox)', () => {
  it('liefert Kommentare mit Metadaten', async () => {
    const { status, json } = await api(env.baseUrl, 'GET', '/comments');
    expect(status).toBe(200);
    expect(json.requestedAt).toBeTruthy();
    expect(json.params).toEqual({ from: null, to: null, filter: 'all' });
    expect(json.source).toMatchObject({ endpoint: expect.stringContaining('/api/v1/news/inbox/') });
    expect(json.counts).toEqual({ scanned: 10, comments: 9, matched: 9, read: 6, unread: 3 });
    const comments = json.comments as Array<Record<string, unknown>>;
    expect(comments).toHaveLength(9);
    expect(comments[0].commentator).toBe('testuser_one');
    expect(comments[0].target).toEqual({
      type: 'post',
      shortcode: 'AbC123xyZ9',
      url: 'https://www.instagram.com/p/AbC123xyZ9/c/9001/',
    });
  });

  it('wendet filter=unread an', async () => {
    const { status, json } = await api(env.baseUrl, 'GET', '/comments?filter=unread');
    expect(status).toBe(200);
    const comments = json.comments as Array<Record<string, unknown>>;
    expect(comments).toHaveLength(3);
    expect(comments.every((c) => c.read === false)).toBe(true);
  });

  it('wendet den Zeitraum an', async () => {
    const { status, json } = await api(env.baseUrl, 'GET', '/comments?from=2026-11-01&to=2026-11-30');
    expect(status).toBe(200);
    const comments = json.comments as Array<Record<string, unknown>>;
    expect(comments).toHaveLength(6);
    expect((json.params as Record<string, unknown>).from).toBe('2026-11-01');
  });

  it('seriellisiert parallele Scans (single-scan-guard)', async () => {
    const before = counter.calls;
    const results = await Promise.all([
      api(env.baseUrl, 'GET', '/comments'),
      api(env.baseUrl, 'GET', '/comments?filter=read'),
      api(env.baseUrl, 'GET', '/comments?filter=unread'),
    ]);
    expect(results.every((r) => r.status === 200)).toBe(true);
    expect(counter.calls - before).toBe(3);
    // Nie zwei Scans gleichzeitig.
    expect(counter.maxActive).toBe(1);
  });
});

describe('GET /comments – echter Fetcher auf Nicht-Instagram-Seite', () => {
  it('antwortet 409 browser_not_on_instagram', async () => {
    // Eigene App OHNE injizierten Fetcher – die Testseite liegt nicht auf
    // instagram.com, der echte Fetcher lehnt deshalb ab (kein Netzwerkzugriff).
    const plain = await createTestApp();
    try {
      const start = await api(plain.baseUrl, 'POST', '/auth/start', { url: plain.testPageUrl });
      expect(start.status).toBe(200);
      const { status, json } = await api(plain.baseUrl, 'GET', '/comments');
      expect(status).toBe(409);
      expect(json.error).toBe('browser_not_on_instagram');
    } finally {
      await plain.close();
    }
  });
});

describe('GET /comments – Instagram-Fehlerantworten', () => {
  it('antwortet 409 session_not_authenticated bei nicht-JSON-Antwort', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => ({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: '<html>login</html>',
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const { status, json } = await api(app.baseUrl, 'GET', '/comments');
      expect(status).toBe(409);
      expect(json.error).toBe('session_not_authenticated');
    } finally {
      await app.close();
    }
  });

  it('antwortet 502 instagram_http_* bei HTTP-Fehler von Instagram', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => ({
        status: 404,
        contentType: 'text/html',
        body: 'not found',
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const { status, json } = await api(app.baseUrl, 'GET', '/comments');
      expect(status).toBe(502);
      expect(json.error).toBe('instagram_http_404');
    } finally {
      await app.close();
    }
  });

  it('antwortet 502 inbox_shape_invalid bei unerwarteter Struktur', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => ({
        status: 200,
        contentType: 'application/json',
        body: '{"status":"ok","new_stories":[]}',
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const { status, json } = await api(app.baseUrl, 'GET', '/comments');
      expect(status).toBe(502);
      expect(json.error).toBe('inbox_shape_invalid');
    } finally {
      await app.close();
    }
  });

  it('antwortet 502 inbox_fetch_failed bei Fetch-Ausnahme', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => {
        throw new Error('execution context destroyed');
      },
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const { status, json } = await api(app.baseUrl, 'GET', '/comments');
      expect(status).toBe(502);
      expect(json.error).toBe('inbox_fetch_failed');
    } finally {
      await app.close();
    }
  });
});
