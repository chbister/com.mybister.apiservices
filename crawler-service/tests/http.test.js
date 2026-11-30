import { describe, expect, it } from 'vitest';
import { createGuardedClient, createHttpClient, HttpError } from '../src/lib/http.js';
import { stubFetch } from './helpers.js';

const PUBLIC_URL = 'https://93.184.216.34/page';

function makeClient(routes, options = {}) {
  return createHttpClient({
    fetchImpl: stubFetch(routes),
    sleep: async () => {},
    retryBaseDelayMs: 1,
    ...options,
  });
}

describe('createHttpClient', () => {
  it('liefert Status, Body und Redirect-Kette', async () => {
    const client = makeClient({
      [PUBLIC_URL]: { status: 200, body: '<h1>hi</h1>', headers: { 'content-type': 'text/html' } },
    });
    const response = await client.get(PUBLIC_URL);
    expect(response.status).toBe(200);
    expect(response.ok).toBe(true);
    expect(response.body).toBe('<h1>hi</h1>');
    expect(response.contentType).toBe('text/html');
    expect(response.redirectChain).toEqual([PUBLIC_URL]);
  });

  it('folgt Redirects und validiert jedes Ziel per SSRF-Guard', async () => {
    const target = 'https://93.184.216.34/zielseite';
    const client = makeClient({
      [PUBLIC_URL]: { status: 302, headers: { location: target } },
      [target]: { status: 200, body: 'ok' },
    });
    const response = await client.get(PUBLIC_URL);
    expect(response.body).toBe('ok');
    expect(response.redirectChain).toEqual([PUBLIC_URL, target]);

    // Redirect auf interne Adresse wird abgelehnt – BEVOR angefragt wird.
    const evil = makeClient({
      [PUBLIC_URL]: { status: 302, headers: { location: 'http://127.0.0.1/steal' } },
    });
    await expect(evil.get(PUBLIC_URL)).rejects.toMatchObject({ errorClass: 'SsrfBlocked' });
  });

  it('bricht bei zu vielen Redirects ab', async () => {
    const client = makeClient({
      [PUBLIC_URL]: { status: 302, headers: { location: PUBLIC_URL } },
    });
    await expect(client.get(PUBLIC_URL)).rejects.toMatchObject({ errorClass: 'TooManyRedirects' });
  });

  it('retried bei 5xx (max. 2) und nicht bei 4xx', async () => {
    let calls = 0;
    const client = makeClient({
      [PUBLIC_URL]: () => {
        calls += 1;
        return { status: calls < 3 ? 503 : 200, body: 'ok' };
      },
    });
    const response = await client.get(PUBLIC_URL);
    expect(response.status).toBe(200);
    expect(calls).toBe(3);

    let notFoundCalls = 0;
    const notFound = makeClient({
      [PUBLIC_URL]: () => {
        notFoundCalls += 1;
        return { status: 404, body: 'nope' };
      },
    });
    const response404 = await notFound.get(PUBLIC_URL);
    expect(response404.status).toBe(404);
    expect(notFoundCalls).toBe(1);
  });

  it('retried bei Netzwerkfehlern und wirft nach Erschoepfung', async () => {
    let calls = 0;
    const failing = stubFetch({
      [PUBLIC_URL]: () => {
        calls += 1;
        throw new TypeError('fetch failed');
      },
    });
    const client = createHttpClient({ fetchImpl: failing, sleep: async () => {}, retryBaseDelayMs: 1 });
    await expect(client.get(PUBLIC_URL)).rejects.toMatchObject({ errorClass: 'NetworkError' });
    expect(calls).toBe(3); // 1 Versuch + 2 Retries
  });

  it('erzwingt das Response-Groessenlimit', async () => {
    const client = makeClient(
      { [PUBLIC_URL]: { status: 200, body: 'x'.repeat(200) } },
      { maxResponseBytes: 100 }
    );
    await expect(client.get(PUBLIC_URL)).rejects.toMatchObject({ errorClass: 'ResponseTooLarge' });
  });

  it('schickt bedingte Header aus task.known_etags', async () => {
    const fetchImpl = stubFetch({ [PUBLIC_URL]: { status: 304, body: '' } });
    const client = createHttpClient({ fetchImpl, sleep: async () => {} });
    const response = await client.get(PUBLIC_URL, {
      conditional: { etag: 'W/"abc"', last_modified: 'Mon, 01 Jan 2026 00:00:00 GMT' },
    });
    expect(response.notModified).toBe(true);
    const headers = fetchImpl.calls[0].options.headers;
    expect(headers['If-None-Match']).toBe('W/"abc"');
    expect(headers['If-Modified-Since']).toBe('Mon, 01 Jan 2026 00:00:00 GMT');
    expect(headers['User-Agent']).toContain('CareerGraphCrawler');
  });

  it('parst JSON und meldet kaputte Antworten', async () => {
    const client = makeClient({
      [PUBLIC_URL]: { status: 200, body: '{"jobs":[]}' },
    });
    const { data } = await client.getJson(PUBLIC_URL);
    expect(data).toEqual({ jobs: [] });

    const broken = makeClient({ [PUBLIC_URL]: { status: 200, body: '{kaputt' } });
    await expect(broken.getJson(PUBLIC_URL)).rejects.toMatchObject({ errorClass: 'InvalidJson' });
  });
});

describe('createGuardedClient', () => {
  it('wirft RobotsDisallowed und zaehlt Seiten', async () => {
    const client = makeClient({ [PUBLIC_URL]: { status: 200, body: 'ok' } });
    const stats = { pagesFetched: 0 };
    const allowed = createGuardedClient({
      client,
      robots: { isAllowed: async () => true },
      stats,
    });
    await allowed.get(PUBLIC_URL);
    expect(stats.pagesFetched).toBe(1);

    const blocked = createGuardedClient({
      client,
      robots: { isAllowed: async () => false },
    });
    await expect(blocked.get(PUBLIC_URL)).rejects.toBeInstanceOf(HttpError);
    await expect(blocked.get(PUBLIC_URL)).rejects.toMatchObject({ errorClass: 'RobotsDisallowed' });
  });

  it('wendet known_etags pro URL an', async () => {
    const fetchImpl = stubFetch({ [PUBLIC_URL]: { status: 304, body: '' } });
    const client = createHttpClient({ fetchImpl, sleep: async () => {} });
    const guarded = createGuardedClient({
      client,
      robots: { isAllowed: async () => true },
      knownEtags: { [PUBLIC_URL]: { etag: 'W/"1"' } },
    });
    const response = await guarded.get(PUBLIC_URL);
    expect(response.notModified).toBe(true);
    expect(fetchImpl.calls[0].options.headers['If-None-Match']).toBe('W/"1"');
  });
});
