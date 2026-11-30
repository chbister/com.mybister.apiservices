import http from 'node:http';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createApp } from '../src/server.js';
import { validateCrawlResult } from '../src/lib/schemas.js';
import { createTestLogger } from './helpers.js';

/** Startet einen lokalen Callback-Empfaenger (loopback, kein Internet). */
function startCallbackServer() {
  return new Promise((resolve) => {
    const received = [];
    const server = http.createServer((req, res) => {
      let body = '';
      req.on('data', (chunk) => {
        body += chunk;
      });
      req.on('end', () => {
        received.push({
          method: req.method,
          url: req.url,
          headers: req.headers,
          body: body ? JSON.parse(body) : null,
        });
        res.statusCode = 200;
        res.end('ok');
      });
    });
    server.listen(0, '127.0.0.1', () => {
      resolve({ server, received, port: server.address().port });
    });
  });
}

/** Pollt bis die Bedingung zutrifft oder das Zeitlimit ablaeuft. */
async function waitFor(check, timeoutMs = 3000) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const value = await check();
    if (value) {
      return value;
    }
    if (Date.now() > deadline) {
      throw new Error('waitFor: Zeitlimit abgelaufen');
    }
    await new Promise((resolve) => setTimeout(resolve, 25));
  }
}

describe('crawler-service HTTP-API', () => {
  let appServer;
  let callback;
  let baseUrl;

  beforeAll(async () => {
    callback = await startCallbackServer();
    const app = createApp({ logger: createTestLogger().logger });
    await new Promise((resolve) => {
      appServer = app.listen(0, '127.0.0.1', resolve);
    });
    baseUrl = `http://127.0.0.1:${appServer.address().port}`;
  });

  afterAll(async () => {
    await new Promise((resolve) => appServer.close(resolve));
    await new Promise((resolve) => callback.server.close(resolve));
  });

  it('GET /health meldet ok und die Adapterliste', async () => {
    const response = await fetch(`${baseUrl}/health`);
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.status).toBe('ok');
    expect(body.service).toBe('crawler');
    expect(body.adapters).toContain('greenhouse');
    expect(body.adapters).toContain('generic_playwright');
  });

  it('POST /v1/crawl validiert den Task und antwortet 400 mit Fehlerliste', async () => {
    const response = await fetch(`${baseUrl}/v1/crawl`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ task_id: 'x' }),
    });
    expect(response.status).toBe(400);
    const body = await response.json();
    expect(body.error).toBe('invalid crawl task');
    expect(Array.isArray(body.errors)).toBe(true);
    expect(body.errors.length).toBeGreaterThan(0);
  });

  it('POST /v1/crawl lehnt unbekannte adapter_type-Werte ab', async () => {
    const response = await fetch(`${baseUrl}/v1/crawl`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        task_id: 'x',
        callback_url: 'https://mgmt.example/hooks/crawl',
        career_source: { career_url: 'https://acme.example/karriere', adapter_type: 'unbekannt' },
      }),
    });
    expect(response.status).toBe(400);
    const body = await response.json();
    expect(body.errors.some((error) => error.path === '/career_source/adapter_type')).toBe(true);
  });

  it('POST /v1/crawl verarbeitet asynchron und GET /v1/crawl/:id meldet den Status', async () => {
    const task = {
      task_id: 'itest-1',
      callback_url: `http://127.0.0.1:${callback.port}/hooks/crawl`,
      career_source: {
        // Ohne board_token-Ableitung -> Task faellt schnell und ohne
        // Netzzugriff als failed durch, wird aber zuverlaessig geliefert.
        career_url: 'https://acme.example/karriere',
        adapter_type: 'greenhouse',
      },
    };

    const accept = await fetch(`${baseUrl}/v1/crawl`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(task),
    });
    expect(accept.status).toBe(202);
    expect(await accept.json()).toEqual({ task_id: 'itest-1', status: 'accepted' });

    // Wiederholte Annahme derselben task_id ist idempotent.
    const again = await fetch(`${baseUrl}/v1/crawl`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(task),
    });
    expect(again.status).toBe(202);

    const state = await waitFor(async () => {
      const response = await fetch(`${baseUrl}/v1/crawl/itest-1`);
      const body = await response.json();
      return body.status !== 'processing' ? body : null;
    });
    expect(state).toEqual({ task_id: 'itest-1', status: 'delivered' });

    // Callback-Empfang: Result vertragstreu, Status failed (kein Ergebnis).
    await waitFor(() => callback.received.length > 0);
    const delivered = callback.received.find((entry) => entry.headers['x-crawl-task-id'] === 'itest-1');
    expect(delivered).toBeTruthy();
    expect(delivered.method).toBe('POST');
    expect(delivered.headers['content-type']).toContain('application/json');
    expect(validateCrawlResult(delivered.body), JSON.stringify(validateCrawlResult.errors)).toBe(true);
    expect(delivered.body.status).toBe('failed');
  });

  it('GET /v1/crawl/:id antwortet 404 fuer unbekannte Tasks', async () => {
    const response = await fetch(`${baseUrl}/v1/crawl/gibts-nicht`);
    expect(response.status).toBe(404);
  });

  it('POST /v1/detect validiert die URL (SSRF)', async () => {
    for (const url of ['file:///etc/passwd', 'http://127.0.0.1/', 'http://169.254.169.254/latest/']) {
      const response = await fetch(`${baseUrl}/v1/detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url }),
      });
      expect(response.status, url).toBe(400);
      const body = await response.json();
      expect(body.errors[0].path).toBe('/url');
    }
  });

  it('POST /v1/detect akzeptiert syntaktisch gueltige URLs nur mit http(s)', async () => {
    const response = await fetch(`${baseUrl}/v1/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    expect(response.status).toBe(400);
    const body = await response.json();
    expect(body.errors[0].path).toBe('/url');
  });
});
