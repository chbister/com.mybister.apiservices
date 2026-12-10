import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { api, createTestApp, type TestEnv } from './helpers.js';

let env: TestEnv;

beforeAll(async () => {
  env = await createTestApp();
});

afterAll(async () => {
  await env.close();
});

describe('GET /health', () => {
  it('liefert Service-Status', async () => {
    const { status, json } = await api(env.baseUrl, 'GET', '/health');
    expect(status).toBe(200);
    expect(json.status).toBe('ok');
    expect(json.service).toBe('browseric');
  });
});

describe('GET /auth', () => {
  it('liefert die Authentifizierungsoberfläche', async () => {
    const res = await fetch(`${env.baseUrl}/auth`);
    expect(res.status).toBe(200);
    expect(res.headers.get('content-type')).toContain('text/html');
    const html = await res.text();
    expect(html).toContain('browseric');
    expect(html).toContain('Authentifizierung starten');
    expect(html).toContain('Session überprüfen');
    expect(html).toContain('Authentifizierung abschließen');
    expect(html).toContain('Abbrechen');
    expect(html).toContain('Session löschen');
    expect(html).toContain('canvas');
    expect(html).toContain('app.js');
  });
});

describe('Statische Testseite', () => {
  it('liefert /test.html', async () => {
    const res = await fetch(`${env.baseUrl}/test.html`);
    expect(res.status).toBe(200);
    const html = await res.text();
    expect(html).toContain('Interaktionstest');
    expect(html).toContain('key-log');
  });
});

describe('GET /auth/status', () => {
  it('liefert den Authentifizierungsstatus', async () => {
    const { status, json } = await api(env.baseUrl, 'GET', '/auth/status');
    expect(status).toBe(200);
    expect(json.status).toBe('not_authenticated');
    expect(json.browserRunning).toBe(false);
    expect(json.timeoutSeconds).toBe(600);
  });
});

describe('GET /browser/status', () => {
  it('liefert Browser- und Stream-Status', async () => {
    const { status, json } = await api(env.baseUrl, 'GET', '/browser/status');
    expect(status).toBe(200);
    const browser = json.browser as Record<string, unknown>;
    const stream = json.stream as Record<string, unknown>;
    expect(browser.state).toBe('stopped');
    expect(browser.viewport).toEqual({ width: 1280, height: 900 });
    expect(stream.connected).toBe(false);
    expect(stream.screencastActive).toBe(false);
  });
});

describe('Validierung', () => {
  it('lehnt ungültige URLs bei /auth/start ab', async () => {
    const bad = await api(env.baseUrl, 'POST', '/auth/start', { url: 'notaurl' });
    expect(bad.status).toBe(400);
    expect(bad.json.error).toBe('invalid_url');

    const scheme = await api(env.baseUrl, 'POST', '/auth/start', { url: 'ftp://x/y' });
    expect(scheme.status).toBe(400);
    expect(scheme.json.error).toBe('invalid_url_scheme');
  });

  it('lehnt ungültige Probe-URLs bei /auth/verify ab', async () => {
    const bad = await api(env.baseUrl, 'POST', '/auth/verify', { probeUrl: 'notaurl' });
    expect(bad.status).toBe(400);
  });
});

describe('Origin-Validierung', () => {
  it('lehnt fremde Origins bei HTTP-Requests ab', async () => {
    const res = await fetch(`${env.baseUrl}/health`, {
      headers: { Origin: 'http://evil.example' },
    });
    expect(res.status).toBe(403);
    const json = (await res.json()) as Record<string, unknown>;
    expect(json.error).toBe('origin_not_allowed');
  });

  it('akzeptiert gleichen Origin', async () => {
    const res = await fetch(`${env.baseUrl}/health`, {
      headers: { Origin: env.baseUrl },
    });
    expect(res.status).toBe(200);
  });

  it('akzeptiert Requests ohne Origin (z. B. curl)', async () => {
    const res = await fetch(`${env.baseUrl}/health`);
    expect(res.status).toBe(200);
  });
});

describe('DELETE /auth/session', () => {
  it('löscht das Profil, wenn kein Browser läuft', async () => {
    const { status, json } = await api(env.baseUrl, 'DELETE', '/auth/session');
    expect(status).toBe(200);
    expect(json.deleted).toBe(true);
    expect(json.status).toBe('not_authenticated');
  });
});
