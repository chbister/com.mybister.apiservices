import fs from 'node:fs';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { api, createTestApp, sleep, type TestEnv } from './helpers.js';

let env: TestEnv;

beforeAll(async () => {
  env = await createTestApp();
});

afterAll(async () => {
  await env.close();
});

describe('Browser-Lifecycle', () => {
  it('startet Chromium headless mit der Ziel-URL', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/start', {
      url: env.testPageUrl,
    });
    expect(status).toBe(200);
    expect(json.status).toBe('awaiting_login');
    expect(json.browserRunning).toBe(true);

    const browserStatus = (await api(env.baseUrl, 'GET', '/browser/status')).json;
    const browser = browserStatus.browser as Record<string, unknown>;
    expect(browser.state).toBe('running');
    expect(String(browser.url)).toContain('/test.html');
    expect(browser.profileDirectory).toBe(env.config.profileDirectory);
  });

  it('erzeugt bei mehrfachem /auth/start keine zweite Instanz', async () => {
    const launchesBefore = env.ctx.manager.getLaunchCount();

    const results = await Promise.all([
      api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl }),
      api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl }),
      api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl }),
      api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl }),
      api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl }),
    ]);

    for (const r of results) {
      expect(r.status).toBe(200);
      expect(r.json.browserRunning).toBe(true);
    }

    expect(env.ctx.manager.getLaunchCount()).toBe(launchesBefore);
  });

  it('legt das Profil mit restriktiven Rechten an', () => {
    const profileDir = env.config.profileDirectory;
    expect(fs.existsSync(profileDir)).toBe(true);
    const mode = fs.statSync(profileDir).mode & 0o777;
    expect(mode & 0o077).toBe(0); // keine Rechte für Gruppe/Andere
  });

  it('setzt den Auth-Status beim Start korrekt', async () => {
    const { json } = await api(env.baseUrl, 'GET', '/auth/status');
    // Testseite ohne Instagram-Indikatoren -> kein Erfolg gemeldet.
    expect(['awaiting_login', 'not_authenticated']).toContain(json.status);
    expect(json.browserRunning).toBe(true);
    expect(String(json.url)).toContain('/test.html');
  });

  it('beantwortet /auth/start auch bei laufendem Browser idempotent', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/start', {
      url: env.testPageUrl,
    });
    expect(status).toBe(200);
    expect(env.ctx.manager.getLaunchCount()).toBe(1);
    expect(json.browserRunning).toBe(true);
  });

  it('schließt den Browser sauber beim Finish', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/finish');
    expect(status).toBe(200);
    expect(json.browserRunning).toBe(false);

    const browserStatus = (await api(env.baseUrl, 'GET', '/browser/status')).json;
    const browser = browserStatus.browser as Record<string, unknown>;
    expect(browser.state).toBe('stopped');
    expect(browser.url).toBe('');

    // Lockfile freigegeben.
    expect(fs.existsSync(path.join(env.config.profileDirectory, '.profile.lock'))).toBe(false);
  });

  it('startet nach Finish wieder mit demselben Profil', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/start', {
      url: env.testPageUrl,
    });
    expect(status).toBe(200);
    expect(json.browserRunning).toBe(true);
    expect(env.ctx.manager.getLaunchCount()).toBe(2);
  });

  it('bricht mit /auth/cancel ab und setzt den Status zurück', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/cancel');
    expect(status).toBe(200);
    expect(json.status).toBe('not_authenticated');
    expect(json.browserRunning).toBe(false);
  });

  it('startet nach Cancel erneut', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/start', {
      url: env.testPageUrl,
    });
    expect(status).toBe(200);
    expect(json.browserRunning).toBe(true);
    await api(env.baseUrl, 'POST', '/auth/finish');
  });

  it('verweigert das Löschen der Session bei laufendem Browser', async () => {
    await api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl });
    const { status, json } = await api(env.baseUrl, 'DELETE', '/auth/session');
    expect(status).toBe(409);
    expect(json.error).toBe('browser_still_running');
    await api(env.baseUrl, 'POST', '/auth/cancel');
  });

  it('startet nach dem Löschen des Profils frisch', async () => {
    const del = await api(env.baseUrl, 'DELETE', '/auth/session');
    expect(del.status).toBe(200);
    expect(del.json.deleted).toBe(true);
    expect(fs.existsSync(env.config.profileDirectory)).toBe(true);

    const { status, json } = await api(env.baseUrl, 'POST', '/auth/start', {
      url: env.testPageUrl,
    });
    expect(status).toBe(200);
    expect(json.browserRunning).toBe(true);
    await api(env.baseUrl, 'POST', '/auth/cancel');
    await sleep(200);
  });
});
