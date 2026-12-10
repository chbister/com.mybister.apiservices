import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { api, createTestApp, sleep, WsProbe, type TestEnv } from './helpers.js';

/**
 * Concurrent-Access-Tests: parallele REST-Aufrufe, konkurrierende
 * WebSocket-Verbindungen und gemischte Last – ohne Konsistenzverlust
 * und ohne zweite Browser-Instanz.
 */

let env: TestEnv;

beforeAll(async () => {
  env = await createTestApp();
  const start = await api(env.baseUrl, 'POST', '/auth/start', {
    url: env.testPageUrl,
  });
  expect(start.status).toBe(200);
});

afterAll(async () => {
  await env.close();
});

describe('Concurrent Access', () => {
  it('parallele /auth/start erzeugen nur eine Browser-Instanz', async () => {
    const before = env.ctx.manager.getLaunchCount();
    const results = await Promise.all(
      Array.from({ length: 10 }, () =>
        api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl }),
      ),
    );
    for (const r of results) {
      expect(r.status).toBe(200);
      expect(r.json.browserRunning).toBe(true);
    }
    expect(env.ctx.manager.getLaunchCount()).toBe(before);
  });

  it('parallele Status-Abfragen liefern konsistente Ergebnisse', async () => {
    const results = await Promise.all(
      Array.from({ length: 20 }, (_, i) =>
        i % 2 === 0
          ? api(env.baseUrl, 'GET', '/auth/status')
          : api(env.baseUrl, 'GET', '/browser/status'),
      ),
    );
    for (const r of results) {
      expect(r.status).toBe(200);
    }
    const authResults = results.filter((_, i) => i % 2 === 0);
    const statuses = new Set(authResults.map((r) => r.json.status));
    expect(statuses.size).toBe(1);
    expect([...statuses][0]).toBe('awaiting_login');
  });

  it('parallele verify-Aufrufe werden serialisiert', async () => {
    const results = await Promise.all(
      Array.from({ length: 5 }, () => api(env.baseUrl, 'POST', '/auth/verify')),
    );
    for (const r of results) {
      expect(r.status).toBe(200);
      expect(r.json.temporaryContextUsed).toBe(false);
    }
    const statuses = new Set(results.map((r) => r.json.status));
    expect(statuses.size).toBe(1);
  });

  it('nur eine WebSocket-Verbindung gewinnt das Rennen', async () => {
    const [first, second] = await Promise.all([
      WsProbe.connect(env.baseUrl),
      WsProbe.connect(env.baseUrl),
    ]);

    // Genau eine Verbindung bleibt aktiv, die andere wird abgewiesen.
    const infos = await Promise.all(
      [first, second].map(async (probe) => {
        try {
          await probe.waitFor((m) => m.type === 'info', 5_000);
          return { probe, won: true };
        } catch {
          const closeInfo = await probe.waitForClose(5_000).catch(() => null);
          return { probe, won: false, closeInfo };
        }
      }),
    );

    const winners = infos.filter((r) => r.won);
    const losers = infos.filter((r) => !r.won);
    expect(winners).toHaveLength(1);
    expect(losers).toHaveLength(1);
    expect(losers[0].closeInfo?.code).toBe(4409);
    expect(winners[0].probe.isOpen).toBe(true);

    winners[0].probe.close();
    await winners[0].probe.waitForClose();
  });

  it('gemischte parallele Last (REST + WS) ohne Fehler', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    await probe.waitFor((m) => m.type === 'info');

    const tasks: Promise<unknown>[] = [];
    for (let i = 0; i < 10; i += 1) {
      tasks.push(api(env.baseUrl, 'GET', '/auth/status'));
      tasks.push(api(env.baseUrl, 'GET', '/browser/status'));
      tasks.push(api(env.baseUrl, 'GET', '/health'));
      probe.send({
        type: 'mouse',
        event: 'mouseMoved',
        x: i * 10,
        y: i * 10,
        canvasWidth: 1280,
        canvasHeight: 900,
        button: 'none',
        buttons: 0,
        modifiers: 0,
      });
    }
    const results = await Promise.all(tasks);
    for (const r of results) {
      expect((r as { status: number }).status).toBe(200);
    }

    // Stream funktioniert nach der Last weiter.
    const page = env.ctx.manager.getPage();
    if (!page) throw new Error('keine aktive Seite');
    await page.evaluate(`document.title = 'load-' + Date.now()`);
    const frame = await probe.waitForFrame(1, 15_000);
    expect(String(frame.data).length).toBeGreaterThan(100);

    probe.close();
    await probe.waitForClose();
    await sleep(200);
  });

  it('DELETE während laufendem Browser liefert für alle Aufrufe 409', async () => {
    await api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl });
    const results = await Promise.all(
      Array.from({ length: 5 }, () => api(env.baseUrl, 'DELETE', '/auth/session')),
    );
    for (const r of results) {
      expect(r.status).toBe(409);
      expect(r.json.error).toBe('browser_still_running');
    }
    await api(env.baseUrl, 'POST', '/auth/cancel');
  });
});
