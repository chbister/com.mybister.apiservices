import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { api, createTestApp, sleep, type TestEnv } from './helpers.js';

/**
 * Session-Management und Instagram-Adapter – getestet gegen lokale
 * Fixture-Seiten und erfundene Cookies (niemals echte Zugangsdaten,
 * niemals echte Instagram-Requests).
 */

let env: TestEnv;
let fixtures: { login: string; authenticated: string; challenge: string };

/** Erfundene Session-Cookies (keine echten Werte). Ablaufdatum nötig,
 *  damit Chromium sie ins Profil schreibt. */
const FAKE_COOKIES = [
  {
    name: 'sessionid',
    value: 'fixture-session-value',
    domain: '.instagram.com',
    path: '/',
    expires: Math.round(Date.now() / 1000) + 30 * 24 * 3600,
  },
  {
    name: 'csrftoken',
    value: 'fixture-csrf-value',
    domain: '.instagram.com',
    path: '/',
    expires: Math.round(Date.now() / 1000) + 30 * 24 * 3600,
  },
];

async function currentPage() {
  const page = env.ctx.manager.getPage();
  if (!page) throw new Error('keine aktive Seite');
  return page;
}

beforeAll(async () => {
  env = await createTestApp();
  fixtures = {
    login: `${env.baseUrl}/fixtures/login.html`,
    authenticated: `${env.baseUrl}/fixtures/authenticated.html`,
    challenge: `${env.baseUrl}/fixtures/challenge.html`,
  };
});

afterAll(async () => {
  await env.close();
});

describe('Session-Management (Fixture-basiert)', () => {
  it('startet auf der Login-Fixture und meldet awaiting_login', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/start', {
      url: fixtures.login,
    });
    expect(status).toBe(200);
    expect(json.status).toBe('awaiting_login');
    expect(json.browserRunning).toBe(true);

    const report = (await api(env.baseUrl, 'GET', '/auth/status')).json;
    const detection = report.detection as Record<string, unknown> | null;
    expect(detection).not.toBeNull();
    expect(detection?.state).toBe('not_authenticated');
    // Login-Formular sichtbar -> nicht als authentifiziert gemeldet.
    const indicators = detection?.indicators as Record<string, boolean>;
    expect(indicators.loginFormAbsent).toBe(false);
  });

  it('meldet session_expired bei Cookies + sichtbarem Login-Formular', async () => {
    const page = await currentPage();
    await page.context().addCookies(FAKE_COOKIES);

    const { status, json } = await api(env.baseUrl, 'POST', '/auth/verify');
    expect(status).toBe(200);
    expect(json.status).toBe('session_expired');
    expect(json.temporaryContextUsed).toBe(false);

    const detection = json.detection as Record<string, unknown>;
    expect(detection.state).toBe('session_expired');
    expect(detection.reason).toBe('cookies_present_but_login_visible');
  });

  it('meldet authenticated bei mehreren positiven Indikatoren', async () => {
    const page = await currentPage();
    await page.goto(fixtures.authenticated, { waitUntil: 'domcontentloaded' });

    const { status, json } = await api(env.baseUrl, 'POST', '/auth/verify');
    expect(status).toBe(200);
    expect(json.status).toBe('authenticated');

    const detection = json.detection as Record<string, unknown>;
    expect(detection.state).toBe('authenticated');
    expect(detection.reason).toBe('multiple_indicators_confirmed');
    expect(detection.positiveCount as number).toBeGreaterThanOrEqual(
      detection.requiredPositive as number,
    );
    const indicators = detection.indicators as Record<string, boolean>;
    expect(indicators.sessionCookiesPresent).toBe(true);
    expect(indicators.authenticatedUiVisible).toBe(true);
    expect(indicators.loginFormAbsent).toBe(true);
    expect(indicators.challengeDetected).toBe(false);
  });

  it('meldet challenge_required bei 2FA-/Challenge-Seite', async () => {
    const page = await currentPage();
    await page.goto(fixtures.challenge, { waitUntil: 'domcontentloaded' });

    const { status, json } = await api(env.baseUrl, 'POST', '/auth/verify');
    expect(status).toBe(200);
    expect(json.status).toBe('challenge_required');

    const detection = json.detection as Record<string, unknown>;
    expect(detection.state).toBe('challenge_required');
    expect(detection.reason).toBe('challenge_or_2fa_detected');
  });

  it('finish schließt den Browser, Status bleibt erhalten', async () => {
    const page = await currentPage();
    await page.goto(fixtures.authenticated, { waitUntil: 'domcontentloaded' });
    await api(env.baseUrl, 'POST', '/auth/verify');

    const { status, json } = await api(env.baseUrl, 'POST', '/auth/finish');
    expect(status).toBe(200);
    expect(json.browserRunning).toBe(false);
    expect(json.status).toBe('authenticated');
  });

  it('verify startet bei geschlossenem Browser einen temporären Kontext', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/verify', {
      probeUrl: fixtures.authenticated,
    });
    expect(status).toBe(200);
    expect(json.temporaryContextUsed).toBe(true);
    expect(json.status).toBe('authenticated');
    // Temporärer Kontext wird wieder geschlossen.
    expect(json.browserRunning).toBe(false);
  });

  it('verify mit Probe-URL der Login-Fixture meldet session_expired', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/verify', {
      probeUrl: fixtures.login,
    });
    expect(status).toBe(200);
    expect(json.temporaryContextUsed).toBe(true);
    expect(json.status).toBe('session_expired');
    expect(json.browserRunning).toBe(false);
  });

  it('cancel setzt den Status zurück', async () => {
    const { status, json } = await api(env.baseUrl, 'POST', '/auth/cancel');
    expect(status).toBe(200);
    expect(json.status).toBe('not_authenticated');
    expect(json.browserRunning).toBe(false);
    expect(json.detection).toBeNull();
  });

  it('DELETE session löscht das Profil', async () => {
    const { status, json } = await api(env.baseUrl, 'DELETE', '/auth/session');
    expect(status).toBe(200);
    expect(json.deleted).toBe(true);
    expect(json.status).toBe('not_authenticated');
  });
});

describe('Auth-Timeout', () => {
  it('setzt nach Ablauf der Timeout-Dauer den Status auf error', async () => {
    const timed = await createTestApp({ AUTH_TIMEOUT_SECONDS: '1' });
    try {
      const start = await api(timed.baseUrl, 'POST', '/auth/start', {
        url: `${timed.baseUrl}/fixtures/login.html`,
      });
      expect(start.status).toBe(200);
      expect(start.json.status).toBe('awaiting_login');

      // Wartet, bis der Timeout greift und der Browser gestoppt wird.
      let report: Record<string, unknown> = {};
      const deadline = Date.now() + 8_000;
      while (Date.now() < deadline) {
        report = (await api(timed.baseUrl, 'GET', '/auth/status')).json;
        if (report.status === 'error' && report.browserRunning === false) break;
        await sleep(200);
      }

      expect(report.status).toBe('error');
      expect(report.error).toBe('auth_timeout_after_1s');
      expect(report.browserRunning).toBe(false);
    } finally {
      await timed.close();
    }
  }, 30_000);
});
