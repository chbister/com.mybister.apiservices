import { execFile } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { afterAll, describe, expect, it } from 'vitest';
import { api, createTestApp, packageRoot } from './helpers.js';

/**
 * Profil-Persistenz über echte Node-Prozessneustarts.
 *
 * Teil 1: Zwei getrennte tsx-Prozesse schreiben bzw. lesen localStorage
 *         und Cookies aus demselben Profilverzeichnis.
 * Teil 2: Der Service startet zweimal mit demselben SESSION_DIRECTORY –
 *         die Session-Cookies müssen nach dem Neustart weiterhin
 *         vorliegen (verify meldet authenticated).
 *
 * Es werden ausschließlich erfundene Werte verwendet.
 */

const execFileAsync = promisify(execFile);
const tsxPath = path.join(packageRoot, 'node_modules', '.bin', 'tsx');
const runnerPath = path.join(packageRoot, 'tests', 'helpers', 'persistence-runner.ts');

const tempDirs: string[] = [];

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterAll(() => {
  for (const dir of tempDirs) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe('Profil-Persistenz über Prozessneustarts', () => {
  it('localStorage und Cookies überleben einen vollständigen Prozessneustart', async () => {
    const profileDir = makeTempDir('browseric-profile-');

    // Prozess 1: Werte anlegen, sauber beenden.
    await execFileAsync(tsxPath, [runnerPath, 'write', profileDir], {
      cwd: packageRoot,
      timeout: 60_000,
    });

    // Prozess 2: Werte aus demselben Profil lesen.
    const { stdout } = await execFileAsync(tsxPath, [runnerPath, 'read', profileDir], {
      cwd: packageRoot,
      timeout: 60_000,
    });

    const result = JSON.parse(stdout.trim()) as {
      localStorage: string | null;
      cookie: string | null;
    };
    expect(result.localStorage).toBe('persisted-value-123');
    expect(result.cookie).toBe('persisted-cookie-123');
  }, 120_000);

  it('Service-Neustart mit gleichem SESSION_DIRECTORY erkennt die Session weiterhin', async () => {
    const sessionDir = makeTempDir('browseric-session-');

    // --- Instanz 1: Session anlegen (erfundene Cookies, Login-Fixture) ---
    const first = await createTestApp({ SESSION_DIRECTORY: sessionDir });
    try {
      const start = await api(first.baseUrl, 'POST', '/auth/start', {
        url: `${first.baseUrl}/fixtures/authenticated.html`,
      });
      expect(start.status).toBe(200);

      const page = first.ctx.manager.getPage();
      if (!page) throw new Error('keine aktive Seite');
      await page.context().addCookies([
        {
          name: 'sessionid',
          value: 'restart-fixture-session',
          domain: '.instagram.com',
          path: '/',
          expires: Math.round(Date.now() / 1000) + 30 * 24 * 3600,
        },
        {
          name: 'csrftoken',
          value: 'restart-fixture-csrf',
          domain: '.instagram.com',
          path: '/',
          expires: Math.round(Date.now() / 1000) + 30 * 24 * 3600,
        },
      ]);
      // Browser sauber schließen -> Profil wird geschrieben.
      await api(first.baseUrl, 'POST', '/auth/finish');
    } finally {
      await first.close();
    }

    // --- Instanz 2: Neuer Prozess-Kontext, gleiches Profil ---
    const second = await createTestApp({ SESSION_DIRECTORY: sessionDir });
    try {
      const verify = await api(second.baseUrl, 'POST', '/auth/verify', {
        probeUrl: `${second.baseUrl}/fixtures/authenticated.html`,
      });
      expect(verify.status).toBe(200);
      expect(verify.json.status).toBe('authenticated');
      expect(verify.json.temporaryContextUsed).toBe(true);
      expect(verify.json.browserRunning).toBe(false);

      const detection = verify.json.detection as Record<string, unknown>;
      const indicators = detection.indicators as Record<string, boolean>;
      expect(indicators.sessionCookiesPresent).toBe(true);
    } finally {
      await second.close();
    }
  }, 120_000);
});
