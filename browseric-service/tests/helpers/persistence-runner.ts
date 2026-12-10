/**
 * Prozess-Helper für den Persistenz-Test.
 *
 * Wird als eigener Node-Prozess ausgeführt (echter Prozessneustart):
 *   tsx persistence-runner.ts <write|read> <profilverzeichnis>
 *
 * - write: localStorage-Marker + Cookie anlegen, sauber beenden
 * - read:  Marker + Cookie aus dem Profil lesen und als JSON ausgeben
 *
 * Es werden ausschließlich erfundene Werte verwendet (keine Zugangsdaten).
 */
import { chromium } from 'playwright';

const [mode, profileDir] = process.argv.slice(2);

if ((mode !== 'write' && mode !== 'read') || !profileDir) {
  console.error('usage: persistence-runner.ts <write|read> <profileDir>');
  process.exit(2);
}

const HTML = '<!DOCTYPE html><html><body><h1>browseric-persist</h1></body></html>';

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 800, height: 600 },
});

await context.route('https://persist.test/**', (route) =>
  route.fulfill({ contentType: 'text/html; charset=utf-8', body: HTML }),
);

const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
await page.goto('https://persist.test/', { waitUntil: 'domcontentloaded' });

if (mode === 'write') {
  await page.evaluate(() => {
    localStorage.setItem('browseric_marker', 'persisted-value-123');
  });
  await context.addCookies([
    {
      name: 'browseric_test',
      value: 'persisted-cookie-123',
      domain: 'persist.test',
      path: '/',
      // Persistente Cookies (mit Ablaufdatum) überleben Prozessneustarts;
      // reine Session-Cookies schreibt Chromium nicht ins Profil.
      expires: Math.round(Date.now() / 1000) + 30 * 24 * 3600,
    },
  ]);
} else {
  const ls = await page.evaluate(() => localStorage.getItem('browseric_marker'));
  const cookies = await context.cookies('https://persist.test/');
  const cookie = cookies.find((c) => c.name === 'browseric_test');
  console.log(
    JSON.stringify({
      localStorage: ls,
      cookie: cookie ? cookie.value : null,
    }),
  );
}

await context.close();
