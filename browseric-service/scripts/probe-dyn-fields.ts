/**
 * DEV-Sonde 13: __dyn/__csr/__hs-…-Felder im rohen HTML suchen.
 * (READ-ONLY) NUR mit gestopptem Browser der Laufzeit-Instanz ausfuehren.
 *
 *   npx tsx scripts/probe-dyn-fields.ts
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;

const maskCtx = (s: string): string =>
  s.replace(/[A-Za-z0-9+/=_-]{10,}/g, (m) => `${m.slice(0, 4)}…(${m.length})`);

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 900 },
  serviceWorkers: 'block',
});

try {
  const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
  await page.goto('https://www.instagram.com/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET');
    process.exit(1);
  }

  const hits = (await page.evaluate(`(() => {
    const html = document.documentElement.outerHTML;
    const out = {};
    for (const needle of ['__dyn', '__csr', '__hsi', '"__hs"', '__ccg', '__crn', '__hsdp', '"av"', '"__user"', '"__s"', '__sjsp']) {
      const ix = html.indexOf(needle);
      out[needle] = ix === -1 ? null : html.slice(Math.max(0, ix - 70), ix + 110).replace(/\\s+/g, ' ');
    }
    out._html_len = String(html.length);
    return out;
  })()`)) as Record<string, string | null>;
  for (const [k, v] of Object.entries(hits)) {
    console.log(`  ${k.padEnd(12)} ${v === null ? '(nicht gefunden)' : `…${maskCtx(v)}…`}`);
  }
} finally {
  await context.close();
}
