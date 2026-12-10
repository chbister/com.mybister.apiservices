/**
 * DEV-Sonde 4: Gesamten JSON-Traffic ab Seitenladen mitschreiben, um den
 * eigentlichen Daten-Endpunkt des Notifications-Inbox zu finden
 * (inkl. Request-Header zur späteren Reproduktion per fetch im Seitenkontext).
 *
 *   npx tsx scripts/probe-notifications4.ts
 *
 * Nur mit gestopptem Browser der Laufzeit-Instanz ausführen.
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const packageRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const outDir = path.join(packageRoot, '.debug');
fs.mkdirSync(outDir, { recursive: true });
const profileDir = path.join(packageRoot, 'data', 'sessions', 'default');

const lines: string[] = [];
let fileNo = 0;

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 900 },
});
const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());

const interesting = (url: string): boolean =>
  /instagram\.com\/(api|graphql)\//.test(url) || /\/news\//.test(url);

page.on('request', (req) => {
  if (!interesting(req.url())) return;
  const h = req.headers();
  lines.push(
    `REQ ${req.method()} ${req.url().slice(0, 220)} | x-ig-app-id=${h['x-ig-app-id'] ?? '-'} x-csrftoken=${h['x-csrftoken'] ? 'vorhanden' : '-'} x-asbd-id=${h['x-asbd-id'] ?? '-'}`,
  );
});

page.on('response', (res) => {
  if (!interesting(res.url())) return;
  const ct = res.headers()['content-type'] ?? '';
  if (!ct.includes('json')) return;
  void (async () => {
    try {
      const body = await res.text();
      fileNo += 1;
      const safe = res.url().replace(/[^a-z0-9]+/gi, '_').slice(0, 110);
      const file = path.join(outDir, `load-${String(fileNo).padStart(2, '0')}-${safe}.json`);
      fs.writeFileSync(file, body);
      lines.push(`RES [${res.status()}] ${res.url().slice(0, 220)} -> ${path.basename(file)} (${body.length} b)`);
    } catch (err) {
      lines.push(`RES-FEHLER ${res.url().slice(0, 160)}: ${String(err)}`);
    }
  })();
});

try {
  await page.goto('https://www.instagram.com/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 20_000 }).catch(() => undefined);
  await page.waitForTimeout(4000);

  // Kandidat probe: Inbox direkt im Seitenkontext abfragen (OHNE inbox_seen!)
  const trial = await page.evaluate(
    `fetch('/api/v1/news/inbox/?exact_count=true&fetch_before=20&fetch_followed=true&fetch_location=true&fetch_postal=true', {
        credentials: 'same-origin',
        headers: { 'X-IG-App-ID': '936619743392459', 'X-Requested-With': 'XMLHttpRequest' },
      }).then(async r => {
        const t = await r.text();
        return { status: r.status, ct: r.headers.get('content-type'), body: t.slice(0, 600) };
      }).catch(e => ({ error: String(e) }))`,
  );
  console.log('TRIAL /api/v1/news/inbox/:', JSON.stringify(trial, null, 2));

  console.log('\n=== TRAFFIC ===');
  for (const l of lines) console.log(l);
} finally {
  await context.close();
}
