/**
 * DEV-Sonde 5: News-Inbox-JSON im Seitenkontext laden und vollständig
 * nach .debug/news-inbox.json speichern (read-only, ohne inbox_seen).
 *
 *   npx tsx scripts/probe-notifications5.ts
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

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 900 },
});

try {
  const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
  await page.goto('https://www.instagram.com/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET');
    process.exit(1);
  }

  const result = await page.evaluate(
    `fetch('/api/v1/news/inbox/?exact_count=true&fetch_before=50&fetch_followed=true&fetch_location=true&fetch_postal=true', {
        credentials: 'same-origin',
        headers: { 'X-IG-App-ID': '936619743392459', 'X-Requested-With': 'XMLHttpRequest' },
      }).then(async r => ({ status: r.status, body: await r.text() }))
         .catch(e => ({ status: 0, body: String(e) }))`,
  );

  console.log('Status:', result.status, '| Bytes:', result.body.length);
  const file = path.join(outDir, 'news-inbox.json');
  fs.writeFileSync(file, result.body);
  console.log('Gespeichert:', file);
} finally {
  await context.close();
}
