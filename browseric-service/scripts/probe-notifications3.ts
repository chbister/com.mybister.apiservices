/**
 * DEV-Sonde 3: Intercept der Seiten-internen JSON-Aufrufe beim Öffnen des
 * Notifications-Panels (aktiviert durch den Nutzer für den read/unread-Fall).
 *
 *   npx tsx scripts/probe-notifications3.ts
 *
 * Schreibt alle JSON-Antworten von instagram.com/api/*, die NACH dem
 * Öffnen des Panels eintreffen, nach .debug/. Dazu: Struktur, seen-Flags,
 * story_type, timestamps.
 *
 * Nur mit gestopptem Browser der Laufzeit-Instanz ausführen.
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium, type Page } from 'playwright';

const packageRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const outDir = path.join(packageRoot, '.debug');
fs.mkdirSync(outDir, { recursive: true });
const profileDir = path.join(packageRoot, 'data', 'sessions', 'default');

const captured: string[] = [];
let recording = false;
let fileNo = 0;

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 900 },
});

const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());

async function onResponse(res: { url(): string; status(): number; headers(): Record<string, string>; text(): Promise<string> }): Promise<void> {
  if (!recording) return;
  const url = res.url();
  if (!url.includes('instagram.com/api/')) return;
  const ct = res.headers()['content-type'] ?? '';
  if (!ct.includes('json')) return;
  try {
    const body = await res.text();
    fileNo += 1;
    const safe = url.replace(/[^a-z0-9]+/gi, '_').slice(0, 110);
    const file = path.join(outDir, `api-${String(fileNo).padStart(2, '0')}-${safe}.json`);
    fs.writeFileSync(file, body);
    captured.push(`[${res.status()}] ${url} -> ${path.basename(file)} (${body.length} bytes)`);
  } catch (err) {
    captured.push(`FEHLER ${url}: ${String(err)}`);
  }
}
page.on('response', (r) => void onResponse(r));

try {
  await page.goto('https://www.instagram.com/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET');
    process.exit(1);
  }

  // Aufnahme NUR ab dem Panel-Öffnen (Feed-Polls davor sind uninteressant)
  recording = true;

  // --- Panel öffnen ---
  const opened = await page.evaluate(
    `(() => {
      const svg = document.querySelector('svg[aria-label="Notifications"], svg[aria-label="Heart"]');
      if (svg) { const t = svg.closest('a') || svg.parentElement; if (t) { t.click(); return 'svg'; } }
      return 'not-found';
    })()`,
  );
  console.log('Öffnen:', opened);
  await page.waitForTimeout(4000);

  // --- Comments-Filter klicken (löst evtl. eigenen Request aus) ---
  const marker = fileNo;
  const chip = page.getByText('Comments', { exact: true }).first();
  if (await chip.count()) {
    await chip.click({ timeout: 5000 }).catch((e) => console.log('Chip:', e.message));
    await page.waitForTimeout(3000);
    console.log('Comments-Filter geklickt');
  }

  // --- Weiter scrollen (lazy loading) ---
  for (let i = 0; i < 3; i += 1) {
    await page.mouse.wheel(0, 2000);
    await page.waitForTimeout(1200);
  }

  recording = false;
  await page.waitForTimeout(500);

  console.log(`\nERFASSTE API-AUFRUFE (ab Panel-Öffnen, ${fileNo} Dateien):`);
  for (const line of captured) console.log(' -', line);

  // Badge-/aria-Zustand
  const nav = await page.evaluate(
    `(() => {
      const out = [];
      for (const a of Array.from(document.querySelectorAll('a, svg'))) {
        const label = a.getAttribute('aria-label') || '';
        if (/notif/i.test(label)) out.push({ tag: a.tagName, label, href: a.getAttribute('href') });
      }
      return out;
    })()`,
  );
  console.log('NAV-Marker:', JSON.stringify(nav));
} finally {
  await context.close();
}
