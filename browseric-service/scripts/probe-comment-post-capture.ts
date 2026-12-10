/**
 * DEV-Sonde 8: Echten Kommentar-Request der Instagram-Web-UI beobachten,
 * OHNE dass er ankommt (route-Abbruch -> es wird NICHTS gepostet).
 *
 *   npx tsx scripts/probe-comment-post-capture.ts [shortcode]
 *
 * Ablauf:
 *   1. Beitrags-Seite oeffnen (shortcode aus .debug/news-inbox.json,
 *      falls keiner uebergeben wurde).
 *   2. Alle geladenen JS-Resources nach /api/v1/…comment…-Pfaden scannen.
 *   3. Kommentar-Textarea fuellen und absenden -> jeder POST, der nach
 *      comment oder graphql klingt, wird ABGEFANGEN UND ABGEBROCHEN.
 *      Service Workers sind blockiert, damit nichts dran vorbeigeht.
 *      Ergebnis: Methode, URL, Header-Namen, Body (ohne Tokens).
 *
 * NUR mit gestopptem Browser der Laufzeit-Instanz ausfuehren.
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;
const inboxPath = path.join(path.dirname(new URL('.', import.meta.url).pathname), '.debug', 'news-inbox.json');

function resolveTarget(shortcodeArg?: string): { url: string; shortcode: string } {
  if (shortcodeArg) return { url: `https://www.instagram.com/p/${shortcodeArg}/`, shortcode: shortcodeArg };
  const d = JSON.parse(fs.readFileSync(inboxPath, 'utf8')) as Record<string, unknown>;
  const stories = [
    ...(d.new_stories as Array<Record<string, unknown>>),
    ...(d.priority_stories as Array<Record<string, unknown>> ?? []),
    ...(d.old_stories as Array<Record<string, unknown>>),
  ];
  for (const s of stories) {
    if (s.story_type !== 12 && s.story_type !== 109) continue;
    const a = (s.args ?? {}) as Record<string, unknown>;
    const media = Array.isArray(a.media) ? (a.media as Array<Record<string, unknown>>)[0] : undefined;
    const sc = media ? String(media.shortcode ?? '') : '';
    if (!sc) continue;
    const dest = String(a.media_destination ?? '');
    const kind = dest.startsWith('clips_home') ? 'reel' : 'p';
    return { url: `https://www.instagram.com/${kind}/${sc}/`, shortcode: sc };
  }
  throw new Error('kein Kommentar-Media in .debug/news-inbox.json gefunden');
}

const arg = process.argv[2];
const doReply = process.argv.includes('--reply');
const target = resolveTarget(doReply ? undefined : arg);
console.log(`Ziel: ${target.url} ${doReply ? '(REPLY-Modus)' : ''}`);

const SCAN_RESOURCES = `(() => {
  const urls = performance.getEntriesByType('resource').map(e => e.name).filter(u => u.endsWith('.js') || u.includes('.js?'));
  return [...new Set(urls)].slice(0, 120);
})()`;

const SCAN_CODE = `(async () => {
  const urls = ${'PLACEHOLDER_URLS'};
  const re1 = /["'\\x60](\\/api\\/v1\\/[^"'\\x60\\s]*comment[^"'\\x60\\s]*)["'\\x60]/gi;
  const re2 = /["'\\x60]([a-z0-9_.$}{\\/-]*comments?[a-z0-9_.$}{\\/-]*)["'\\x60]/gi;
  const found = new Set();
  const samples = [];
  for (const u of urls) {
    let t = '';
    try { t = await fetch(u, { credentials: 'same-origin' }).then(r => r.text()); } catch { continue; }
    for (const re of [re1, re2]) {
      re.lastIndex = 0;
      let m;
      while ((m = re.exec(t)) !== null) {
        const p = m[1];
        if (p.length < 4 || p.length > 120) continue;
        if (!found.has(p)) {
          found.add(p);
          if (samples.length < 30) samples.push({ bundle: u.split('/').pop().split('?')[0].slice(0, 44), p, near: t.slice(Math.max(0, m.index - 70), m.index + 110).replace(/\\s+/g, ' ') });
        }
      }
    }
  }
  return { scanned: urls.length, paths: [...found], samples };
})()`;

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 1000 },
  serviceWorkers: 'block', // alles laeuft ueber den Netzwerk-Stack -> abfangbar
});

const captured: Array<{ method: string; url: string; headerNames: string[]; postData: string | null }> = [];

try {
  const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());

  await page.goto(target.url, { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET');
    process.exit(1);
  }

  // Erst JETZT abfangen (nach dem Laden): Jeder POST nach comment oder
  // graphql wird abgefangen + abgebrochen -> es wird NICHTS gepostet.
  await page.route(
    (url) => url.pathname.includes('comment') || url.pathname.includes('graphql'),
    async (route) => {
      const req = route.request();
      if (req.method() === 'POST') {
        const headers = req.headers();
        captured.push({
          method: req.method(),
          url: req.url(),
          headerNames: Object.keys(headers).map((h) => h.toLowerCase()),
          postData: req.postData(),
        });
        const friendly = headers['x-fb-friendly-name'] ?? '(keiner)';
        const body = req.postData() ?? '';
        console.log(`\n[ABGEFANGEN] ${req.method()} ${req.url()}`);
        console.log(`  x-fb-friendly-name: ${friendly}`);
        console.log(`  x-csrftoken vorhanden: ${'x-csrftoken' in headers}`);
        console.log(`  Body-Laenge: ${body.length}`);
        // Nur nicht-sensible Felder anzeigen (kein csrftoken/lsd-Wert).
        const params = new URLSearchParams(body);
        for (const key of ['doc_id', 'doc_id2', 'fb_api_req_friendly_name', 'variables', 'server_payloads', 'query_hash', 'surface']) {
          const v = params.get(key);
          if (v !== null) console.log(`  ${key} = ${v.slice(0, 600)}`);
        }
        fs.mkdirSync(path.join(path.dirname(inboxPath)), { recursive: true });
        const safeName = String(friendly).replace(/[^a-z0-9_-]+/gi, '_');
        const outFile = path.join(path.dirname(inboxPath), `comment-capture-${safeName}.txt`);
        fs.writeFileSync(outFile, body, 'utf8');
        console.log(`  vollstaendiger Body -> ${outFile}`);
      }
      await route.abort('failed');
    },
  );

  // --- 1) geladene Bundles nach Kommentar-Pfaden scannen ---
  const urls = (await page.evaluate(SCAN_RESOURCES)) as string[];
  const scan = (await page.evaluate(SCAN_CODE.replace('PLACEHOLDER_URLS', JSON.stringify(urls)))) as {
    scanned: number;
    paths: string[];
    samples: Array<{ bundle: string; p: string; near: string }>;
  };
  console.log(`\n=== Bundles: ${scan.scanned} gescannt ===`);
  console.log('Pfade mit "comment":', scan.paths.length ? scan.paths.join('\n  ') : '(keine)');
  for (const s of scan.samples.slice(0, 12)) {
    console.log(`  [${s.bundle}] ${s.p}\n      ${s.near}`);
  }

  // --- 2) echten Request der UI beobachten (und abbrechen) ---
  if (doReply) {
    console.log('\n=== REPLY-Modus: "Reply" unter Kommentar klicken (wird ABGEBROCHEN) ===');
    try {
      const replyBtn = page
        .getByRole('button', { name: /^reply$/i })
        .or(page.getByRole('link', { name: /^reply$/i }))
        .first();
      await replyBtn.waitFor({ state: 'visible', timeout: 15_000 });
      await replyBtn.click();
      console.log('  "Reply" geklickt.');
      await page.waitForTimeout(1000);

      const input = page.locator('textarea[aria-label*="comment" i], textarea[placeholder*="comment" i], div[contenteditable="true"][role="textbox"]').last();
      await input.waitFor({ state: 'visible', timeout: 10_000 });
      await input.click();
      await input.fill('Reply-Endpoint-Test – wird abgebrochen');
      console.log('  Text im Reply-Feld eingetippt.');

      const postBtn = page.getByRole('button', { name: /^post$/i }).last();
      if (await postBtn.isVisible().catch(() => false)) {
        await postBtn.click({ timeout: 5_000 }).catch((e) => console.log('  Post-Klick:', String(e).slice(0, 120)));
      } else {
        await input.press('Enter', { timeout: 5_000 }).catch((e) => console.log('  Enter:', String(e).slice(0, 120)));
      }
      await page.waitForTimeout(6000);
    } catch (e) {
      console.log('  Reply-UI nicht erreichbar:', String(e).slice(0, 200));
    }
  } else {
    console.log('\n=== Kommentar-UI: fuellen + absenden (wird ABGEBROCHEN) ===');
    const input = page
      .locator('textarea[aria-label*="comment" i], textarea[placeholder*="comment" i], div[contenteditable="true"][role="textbox"]')
      .first();
    try {
      await input.waitFor({ state: 'visible', timeout: 15_000 });
      await input.click();
      await input.fill('Endpoint-Test – wird abgebrochen');
      console.log('  Text eingetippt.');

      // Post-Button Klick ODER Enter – beides wird abgefangen.
      const postBtn = page.getByRole('button', { name: /^post$/i }).first();
      if (await postBtn.isVisible().catch(() => false)) {
        console.log('  Klicke "Post"…');
        await postBtn.click({ timeout: 5_000 }).catch((e) => console.log('  Post-Klick:', String(e).slice(0, 120)));
      } else {
        console.log('  Sende per Enter…');
        await input.press('Enter', { timeout: 5_000 }).catch((e) => console.log('  Enter:', String(e).slice(0, 120)));
      }

      await page.waitForTimeout(6000);
    } catch (e) {
      console.log('  UI nicht erreichbar:', String(e).slice(0, 200));
    }
  }

  console.log(`\n=== Ergebnis: ${captured.length} POST(s) abgefangen ===`);
  if (captured.length === 0) {
    console.log('(kein comment/graphql-POST beobachtet – evtl. andere UI-Variante)');
  }
} finally {
  await context.close();
}
