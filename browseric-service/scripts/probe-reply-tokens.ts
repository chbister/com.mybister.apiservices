/**
 * DEV-Sonde 9: Token-Quellen fuer den GraphQL-Reply-Request finden
 * (READ-ONLY – es wird nichts gesendet/geaendert).
 *
 *   npx tsx scripts/probe-reply-tokens.ts
 *
 * Ablauf:
 *   1. Instagram laden, im DOM/HTML nach fb_dtsg/lsd/csrf-Quellen suchen.
 *   2. Beitrags-Seite oeffnen und ECHTE GraphQL-POSTs der UI beobachten:
 *      Header-Namen + Body-Felder werden ausgedruckt (Tokens maskiert),
 *      die Requests laufen NORMAL durch (es sind nur Queries, keine
 *      Mutationen – die UI wird nicht bedient).
 *
 * NUR mit gestopptem Browser der Laufzeit-Instanz ausfuehren (Profil-Lock),
 * danach Server wieder starten.
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;
const inboxPath = path.join(path.dirname(new URL('.', import.meta.url).pathname), '.debug', 'news-inbox.json');

function resolvePostUrl(): string {
  if (!fs.existsSync(inboxPath)) return 'https://www.instagram.com/';
  const d = JSON.parse(fs.readFileSync(inboxPath, 'utf8')) as Record<string, unknown>;
  const stories = [
    ...(d.new_stories as Array<Record<string, unknown>>),
    ...((d.priority_stories as Array<Record<string, unknown>>) ?? []),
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
    return `https://www.instagram.com/${kind}/${sc}/`;
  }
  return 'https://www.instagram.com/';
}

const mask = (v: string | null | undefined): string =>
  v ? `${v.slice(0, 4)}…(${v.length})` : '(nicht gefunden)';

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 1000 },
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

  // --- 1) Token-Quellen im DOM / im HTML suchen (Werte maskiert) ---
  console.log('=== 1) Token-Quellen auf der Startseite ===');
  const dom = (await page.evaluate(`(() => {
    const html = document.documentElement.innerHTML;
    const out = {};
    const grab = (name, re) => { const m = html.match(re); out[name] = m ? m[1] : null; };
    grab('html_fb_dtsg_json', /"fb_dtsg":"([^"]+)"/);
    grab('html_lsd_json', /"lsd":"([^"]+)"/);
    grab('html_jazoest', /"jazoest":"?(\\d+)"?/);
    out.input_fb_dtsg = (document.querySelector('input[name="fb_dtsg"]') || {}).value || null;
    out.input_lsd = (document.querySelector('input[name="lsd"]') || {}).value || null;
    out.meta_csrf = (document.querySelector('meta[name="csrf-token"]') || {}).content || null;
    out.cookie_ds_user_id = (document.cookie.match(/(?:^|;\\s*)ds_user_id=([^;]+)/) || [])[1] || null;
    out.cookie_csrftoken = (document.cookie.match(/(?:^|;\\s*)csrftoken=([^;]+)/) || [])[1] || null;
    out.window_lsd = (window.__additionalDataLoadedData || {}).lsd || null;
    return out;
  })()`)) as Record<string, string | null>;
  for (const [k, v] of Object.entries(dom)) {
    console.log(`  ${k.padEnd(22)} ${mask(v)}`);
  }

  // --- 2) echte GraphQL-POSTs der UI beobachten (laufen normal durch) ---
  const postUrl = resolvePostUrl();
  console.log(`\n=== 2) GraphQL-Requests auf ${postUrl} beobachten ===`);

  await page.route('**/api/graphql', async (route) => {
    const req = route.request();
    if (req.method() !== 'POST') return route.continue();
    const headers = req.headers();
    const body = req.postData() ?? '';
    const params = new URLSearchParams(body);
    const friendly = headers['x-fb-friendly-name'] ?? '(keiner)';
    console.log(`\n[GRAPHQL-POST] ${friendly}`);
    const interesting = [
      'x-csrftoken', 'x-fb-friendly-name', 'x-ig-app-id', 'x-asbd-id',
      'x-fb-lsd', 'x-fb-entry-nonce', 'x-ig-max-touch-points', 'content-type',
    ];
    for (const h of interesting) {
      if (h in headers) console.log(`  header ${h} = ${h === 'x-csrftoken' || h === 'x-fb-lsd' ? mask(headers[h]) : headers[h]}`);
      else console.log(`  header ${h} = (fehlt)`);
    }
    console.log(`  body-Felder: ${[...params.keys()].join(', ')}`);
    for (const k of ['doc_id', 'fb_api_req_friendly_name', 'fb_api_caller_class', 'server_timestamps', 'variables']) {
      const v = params.get(k);
      if (v !== null) console.log(`  ${k} = ${v.slice(0, 300)}`);
    }
    for (const k of ['fb_dtsg', 'lsd', 'jazoest', 'av', '__user']) {
      if (params.has(k)) console.log(`  ${k} = ${mask(params.get(k))}`);
    }
    await route.continue();
  });

  await page.goto(postUrl, { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  await page.waitForTimeout(4000);

  console.log('\n=== 3) Token-Quellen auf der Beitrags-Seite ===');
  const dom2 = (await page.evaluate(`(() => {
    const html = document.documentElement.innerHTML;
    const out = {};
    const grab = (name, re) => { const m = html.match(re); out[name] = m ? m[1] : null; };
    grab('html_fb_dtsg_json', /"fb_dtsg":"([^"]+)"/);
    grab('html_lsd_json', /"lsd":"([^"]+)"/);
    grab('html_jazoest', /"jazoest":"?(\\d+)"?/);
    out.input_fb_dtsg = (document.querySelector('input[name="fb_dtsg"]') || {}).value || null;
    out.input_lsd = (document.querySelector('input[name="lsd"]') || {}).value || null;
    return out;
  })()`)) as Record<string, string | null>;
  for (const [k, v] of Object.entries(dom2)) {
    console.log(`  ${k.padEnd(22)} ${mask(v)}`);
  }
} finally {
  await context.close();
}
