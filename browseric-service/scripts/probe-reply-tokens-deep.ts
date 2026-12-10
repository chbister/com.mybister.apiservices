/**
 * DEV-Sonde 10: Wo liegen fb_dtsg/lsd/jazoest zur Laufzeit? (READ-ONLY)
 *
 *   npx tsx scripts/probe-reply-tokens.ts --deep
 *
 * Sucht: breite Substring-Suche im rohen HTML, Window-Keys, sowie zwei
 * alte Token-Endpoints (GET, nur lesend).
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;
const deep = process.argv.includes('--deep');

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 1000 },
  serviceWorkers: 'block',
});

const maskCtx = (s: string): string =>
  s.replace(/[A-Za-z0-9+/=_-]{12,}/g, (m) => `${m.slice(0, 4)}…(${m.length})`);

try {
  const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
  await page.goto('https://www.instagram.com/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET');
    process.exit(1);
  }

  console.log('=== 1) breite Substring-Suche im rohen HTML ===');
  const hits = (await page.evaluate(`(() => {
    const html = document.documentElement.outerHTML;
    const out = {};
    for (const needle of ['fb_dtsg', 'lsd', 'jazoest', 'csrf']) {
      const idxs = [];
      let i = html.toLowerCase().indexOf(needle.toLowerCase());
      while (i !== -1 && idxs.length < 3) { idxs.push(i); i = html.toLowerCase().indexOf(needle.toLowerCase(), i + 1); }
      out[needle] = idxs.map(ix => html.slice(Math.max(0, ix - 60), ix + 80).replace(/\\s+/g, ' '));
    }
    return out;
  })()`)) as Record<string, string[]>;
  for (const [k, v] of Object.entries(hits)) {
    console.log(`  "${k}": ${v.length} Treffer`);
    for (const c of v) console.log(`     …${maskCtx(c)}…`);
  }

  console.log('\n=== 2) Window-Keys ===');
  const keys = (await page.evaluate(`Object.keys(window).filter(k => /dtsg|lsd|relay|comet|shared|initial|config|csrf/i.test(k)).slice(0, 40)`)) as string[];
  console.log(' ', keys.join(', ') || '(keine)');

  if (deep) {
    console.log('\n=== 3) alte Token-Endpoints (GET, nur lesend) ===');
    for (const url of ['/data/shared_data/', '/api/v1/web/accounts/get_web_config/', '/api/v1/web/accounts/get_meta_verification_info/']) {
      const res = (await page.evaluate(`fetch(${JSON.stringify(url)}, { credentials: 'same-origin', headers: { 'X-IG-App-ID': '936619743392459', 'X-Requested-With': 'XMLHttpRequest' } }).then(async r => ({ s: r.status, ct: r.headers.get('content-type') || '', b: (await r.text()).slice(0, 400) })).catch(e => ({ s: 0, ct: '', b: String(e) }))`)) as { s: number; ct: string; b: string };
      console.log(`  ${url} → ${res.s} ${res.ct}`);
      if (res.s === 200 && res.ct.includes('json')) console.log(`     ${maskCtx(res.b)}`);
    }
  }
} finally {
  await context.close();
}
