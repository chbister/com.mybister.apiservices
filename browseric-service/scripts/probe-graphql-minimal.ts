/**
 * DEV-Sonde 14: Welche Body-Felder verlangt der Kommentar-Mutation-Endpunkt?
 * (SICHERER Test – media_id "0" existiert nicht, es entsteht KEIN Kommentar.)
 *
 *   npx tsx scripts/probe-graphql-minimal.ts
 *
 * Ablauf (im angemeldeten Seitenkontext):
 *   1. MINIMALER Body: doc_id + friendly_name + variables (+ Tokens).
 *   2. Falls abgelehnt: Variante mit vollstaendigem __dyn/__csr-Satz,
 *      der per fetch-Hook aus einem echten natuerlichen Request entnommen
 *      wird (Seite neu laden -> Queries laufen -> erster Request abgefangen).
 *
 * NUR mit gestopptem Browser der Laufzeit-Instanz ausfuehren.
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;

const DOC_ID = '29086430320952860';
const FRIENDLY = 'PolarisPostCommentInputRevampedMutation';
const APP_ID = '936619743392459';

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 900 },
  serviceWorkers: 'block',
});

/** Baut einen GraphQL-Body; `extra` sind optionale Zusatzfelder. */
const buildBody = (extra: Record<string, string>, mediaId: string) =>
  Object.entries({
    ...extra,
    fb_api_caller_class: 'RelayModern',
    fb_api_req_friendly_name: FRIENDLY,
    server_timestamps: 'true',
    variables: JSON.stringify({
      data: { comment_text: 'Sondentest – wird nie angezeigt', media_id: mediaId, replied_to_comment_id: 0 },
      root_connections: [],
    }),
    doc_id: DOC_ID,
  })
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`)
    .join('&');

try {
  const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
  await page.goto('https://www.instagram.com/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET');
    process.exit(1);
  }

  // Tokens aus den belegten Quellen.
  const tokens = (await page.evaluate(`(() => {
    const html = document.documentElement.outerHTML;
    const csrf = (document.cookie.match(/(?:^|;\\s*)csrftoken=([^;]+)/) || [])[1] || '';
    return {
      fb_dtsg: typeof window.fb_dtsg === 'string' ? window.fb_dtsg : '',
      lsd: (html.match(/\\["LSD",\\[\\],\\{"token":"([^"]+)"\\}/) || [])[1] || '',
      jazoest: (html.match(/jazoest=(\\d+)/) || [])[1] || '',
      csrf,
    };
  })()`)) as { fb_dtsg: string; lsd: string; jazoest: string; csrf: string };
  console.log(`Tokens: fb_dtsg=${tokens.fb_dtsg ? 'ja' : 'NEIN'} lsd=${tokens.lsd ? 'ja' : 'NEIN'} jazoest=${tokens.jazoest} csrf=${tokens.csrf ? 'ja' : 'NEIN'}`);

  const send = (label: string, body: string) =>
    page.evaluate(
      `fetch('/api/graphql', {
        method: 'POST',
        credentials: 'same-origin',
        headers: {
          'X-CSRFToken': ${JSON.stringify(tokens.csrf)},
          'X-IG-App-ID': '${APP_ID}',
          'X-FB-Friendly-Name': '${FRIENDLY}',
          'X-Asbd-Id': '359341',
          'X-FB-LSD': ${JSON.stringify(tokens.lsd)},
          'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
        },
        body: ${JSON.stringify(body)},
      }).then(async r => ({ status: r.status, ct: r.headers.get('content-type') || '', body: (await r.text()).slice(0, 700) }))`,
    ) as Promise<{ status: number; ct: string; body: string }>;

  // --- 1) MINIMAL: nur Tokens + Pflichtfelder ---
  const minimal = buildBody(
    { fb_dtsg: tokens.fb_dtsg, lsd: tokens.lsd, jazoest: tokens.jazoest },
    '0',
  );
  console.log(`\n=== 1) MINIMAL (${minimal.length} Bytes) ===`);
  const r1 = await send('minimal', minimal);
  console.log(`  ${r1.status} ${r1.ct}`);
  console.log(`  ${r1.body.replace(/\s+/g, ' ').slice(0, 600)}`);

  // --- 2) Falls abgelehnt: mit __dyn/__csr-Satz aus echtem Request ---
  if (r1.status !== 200 || !r1.ct.includes('json') || /error|invalid|missing/i.test(r1.body)) {
    console.log('\n=== 2) Mit vollstaendigem Parameter-Satz (aus echtem Request) ===');
    // fetch-Hook installieren, Seite neu laden, ersten GraphQL-POST abfangen.
    const captured = await page.evaluate(`(async () => {
      const orig = window.fetch;
      window.fetch = function (...args) {
        const url = typeof args[0] === 'string' ? args[0] : (args[0] && args[0].url) || '';
        const init = args[1] || {};
        if (url.includes('/api/graphql') && init.method === 'POST' && init.body) {
          window.__capturedGqlBody = String(init.body);
        }
        return orig.apply(this, args);
      };
      return true;
    })()`);
    void captured;
    await page.reload({ waitUntil: 'domcontentloaded', timeout: 60_000 });
    await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
    await page.waitForTimeout(3000);

    const tpl = (await page.evaluate(`window.__capturedGqlBody || ''`)) as string;
    if (!tpl) {
      console.log('  kein natuerlicher GraphQL-POST beobachtet – Abbruch');
    } else {
      const tplParams = new URLSearchParams(tpl);
      const extra: Record<string, string> = {};
      for (const [k, v] of tplParams) {
        if (['doc_id', 'fb_api_req_friendly_name', 'variables', 'server_timestamps', 'fb_api_caller_class'].includes(k)) continue;
        extra[k] = v;
      }
      console.log(`  Template-Felder: ${Object.keys(extra).join(', ')}`);
      const r2 = await send('full', buildBody(extra, '0'));
      console.log(`  ${r2.status} ${r2.ct}`);
      console.log(`  ${r2.body.replace(/\s+/g, ' ').slice(0, 600)}`);
    }
  }
} finally {
  await context.close();
}
