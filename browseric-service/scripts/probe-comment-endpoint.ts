/**
 * DEV-Sonde 7: Kommentar-POST-Endpunkt der Instagram-Web-API finden.
 *
 *   npx tsx scripts/probe-comment-endpoint.ts
 *
 * Ablauf (READ-ONLY gegenüber echten Inhalten; es kann KEIN Kommentar
 * entstehen):
 *   1. Kandidaten-Endpunkte per POST mit LEEREM Body anfragen.
 *      Ohne media_id/comment_text schlaegt ein existierender Endpunkt mit
 *      400/403/415 fehl – ein 404 bedeutet: Pfad existiert nicht.
 *   2. Die geladenen Instagram-JS-Bundles nach /api/v1/…comment…-Strings
 *      durchsuchen (nur fetch + Regex, keine Ausfuehrung).
 *
 * NUR mit gestopptem Browser der Laufzeit-Instanz ausfuehren
 * (Profil-Lock), danach Server wieder starten.
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;

const CSRF = `((document.cookie.match(/(?:^|;\\\\s*)csrftoken=([^;]+)/) || [])[1]) || ''`;

const headersExpr = `{
  'X-IG-App-ID': '936619743392459',
  'X-Requested-With': 'XMLHttpRequest',
  'X-CSRFToken': ${CSRF},
  'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
}`;

// Kandidaten: leerer Body -> ein existierender Pfad antwortet mit
// Validierungsfehler (400/403/415), nicht mit 404.
const CANDIDATES = [
  '/api/v1/comments/', // bisher genutzt (wartend auf Bestaetigung 404)
  '/api/v1/comments',
  '/api/v1/media/123/comments/',
  '/api/v1/media/123/comments',
  '/api/v1/comments/create/',
  '/api/v1/comments/create',
  '/api/v1/media/123/comments/create/',
  '/api/v1/post/123/comments/',
  '/api/v1/conversations/123/comments/',
];

const PROBE = `(async () => {
  const paths = ${JSON.stringify(CANDIDATES)};
  const headers = ${headersExpr};
  const out = [];
  for (const p of paths) {
    try {
      const r = await fetch(p, { method: 'POST', credentials: 'same-origin', headers, body: '' });
      const body = await r.text();
      out.push({ path: p, status: r.status, contentType: r.headers.get('content-type') || '', body: body.slice(0, 220) });
    } catch (e) {
      out.push({ path: p, status: 0, contentType: '', body: String(e) });
    }
  }
  return out;
})()`;

// Bundles nach Kommentar-Routen durchsuchen (nur fetch + Regex).
const BUNDLE_SCAN = `fetch('https://www.instagram.com/', { credentials: 'same-origin' })
  .then(r => r.text())
  .then(html => {
    const srcs = [...new Set([...html.matchAll(/(?:src|href)="(https:\\/\\/[^"]+\\.js[^"]*|\\/[^"]+\\.js[^"]*)"/g)].map(m => m[1]))].slice(0, 40);
    return Promise.all(srcs.map(s => fetch(s, { credentials: 'same-origin' })
      .then(r => r.text())
      .then(t => ({ s, t }))
      .catch(() => ({ s, t: '' }))));
  })
  .then(bundles => {
    const re = /["'\\x60](\\/api\\/v1\\/[a-z0-9_$}.\\/-]*comment[a-z0-9_$}.\\/-]*)["'\\x60]/gi;
    const found = new Set();
    const samples = [];
    for (const b of bundles) {
      let m;
      while ((m = re.exec(b.t)) !== null) {
        found.add(m[1]);
        if (samples.length < 10) samples.push({ bundle: b.s.split('/').pop().slice(0, 40), near: b.t.slice(Math.max(0, m.index - 80), m.index + 120).replace(/\\s+/g, ' ') });
      }
    }
    return { bundlesScanned: bundles.length, paths: [...found], samples };
  })
  .catch(e => ({ error: String(e) }))`;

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

  console.log('=== 1) POST-Probieren (leerer Body, kein Kommentar moeglich) ===');
  const results = (await page.evaluate(PROBE)) as Array<{
    path: string;
    status: number;
    contentType: string;
    body: string;
  }>;
  for (const r of results) {
    const verdict = r.status === 404 ? 'NICHT-VORHANDEN' : r.status === 0 ? 'FEHLER' : 'EXISTIERT (o. andere Antwort)';
    console.log(`  ${String(r.status).padEnd(4)} ${r.path.padEnd(38)} ${verdict}`);
    if (r.status !== 404) {
      console.log(`       ct=${r.contentType} body=${r.body.replace(/\s+/g, ' ').slice(0, 180)}`);
    }
  }

  console.log('\n=== 2) Kommentar-Routen in den JS-Bundles ===');
  const scan = (await page.evaluate(BUNDLE_SCAN)) as {
    bundlesScanned?: number;
    paths?: string[];
    samples?: Array<{ bundle: string; near: string }>;
    error?: string;
  };
  if (scan.error) {
    console.log('  FEHLER:', scan.error);
  } else {
    console.log(`  Bundles gescannt: ${scan.bundlesScanned}`);
    console.log('  gefundene Pfade:', scan.paths?.length ? scan.paths.join('\n    ') : '(keine)');
    for (const s of scan.samples ?? []) {
      console.log(`  --- ${s.bundle}: ${s.near}`);
    }
  }
} finally {
  await context.close();
}
