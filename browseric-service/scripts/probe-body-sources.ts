/**
 * DEV-Sonde 12: Body-Felder eines echten GraphQL-POSTs Quelle-fuer-Quelle
 * im HTML/Window wiederfinden. (READ-ONLY – der beobachtete Request ist
 * eine Query und laeuft normal durch.)
 *
 *   npx tsx scripts/probe-body-sources.ts
 *
 * NUR mit gestopptem Browser der Laufzeit-Instanz ausfuehren.
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;

const mask = (v: string | null | undefined): string =>
  v ? `${v.slice(0, 4)}…(${v.length})` : '(nicht gefunden)';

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

  // Echten GraphQL-POST abfangen (nur auslesen, Request laeuft durch).
  let captured: Record<string, string> | null = null;
  await page.route('**/api/graphql', async (route) => {
    const req = route.request();
    if (req.method() === 'POST' && !captured) {
      captured = Object.fromEntries(new URLSearchParams(req.postData() ?? ''));
    }
    await route.continue();
  });

  // Kleine Query erzwingen, damit garantiert ein GraphQL-POST kommt:
  // Seite neu laden (Queries laufen beim Laden automatisch).
  await page.reload({ waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  await page.waitForTimeout(3000);

  if (!captured) {
    console.log('KEIN GraphQL-POST beobachtet');
    process.exit(1);
  }

  // Kandidaten-Quellen aus HTML/Window/Cookies.
  const sources = (await page.evaluate(`(() => {
    const html = document.documentElement.outerHTML;
    const out = {};
    const grab = (name, re) => { const m = html.match(re); out[name] = m ? m[1] : null; };
    grab('html_lsd_token', /\\["LSD",\\[\\],\\{"token":"([^"]+)"\\}/);
    grab('html_jazoest', /jazoest=(\\d+)/);
    grab('html_dyn', /"__dyn":"?([^",}]+)"?/);
    grab('html_csr', /"__csr":\\[([^\\]]+)\\]/);
    grab('html_hs', /"__hs":"?([^",}]+)"?/);
    grab('html_rev', /"__rev":(\\d+)/);
    grab('html_comet_req', /"__comet_req":(\\d+)/);
    grab('html_spin_r', /"__spin_r":(\\d+)/);
    grab('html_spin_t', /"__spin_t":(\\d+)/);
    grab('html_ccg', /"__ccg":"?([^",}]+)"?/);
    grab('html_user', /"__user":(\\d+)/);
    grab('html_av', /"av":(\\d{10,})/);
    grab('html_s', /"__s":"?([^",}]+)"?/);
    grab('html_hsi', /"__hsi":"?([^",}]+)"?/);
    out.window_fb_dtsg = typeof window.fb_dtsg === 'string' ? window.fb_dtsg : null;
    out.cookie_ds_user_id = (document.cookie.match(/(?:^|;\\s*)ds_user_id=([^;]+)/) || [])[1] || null;
    out.cookie_csrftoken = (document.cookie.match(/(?:^|;\\s*)csrftoken=([^;]+)/) || [])[1] || null;
    out.dpr = String(window.devicePixelRatio || '');
    return out;
  })()`)) as Record<string, string | null>;

  console.log('=== Echter Request vs. Quellen im HTML/Window ===');
  const interesting = [
    'fb_dtsg', 'lsd', 'jazoest', 'av', '__user', '__d', '__a', '__req', 'dpr',
    '__hs', '__rev', '__s', '__hsi', '__dyn', '__csr', '__ccg', '__comet_req',
    '__spin_r', '__spin_t', '__crn', '__hsdp', '__hblp', '__sjsp',
  ];
  for (const k of interesting) {
    const reqV = captured[k] ?? null;
    const matches = Object.entries(sources)
      .filter(([, v]) => v !== null && reqV !== null && v === reqV)
      .map(([name]) => name);
    console.log(
      `  ${k.padEnd(14)} req=${mask(reqV).padEnd(14)} ${matches.length ? `Quelle: ${matches.join(', ')}` : 'keine exakte Quelle'}`,
    );
  }
  console.log('\n=== Alle Quellen (maskiert) ===');
  for (const [k, v] of Object.entries(sources)) console.log(`  ${k.padEnd(20)} ${mask(v)}`);
} finally {
  await context.close();
}
