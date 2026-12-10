/**
 * DEV-Sonde 11 (interne Kurzsonde): window.fb_dtsg / window.lsd auslesen.
 * READ-ONLY. NUR mit gestopptem Browser der Laufzeit-Instanz ausfuehren.
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;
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
  const out = (await page.evaluate(`(() => {
    const mask = v => typeof v === 'string' ? v.slice(0, 4) + '…(' + v.length + ')' : String(typeof v);
    const html = document.documentElement.outerHTML;
    const lsdHtml = (html.match(/\\["LSD",\\[\\],\\{"token":"([^"]+)"\\}/) || [])[1] || null;
    const dtsgHtml = (html.match(/"fb_dtsg":"([^"]+)"/) || [])[1] || null;
    const jazHtml = (html.match(/jazoest=(\\d+)/) || [])[1] || null;
    return {
      window_fb_dtsg: mask(window.fb_dtsg),
      window_lsd: mask(window.lsd),
      window_lsd_keys: window.lsd && typeof window.lsd === 'object' ? Object.keys(window.lsd).join(',') : String(window.lsd),
      window_lsd_token: mask((window.lsd && typeof window.lsd === 'object' ? (window.lsd.token ?? window.lsd.lsd ?? null) : null)),
      html_lsd_token: mask(lsdHtml),
      html_fb_dtsg: mask(dtsgHtml),
      html_jazoest: mask(jazHtml),
      sharedData: window._sharedData ? Object.keys(window._sharedData).slice(0, 12).join(',') : '(keiner)',
    };
  })()`)) as Record<string, string>;
  for (const [k, v] of Object.entries(out)) console.log(`  ${k.padEnd(20)} ${v}`);
} finally {
  await context.close();
}
