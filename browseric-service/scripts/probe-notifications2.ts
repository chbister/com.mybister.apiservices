/**
 * DEV-Sonde 2: Read/Unread-Verhalten des Notifications-Panels zeitgenau.
 *
 *   npx tsx scripts/probe-notifications2.ts
 *
 * Prüft:
 *   1. Nav-Links/SVGs + Badge-Text (ungelesene Zahl) VOR dem Öffnen
 *   2. Rows 300ms NACH dem Öffnen (ggf. vor Markierung als gelesen)
 *   3. Rows 4s nach dem Öffnen (nach Markierung)
 *   4. Badge NACH dem Öffnen -> markiert IG alles als gelesen?
 *
 * Nur mit gestopptem Browser der Laufzeit-Instanz ausführen.
 * evaluate-Direktiven bewusst als Strings (tsx keepNames-Pitfall).
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 900 },
});

const SNAP = `(() => {
  const panel = document.querySelector('[role="dialog"]') || document.body;
  const rows = [];
  const containers = Array.from(panel.querySelectorAll('[data-pressable-container="true"]'));
  for (const c of containers) {
    const t = (c.innerText || '').trim();
    if (!/commented/i.test(t)) continue;
    const thumb = c.querySelector('a[aria-label="Media thumbnail"], a[href*="/p/"]');
    rows.push({
      text: t.replace(/\\n+/g, ' | ').slice(0, 200),
      containerCls: String(c.className),
      interactiveId: c.getAttribute('data-interactive-id'),
      html: c.outerHTML.slice(0, 1200),
    });
    if (rows.length >= 4) break;
  }
  return { count: containers.length, rows };
})()`;

const NAV = `(() => {
  const out = [];
  const links = Array.from(document.querySelectorAll('a'));
  for (const a of links) {
    const svg = a.querySelector('svg');
    const label = svg ? (svg.getAttribute('aria-label') || '') : '';
    const aria = a.getAttribute('aria-label') || '';
    const text = (a.innerText || '').trim().replace(/\\n+/g, '|');
    if (/notif|activit|heart|news/i.test(label + ' ' + aria + ' ' + a.getAttribute('href'))) {
      out.push({ href: a.getAttribute('href'), svgLabel: label, aria, text, cls: String(a.className).slice(0, 80) });
    }
  }
  const badges = Array.from(document.querySelectorAll('header span, nav span'))
    .map(s => (s.textContent || '').trim())
    .filter(t => /^\\d{1,4}$/.test(t));
  return { links: out, numericSpans: badges };
})()`;

try {
  const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
  await page.goto('https://www.instagram.com/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET');
    process.exit(1);
  }

  console.log('NAV vor Öffnen:', JSON.stringify(await page.evaluate(NAV), null, 2));

  // Panel öffnen
  const opened = await page.evaluate(
    `(() => {
      const svg = document.querySelector('svg[aria-label="Heart"], svg[aria-label="Notifications"]');
      if (svg) { const t = svg.closest('a') || svg.parentElement; if (t) { t.click(); return 'svg:' + (svg.getAttribute('aria-label')); } }
      const a = Array.from(document.querySelectorAll('a'))
        .find(x => /accounts\\/activity|\\/notifications/.test(x.getAttribute('href') || ''));
      if (a) { a.click(); return 'link:' + a.getAttribute('href'); }
      return 'not-found';
    })()`,
  );
  console.log('Öffnen:', opened);

  await page.waitForTimeout(300);
  const early = await page.evaluate(SNAP);
  console.log('SNAP @300ms:', JSON.stringify(early, null, 2));

  await page.waitForTimeout(4000);
  const late = await page.evaluate(SNAP);
  console.log('SNAP @4.3s:', JSON.stringify(late, null, 2));

  console.log('NAV nach Öffnen:', JSON.stringify(await page.evaluate(NAV), null, 2));

  // Vergleich: unterscheiden sich Container-Klassen early vs. late?
  const diff = early.rows.map((r, i) => ({
    text: r.text.slice(0, 60),
    earlyCls: r.containerCls === late.rows[i]?.containerCls ? 'gleich' : 'UNTERSCHIED',
    earlyInteractive: r.interactiveId,
    lateInteractive: late.rows[i]?.interactiveId ?? null,
  }));
  console.log('VERGLEICH early/late:', JSON.stringify(diff, null, 2));
} finally {
  await context.close();
}
