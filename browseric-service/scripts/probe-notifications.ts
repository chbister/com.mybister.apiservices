/**
 * DEV-Sonde: Struktur des Instagram-Notifications-Panels auslesen.
 *
 * Zweck: Selectoren und Read/Unread-Marker für den /comments-Endpoint
 * ECHT ermitteln. Nur ausführen, wenn der Browser der laufenden
 * Instanz GESCHLOSSEN ist (Profil-Lock!), z. B. nach POST /auth/finish.
 *
 *   npx tsx scripts/probe-notifications.ts
 *
 * Ausgabe: strukturierte Zeilen + vollständiges HTML unter .debug/.
 * WICHTIG (tsx/esbuild keepNames): In page.evaluate-Direktiven keine
 * benannten/ zugewiesenen Funktionen verwenden – deshalb hier
 * String-Direktiven, die nicht transpiliert werden.
 */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const packageRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const profileDir = path.join(packageRoot, 'data', 'sessions', 'default');
const outDir = path.join(packageRoot, '.debug');
fs.mkdirSync(outDir, { recursive: true });

if (!fs.existsSync(profileDir)) {
  console.error('Profil nicht gefunden:', profileDir);
  process.exit(2);
}

const context = await chromium.launchPersistentContext(profileDir, {
  headless: true,
  viewport: { width: 1280, height: 900 },
});

try {
  const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());

  // --- 1. Feed laden und Login-Status prüfen ---
  await page.goto('https://www.instagram.com/', {
    waitUntil: 'domcontentloaded',
    timeout: 60_000,
  });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  console.log('URL nach Laden:', page.url());
  if (page.url().includes('/accounts/login')) {
    console.error('NICHT ANGEMELDET – Abbruch.');
    process.exit(1);
  }

  // --- 2. Badge (ungelesene Zahl) am Herz-Icon VOR dem Öffnen ---
  const badgeBefore = await page.evaluate(
    `(() => {
      const a = Array.from(document.querySelectorAll('a'))
        .find(x => (x.getAttribute('href') || '').includes('/accounts/activity'));
      if (!a) return null;
      return { href: a.getAttribute('href'), text: (a.innerText || '').trim().replace(/\\n/g, '|') };
    })()`,
  );
  console.log('Badge vor Öffnen:', JSON.stringify(badgeBefore));

  // --- 3. Notifications-Panel öffnen ---
  const opened = await page.evaluate(
    `(() => {
      const a = Array.from(document.querySelectorAll('a'))
        .find(x => (x.getAttribute('href') || '').includes('/accounts/activity'));
      if (a) { a.click(); return 'clicked:' + a.getAttribute('href'); }
      const svg = document.querySelector('svg[aria-label="Heart"], svg[aria-label="Notifications"]');
      if (svg) { const t = svg.closest('a') || svg.parentElement; if (t) { t.click(); return 'clicked-svg'; } }
      return 'not-found';
    })()`,
  );
  console.log('Panel-Öffnen:', opened);
  await page.waitForTimeout(2500);

  // --- 4. Badge NACH dem Öffnen (markiert IG als gelesen?) ---
  const badgeAfter = await page.evaluate(
    `(() => {
      const a = Array.from(document.querySelectorAll('a'))
        .find(x => (x.getAttribute('href') || '').includes('/accounts/activity'));
      if (!a) return null;
      return { href: a.getAttribute('href'), text: (a.innerText || '').trim().replace(/\\n/g, '|') };
    })()`,
  );
  console.log('Badge nach Öffnen:', JSON.stringify(badgeAfter));

  // --- 5. Comments-Filter anklicken ---
  const chip = page.getByText('Comments', { exact: true }).first();
  if (await chip.count()) {
    await chip.click({ timeout: 5000 }).catch((e) => console.log('Chip-Klick fehlgeschlagen:', e.message));
    await page.waitForTimeout(2000);
    console.log('Comments-Filter geklickt');
  } else {
    console.log('Comments-Chip nicht gefunden');
  }

  // --- 6. Panel-Struktur dumpen ---
  const structure = await page.evaluate(
    `(() => {
      const panel =
        document.querySelector('[role="dialog"]') ||
        Array.from(document.querySelectorAll('div')).find(d => /Notifications/.test(d.querySelector('h1,h2,h3,span')?.textContent || '')) ||
        document.body;
      const result = { panelTag: panel.tagName, panelRole: panel.getAttribute('role'), panelCls: String(panel.className).slice(0, 200) };
      // "unread"-Hinweise im Baum suchen
      const marks = [];
      const walker = Array.from(panel.querySelectorAll('*')).slice(0, 4000);
      for (const el of walker) {
        const id = ((el.getAttribute('aria-label') || '') + ' ' + (el.getAttribute('title') || '') + ' ' + String(el.className)).toLowerCase();
        if (/unread|gelesen|new-/.test(id)) {
          marks.push({ tag: el.tagName, label: el.getAttribute('aria-label'), cls: String(el.className).slice(0, 120) });
          if (marks.length > 20) break;
        }
      }
      result.unreadMarks = marks;
      // Kommentar-Zeilen: Blattknoten mit "commented"
      const rows = [];
      const nodes = Array.from(panel.querySelectorAll('a, li, div, span'));
      for (const n of nodes) {
        const t = (n.innerText || '').trim();
        if (!/commented/i.test(t) || t.length > 500) continue;
        const leaf = !Array.from(n.children).some(c => /commented/i.test(c.innerText || ''));
        if (!leaf) continue;
        const link = n.closest('a') || n.querySelector('a') || (n.querySelector('img') ? n.querySelector('img').closest('a') : null);
        rows.push({
          tag: n.tagName,
          cls: String(n.className).slice(0, 100),
          href: link ? link.getAttribute('href') : null,
          text: t.replace(/\\n+/g, ' | ').slice(0, 260),
          fontWeight: getComputedStyle(n).fontWeight,
          color: getComputedStyle(n).color,
        });
        if (rows.length >= 30) break;
      }
      result.rows = rows;
      // Heading-Struktur (Zeitgruppen)
      result.headings = Array.from(panel.querySelectorAll('h1,h2,h3,h4,span'))
        .map(h => (h.innerText || '').trim())
        .filter(t => /^(Today|This week|This month|Earlier|Yesterday|New)$/i.test(t))
        .slice(0, 20);
      return result;
    })()`,
  );
  console.log('STRUKTUR:', JSON.stringify(structure, null, 2));

  // --- 7. Volles HTML sichern ---
  const html = await page.content();
  const htmlPath = path.join(outDir, 'notifications.html');
  fs.writeFileSync(htmlPath, html);
  console.log('HTML gespeichert:', htmlPath, `(${html.length} bytes)`);

  // --- 8. Nach Scrollen: weitere Zeilen? ---
  const scrollers = await page.evaluate(
    `(() => {
      const panel = document.querySelector('[role="dialog"]') || document.body;
      const out = [];
      for (const el of Array.from(panel.querySelectorAll('*')).slice(0, 3000)) {
        if (el.scrollHeight > el.clientHeight + 100 && el.clientHeight > 200) {
          out.push({ tag: el.tagName, cls: String(el.className).slice(0, 80), sh: el.scrollHeight, ch: el.clientHeight });
          if (out.length >= 5) break;
        }
      }
      return out;
    })()`,
  );
  console.log('SCROLLER:', JSON.stringify(scrollers, null, 2));
} finally {
  await context.close();
}
