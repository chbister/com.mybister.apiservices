/**
 * DEV-Sonde 6: Read/Unread-Semantik der News-Inbox verifizieren.
 *
 *   npx tsx scripts/probe-unread.ts          # nur Zustand lesen (read-only)
 *   npx tsx scripts/probe-unread.ts --seen   # zusätzlich inbox_seen + erneut lesen
 *
 * Hypothese: new_stories = ungelesen, old_stories = gelesen,
 *           counts.comments = Anzahl ungelesener Kommentare.
 *
 * Ablauf (read-only):
 *   1. POST /  (Seite laden)
 *   2. GET  /api/v1/news/inbox/  -> new/old_stories zählen, Kommentar-Items auflisten
 * Mit --seen additionally:
 *   3. POST /api/v1/news/inbox_seen/
 *   4. GET  /api/v1/news/inbox/  erneut -> wandern die Items nach old_stories?
 *
 * OHNE --seen hat die Sonke KEINE Nebenwirkung (kein inbox_seen).
 * Nur mit gestopptem Browser der Laufzeit-Instanz ausführen.
 */
import { chromium } from 'playwright';

const profileDir = new URL('../data/sessions/default', import.meta.url).pathname;
const doSeen = process.argv.includes('--seen');
const COMMENT_TYPES = new Set([12, 13, 109]);

const INBOX = `fetch('/api/v1/news/inbox/?exact_count=true&fetch_before=50&fetch_followed=true&fetch_location=true&fetch_postal=true', {
    credentials: 'same-origin',
    headers: { 'X-IG-App-ID': '936619743392459', 'X-Requested-With': 'XMLHttpRequest' },
  }).then(async r => ({ status: r.status, body: await r.text() }))
     .catch(e => ({ status: 0, body: String(e) }))`;

const SEEN = `fetch('/api/v1/news/inbox_seen/', {
    method: 'POST',
    credentials: 'same-origin',
    headers: {
      'X-IG-App-ID': '936619743392459',
      'X-Requested-With': 'XMLHttpRequest',
      'X-CSRFToken': (document.cookie.match(/(^|;\\\\s*)csrftoken=([^;]+)/) || [])[2] || '',
      'Content-Type': 'application/x-www-form-urlencoded',
    },
    body: '',
  }).then(async r => ({ status: r.status, body: (await r.text()).slice(0, 200) }))
     .catch(e => ({ status: 0, body: String(e) }))`;

interface StorySummary {
  bucket: string;
  count: number;
  commentCount: number;
  comments: Array<{
    storyType: number;
    profileName: string;
    text: string;
    timestampIso: string;
    shortcode: string | null;
    commentId: string | null;
    clicked: unknown;
  }>;
}

function summarize(raw: string): StorySummary | { error: string } {
  let d: Record<string, unknown>;
  try {
    d = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    return { error: `kein JSON: ${raw.slice(0, 200)}` };
  }
  const out: StorySummary = { bucket: '', count: 0, commentCount: 0, comments: [] };
  const buckets: Array<[string, unknown]> = [
    ['new', d.new_stories],
    ['old', d.old_stories],
    ['priority', d.priority_stories],
  ];
  for (const [name, val] of buckets) {
    if (!Array.isArray(val)) continue;
    out.count += val.length;
    for (const s of val as Array<Record<string, unknown>>) {
      const type = s.story_type as number;
      if (!COMMENT_TYPES.has(type)) continue;
      out.commentCount += 1;
      const a = (s.args ?? {}) as Record<string, unknown>;
      const media = Array.isArray(a.media) ? (a.media as Array<Record<string, unknown>>)[0] : undefined;
      const ts = typeof a.timestamp === 'number' ? a.timestamp : 0;
      out.comments.push({
        storyType: type,
        profileName: String(a.profile_name ?? ''),
        text: String(a.text ?? '').slice(0, 90),
        timestampIso: ts ? new Date(ts * 1000).toISOString() : 'unbekannt',
        shortcode: media ? String(media.shortcode ?? '') : null,
        commentId: typeof a.comment_id === 'string' ? a.comment_id : null,
        clicked: a.clicked ?? null,
      });
      void name;
    }
  }
  out.bucket = `new=${Array.isArray(d.new_stories) ? d.new_stories.length : '?'} old=${Array.isArray(d.old_stories) ? d.old_stories.length : '?'} priority=${Array.isArray(d.priority_stories) ? d.priority_stories.length : '?'}`;
  return out;
}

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

  // --- Zustand 1: nur lesen (kein inbox_seen!) ---
  const before = (await page.evaluate(INBOX)) as { status: number; body: string };
  console.log(`[vorher] status=${before.status}`);
  const s1 = summarize(before.body);
  if ('error' in s1) {
    console.log('FEHLER:', s1.error);
  } else {
    console.log(`[vorher] ${s1.bucket} | Kommentare gesamt=${s1.commentCount}`);
    for (const c of s1.comments) {
      console.log(`  type=${c.storyType} clicked=${c.clicked} ${c.timestampIso} @${c.profileName} sc=${c.shortcode ?? '-'} | ${c.text}`);
    }
    const counts = (JSON.parse(before.body) as { counts?: Record<string, number> }).counts;
    console.log('[vorher] counts.comments =', counts?.comments, '| activity_feed_dot_badge =', counts?.activity_feed_dot_badge);
  }

  if (!doSeen) {
    console.log('\n(ohne --seen: Ende, read-only)');
    process.exit(0);
  }

  // --- inbox_seen + erneut lesen ---
  const seen = (await page.evaluate(SEEN)) as { status: number; body: string };
  console.log(`\n[inbox_seen] status=${seen.status} body=${seen.body}`);
  await page.waitForTimeout(1500);

  const after = (await page.evaluate(INBOX)) as { status: number; body: string };
  console.log(`[nachher] status=${after.status}`);
  const s2 = summarize(after.body);
  if ('error' in s2) {
    console.log('FEHLER:', s2.error);
  } else {
    console.log(`[nachher] ${s2.bucket} | Kommentare gesamt=${s2.commentCount}`);
    const counts = (JSON.parse(after.body) as { counts?: Record<string, number> }).counts;
    console.log('[nachher] counts.comments =', counts?.comments, '| activity_feed_dot_badge =', counts?.activity_feed_dot_badge);
  }

  // --- Vergleich ---
  if (!('error' in s1) && !('error' in s2)) {
    const beforeNew = s1.bucket.startsWith('new=') ? Number(s1.bucket.split(' ')[0].slice(4)) : -1;
    const afterOld = Number(s2.bucket.split(' ')[1].slice(4));
    console.log(`\nVERGLEICH: vorher.new=${beforeNew} -> nachher.old=${afterOld}`);
    if (beforeNew > 0) {
      console.log(beforeNew === afterOld
        ? 'HYPOTHESE BESTÄTIGT: ungelesene Items wandern von new_stories nach old_stories.'
        : 'UNERWARTET: Anzahl stimmt nicht überein.');
    } else {
      console.log('KEINE ungelesen Items vorhanden – Verifikation nicht möglich (vorher new=0).');
    }
  }
} finally {
  await context.close();
}
