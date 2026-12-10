import fs from 'node:fs';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  isValidDate,
  parseComments,
  validateQuery,
  type CommentQuery,
} from '../src/adapters/instagram-comments.js';
import { api, createTestApp, packageRoot, type TestEnv } from './helpers.js';

const fixturePath = path.join(packageRoot, 'tests', 'fixtures', 'news-inbox.json');
const fixtureRaw = fs.readFileSync(fixturePath, 'utf8');
const fixture = JSON.parse(fixtureRaw) as Record<string, unknown>;

const Q = (over: Partial<CommentQuery> = {}): CommentQuery => ({
  from: null,
  to: null,
  filter: 'all',
  ...over,
});

// --- Unit: Validierung ---

describe('validateQuery', () => {
  it('akzeptiert leere Query (Defaults: kein Zeitraum, filter=all)', () => {
    const v = validateQuery({});
    expect(v.ok).toBe(true);
    if (v.ok) expect(v.query).toEqual({ from: null, to: null, filter: 'all' });
  });

  it('akzeptiert gültige Daten und Filter', () => {
    const v = validateQuery({ from: '2026-11-01', to: '2026-11-25', filter: 'unread' });
    expect(v.ok).toBe(true);
    if (v.ok) expect(v.query).toEqual({ from: '2026-11-01', to: '2026-11-25', filter: 'unread' });
  });

  it('lehnt ungültige from/to-Daten ab', () => {
    expect(validateQuery({ from: 'gestern' })).toEqual({ ok: false, error: 'invalid_from' });
    expect(validateQuery({ from: '2026-11-01T00:00:00' })).toEqual({ ok: false, error: 'invalid_from' });
    expect(validateQuery({ to: '2026-13-01' })).toEqual({ ok: false, error: 'invalid_to' });
    expect(validateQuery({ to: '2026-02-30' })).toEqual({ ok: false, error: 'invalid_to' });
  });

  it('lehnt from > to ab', () => {
    expect(validateQuery({ from: '2026-11-30', to: '2026-11-01' })).toEqual({
      ok: false,
      error: 'invalid_range',
    });
  });

  it('lehnt unbekannte filter-Werte ab', () => {
    expect(validateQuery({ filter: 'maybe' })).toEqual({ ok: false, error: 'invalid_filter' });
    expect(validateQuery({ filter: ['read'] })).toEqual({ ok: false, error: 'invalid_filter' });
  });
});

describe('isValidDate', () => {
  it('prüft Kalender-Gültigkeit', () => {
    expect(isValidDate('2026-11-25')).toBe(true);
    expect(isValidDate('2026-02-28')).toBe(true);
    expect(isValidDate('2026-02-30')).toBe(false);
    expect(isValidDate('2026-11-31')).toBe(false);
    expect(isValidDate('2026-11-5')).toBe(false);
  });
});

// --- Unit: parseComments (Fixture) ---

describe('parseComments (Fixture)', () => {
  it('liefert alle Kommentare (filter=all), neueste zuerst', () => {
    const r = parseComments(fixture, Q());
    expect(r.counts.scanned).toBe(10); // alle Inbox-Einträge
    expect(r.counts.comments).toBe(9); // story_type 12/13/109
    expect(r.counts.matched).toBe(9);
    expect(r.comments).toHaveLength(9);
    // Reihenfolge: neuester zuerst (11-25 10:13Z)
    expect(r.comments[0].commentator).toBe('testuser_one');
    expect(r.comments[0].commentedAt).toBe('2026-11-25T10:13:32.000Z');
    expect(r.comments[r.comments.length - 1].commentedAt).toBe('2026-09-29T11:49:14.000Z');
  });

  it('filter=unread liefert nur new/priority-Einträge', () => {
    const r = parseComments(fixture, Q({ filter: 'unread' }));
    expect(r.counts.matched).toBe(3);
    expect(r.counts.unread).toBe(3);
    expect(r.counts.read).toBe(0);
    expect(r.comments.map((c) => c.commentator)).toEqual([
      'testuser_one',
      'testuser_two',
      'testuser_nine',
    ]);
    expect(r.comments.every((c) => c.read === false)).toBe(true);
  });

  it('filter=read liefert nur old_stories-Einträge', () => {
    const r = parseComments(fixture, Q({ filter: 'read' }));
    expect(r.counts.matched).toBe(6);
    expect(r.counts.read).toBe(6);
    expect(r.comments.every((c) => c.read === true)).toBe(true);
    // Der Like am Post (story_type 768) ist kein Kommentar.
    expect(r.comments.map((c) => c.commentator)).not.toContain('testuser_ten');
  });

  it('filtert nach Zeitraum (from/to inklusive, ganztägig)', () => {
    const nov = parseComments(fixture, Q({ from: '2026-11-01', to: '2026-11-30' }));
    expect(nov.counts.matched).toBe(6);
    expect(nov.comments.every((c) => c.commentedAt?.startsWith('2026-11'))).toBe(true);

    const singleDay = parseComments(fixture, Q({ from: '2026-11-25', to: '2026-11-25' }));
    expect(singleDay.counts.matched).toBe(3);

    const onlyFrom = parseComments(fixture, Q({ from: '2026-11-01' }));
    expect(onlyFrom.counts.matched).toBe(6);

    const onlyTo = parseComments(fixture, Q({ to: '2026-10-01' }));
    // Bis Ende 01.10.: nur der Eintrag vom 29.09. (Oktober-Einträge ab dem 07.10. raus).
    expect(onlyTo.counts.matched).toBe(1);
    expect(onlyTo.comments[0].commentator).toBe('testuser_seven');
  });

  it('kombiniert Zeitraum und Read/Unread-Filter', () => {
    const r = parseComments(
      fixture,
      Q({ from: '2026-11-01', to: '2026-11-30', filter: 'unread' }),
    );
    expect(r.counts.matched).toBe(3);
    const readNov = parseComments(fixture, Q({ from: '2026-11-01', to: '2026-11-30', filter: 'read' }));
    expect(readNov.counts.matched).toBe(3);
  });

  it('klassifiziert den Ort des Kommentars (post/reel/story)', () => {
    const r = parseComments(fixture, Q());
    const byCommentator = new Map(r.comments.map((c) => [c.commentator, c]));

    const post = byCommentator.get('testuser_one')!;
    expect(post.target.type).toBe('post');
    expect(post.target.url).toBe('https://www.instagram.com/p/AbC123xyZ9/c/9001/');
    expect(post.target.shortcode).toBe('AbC123xyZ9');

    const reel = byCommentator.get('testuser_five')!;
    expect(reel.target.type).toBe('reel');
    expect(reel.target.url).toBe('https://www.instagram.com/reel/MnO012pqR2/');

    const story = byCommentator.get('testuser_eight')!;
    expect(story.target.type).toBe('story');
    expect(story.target.url).toBeNull(); // Story ohne Shortcode-Permalink
  });

  it('klassifiziert die Kommentar-Art', () => {
    const r = parseComments(fixture, Q());
    const byCommentator = new Map(r.comments.map((c) => [c.commentator, c]));
    expect(byCommentator.get('testuser_one')!.kind).toBe('comment');
    expect(byCommentator.get('testuser_two')!.kind).toBe('comment_like');
    expect(byCommentator.get('testuser_five')!.kind).toBe('reply');
  });

  it('extrahiert den Kommentartext (inkl. Like-Antwort, ohne Foto-Text)', () => {
    const r = parseComments(fixture, Q());
    const byCommentator = new Map(r.comments.map((c) => [c.commentator, c]));

    expect(byCommentator.get('testuser_one')!.commentText).toBe('Great shot!');
    // Like-Nachricht: Text nach dem ersten ": "
    expect(byCommentator.get('testuser_two')!.commentText).toBe('nice!');
    // Foto-Kommentar ohne Text → null, NotificationText bleibt erhalten
    const photo = byCommentator.get('testuser_four')!;
    expect(photo.commentText).toBeNull();
    expect(photo.notificationText).toBe('testuser_four commented with a photo.');
  });

  it('liefert Metadaten (requestedAt, params, source, counts)', () => {
    const r = parseComments(fixture, Q({ from: '2026-11-01', filter: 'unread' }));
    expect(new Date(r.requestedAt).toISOString()).toBe(r.requestedAt);
    expect(r.params).toEqual({ from: '2026-11-01', to: null, filter: 'unread' });
    expect(r.source.endpoint).toContain('/api/v1/news/inbox/');
    expect(r.source.isLastPage).toBe(true);
    expect(r.counts).toEqual({ scanned: 10, comments: 9, matched: 3, read: 0, unread: 3 });
  });

  it('verwirft unerwartete Struktur', () => {
    expect(() => parseComments({ status: 'ok' }, Q())).toThrow('inbox_shape_invalid');
    expect(() => parseComments('kein JSON', Q())).toThrow();
  });
});

// --- Route: Validierung & 409 (ohne Browser) ---

let env: TestEnv;

beforeAll(async () => {
  env = await createTestApp();
});

afterAll(async () => {
  await env.close();
});

describe('GET /comments – Validierung', () => {
  it('lehnt ungültige Parameter mit 400 ab', async () => {
    const cases: Array<[string, string]> = [
      ['?from=gestern', 'invalid_from'],
      ['?to=2026-13-01', 'invalid_to'],
      ['?from=2026-11-30&to=2026-11-01', 'invalid_range'],
      ['?filter=maybe', 'invalid_filter'],
    ];
    for (const [qs, error] of cases) {
      const { status, json } = await api(env.baseUrl, 'GET', `/comments${qs}`);
      expect(status, qs).toBe(400);
      expect(json.error, qs).toBe(error);
    }
  });
});

describe('GET /comments – ohne laufenden Browser', () => {
  it('antwortet 409 browser_not_running', async () => {
    const { status, json } = await api(env.baseUrl, 'GET', '/comments');
    expect(status).toBe(409);
    expect(json.error).toBe('browser_not_running');
  });

  it('validiert vor der Browser-Prüfung (400 schlägt 409)', async () => {
    const { status } = await api(env.baseUrl, 'GET', '/comments?filter=maybe');
    expect(status).toBe(400);
  });
});
