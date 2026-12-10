import fs from 'node:fs';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  findReplyTarget,
  mediaIdFromDestination,
} from '../src/adapters/instagram-comments.js';
import type {
  FetchInbox,
  InboxResponse,
  PostReply,
  ReplyResponse,
} from '../src/adapters/instagram-comments.js';
import { api, createTestApp, packageRoot, type TestEnv } from './helpers.js';

const fixtureRaw = fs.readFileSync(
  path.join(packageRoot, 'tests', 'fixtures', 'news-inbox.json'),
  'utf8',
);
const fixture = JSON.parse(fixtureRaw) as Record<string, unknown>;

const okInbox: InboxResponse = {
  status: 200,
  contentType: 'application/json; charset=utf-8',
  body: fixtureRaw,
};

const okReply: ReplyResponse = {
  status: 200,
  contentType: 'application/json',
  body: JSON.stringify({ status: 'ok', comment: { pk: '777000123' } }),
};

// Echte Form des GraphQL-Endpunkts (content-type ist text/javascript!).
const okReplyGql: ReplyResponse = {
  status: 200,
  contentType: 'text/javascript; charset=utf-8',
  body: JSON.stringify({
    data: { xig_comment_create: { comment: { pk: '777000456' } } },
  }),
};

const errReplyGql: ReplyResponse = {
  status: 200,
  contentType: 'text/javascript; charset=utf-8',
  body: JSON.stringify({
    data: { xig_comment_create: null },
    errors: [
      {
        message: 'A server error field_exception occured. Check server logs for details.',
        summary: "Couldn't Post Your Comment",
        description: 'Sorry, the media you were viewing is no longer available.',
      },
    ],
  }),
};

// --- Unit: Reply-Ziel-Auflösung ---

describe('mediaIdFromDestination', () => {
  it('liest media_id (Posts) bzw. id (Reels/Stories)', () => {
    expect(mediaIdFromDestination('comments_v2?media_id=4037659620092324700&target_comment_id=1')).toBe(
      '4037659620092324700',
    );
    expect(mediaIdFromDestination('clips_home?id=3995345426158438597&target_comment_id=1')).toBe(
      '3995345426158438597',
    );
    expect(mediaIdFromDestination('media?id=123&should_enable_mmc_organic=True')).toBe('123');
    expect(mediaIdFromDestination('comments_v2')).toBeNull();
    expect(mediaIdFromDestination(undefined)).toBeNull();
  });
});

describe('findReplyTarget (Fixture)', () => {
  it('findet den Kommentar und leitet die media_id ab', () => {
    const r = findReplyTarget(fixture, '9001');
    expect(r).toEqual({ found: true, mediaId: '111', kind: 'comment' });
  });

  it('findet eine Antwort auf einem Reel (clips_home → id)', () => {
    const r = findReplyTarget(fixture, '9005');
    expect(r).toEqual({ found: true, mediaId: '222', kind: 'reply' });
  });

  it('meldet found=false für unbekannte comment_ids', () => {
    expect(findReplyTarget(fixture, '424242').found).toBe(false);
    // Like-Einträge (story_type 13) tragen keine comment_id.
    expect(findReplyTarget(fixture, '9002').found).toBe(false);
  });

  it('verwirft unerwartete Struktur', () => {
    expect(() => findReplyTarget({ status: 'ok' }, '9001')).toThrow('inbox_shape_invalid');
  });
});

// --- Unit: ensureReplyResponse (GraphQL-Form des echten Endpunkts) ---

describe('ensureReplyResponse (GraphQL)', () => {
  it('liest die comment_id aus der Erfolgs-Antwort (text/javascript)', async () => {
    const { ensureReplyResponse } = await import('../src/adapters/instagram-comments.js');
    expect(ensureReplyResponse(okReplyGql)).toEqual({ replyCommentId: '777000456' });
  });

  it('mappt GraphQL-Errors auf 502 instagram_rejected (Status+Snippet)', async () => {
    const { ensureReplyResponse, InboxFetchError } = await import(
      '../src/adapters/instagram-comments.js'
    );
    try {
      ensureReplyResponse(errReplyGql);
      expect.unreachable('hätte werfen müssen');
    } catch (e) {
      expect(e).toBeInstanceOf(InboxFetchError);
      const err = e as InstanceType<typeof InboxFetchError>;
      expect(err.httpStatus).toBe(502);
      expect(err.errorCode).toBe('instagram_rejected');
      expect(err.message).toContain('no longer available');
    }
  });

  it('mappt GraphQL-Login-Fehler auf 409 session_not_authenticated', async () => {
    const { ensureReplyResponse, InboxFetchError } = await import(
      '../src/adapters/instagram-comments.js'
    );
    const loginErr: ReplyResponse = {
      status: 200,
      contentType: 'text/javascript; charset=utf-8',
      body: JSON.stringify({ data: null, errors: [{ message: 'login_required' }] }),
    };
    try {
      ensureReplyResponse(loginErr);
      expect.unreachable('hätte werfen müssen');
    } catch (e) {
      expect(e).toBeInstanceOf(InboxFetchError);
      expect((e as InstanceType<typeof InboxFetchError>).httpStatus).toBe(409);
    }
  });

  it('akzeptiert die alte Web-API-Form weiterhin (status=ok)', async () => {
    const { ensureReplyResponse } = await import('../src/adapters/instagram-comments.js');
    expect(ensureReplyResponse(okReply)).toEqual({ replyCommentId: '777000123' });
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

describe('POST /comments/reply – Validierung', () => {
  it('lehnt fehlenden/leeren commentId ab', async () => {
    const missing = await api(env.baseUrl, 'POST', '/comments/reply', { text: 'Hallo' });
    expect(missing.status).toBe(400);
    expect(missing.json.error).toBe('invalid_comment_id');

    const empty = await api(env.baseUrl, 'POST', '/comments/reply', {
      commentId: '   ',
      text: 'Hallo',
    });
    expect(empty.status).toBe(400);
    expect(empty.json.error).toBe('invalid_comment_id');
  });

  it('lehnt leeren Text ab', async () => {
    const r = await api(env.baseUrl, 'POST', '/comments/reply', {
      commentId: '9001',
      text: '   ',
    });
    expect(r.status).toBe(400);
    expect(r.json.error).toBe('invalid_text');
  });

  it('lehnt zu langen Text ab', async () => {
    const r = await api(env.baseUrl, 'POST', '/comments/reply', {
      commentId: '9001',
      text: 'x'.repeat(2201),
    });
    expect(r.status).toBe(400);
    expect(r.json.error).toBe('text_too_long');
  });

  it('antwortet 409 browser_not_running bei gültigem Body', async () => {
    const r = await api(env.baseUrl, 'POST', '/comments/reply', {
      commentId: '9001',
      text: 'Hallo',
    });
    expect(r.status).toBe(409);
    expect(r.json.error).toBe('browser_not_running');
  });

  it('validiert vor der Browser-Prüfung (400 schlägt 409)', async () => {
    const r = await api(env.baseUrl, 'POST', '/comments/reply', { text: 'Hallo' });
    expect(r.status).toBe(400);
  });
});

// --- Route: mit laufendem Browser & injiziertem Fetcher/Poster ---

describe('POST /comments/reply – mit laufendem Browser (injiziert)', () => {
  let browserEnv: TestEnv;
  const posterCalls: string[] = [];

  const countingFetcher: FetchInbox = async () => okInbox;
  const recordingPoster: PostReply = async (_page, req) => {
    posterCalls.push(`${req.mediaId}:${req.commentId}:${req.text}`);
    return okReply;
  };

  beforeAll(async () => {
    browserEnv = await createTestApp({}, { fetchInbox: countingFetcher, postReply: recordingPoster });
    const start = await api(browserEnv.baseUrl, 'POST', '/auth/start', { url: browserEnv.testPageUrl });
    expect(start.status).toBe(200);
  });

  afterAll(async () => {
    await browserEnv.close();
  });

  it('sendet die Antwort und liefert ein Resultat', async () => {
    const r = await api(browserEnv.baseUrl, 'POST', '/comments/reply', {
      commentId: '9001',
      text: '  Danke!  ',
    });
    expect(r.status).toBe(200);
    expect(r.json).toMatchObject({
      repliedToCommentId: '9001',
      mediaId: '111',
      text: 'Danke!', // getrimmt
      replyCommentId: '777000123',
    });
    expect(new Date(String(r.json.repliedAt)).toISOString()).toBe(r.json.repliedAt);
    expect(posterCalls).toContain('111:9001:Danke!');
  });

  it('antwortet 404 comment_not_found für unbekannte comment_ids', async () => {
    const r = await api(browserEnv.baseUrl, 'POST', '/comments/reply', {
      commentId: '424242',
      text: 'Hallo',
    });
    expect(r.status).toBe(404);
    expect(r.json.error).toBe('comment_not_found');
  });

  it('seriellisiert parallele Operationen (single-flight)', async () => {
    const active = { now: 0, max: 0 };
    const slowFetcher: FetchInbox = async () => {
      active.now += 1;
      active.max = Math.max(active.max, active.now);
      await new Promise((r) => setTimeout(r, 60));
      active.now -= 1;
      return okInbox;
    };
    const slowPoster: PostReply = async (_page, req) => {
      active.now += 1;
      active.max = Math.max(active.max, active.now);
      await new Promise((r) => setTimeout(r, 60));
      active.now -= 1;
      return okReply;
    };
    const app = await createTestApp({}, { fetchInbox: slowFetcher, postReply: slowPoster });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const results = await Promise.all([
        api(app.baseUrl, 'GET', '/comments'),
        api(app.baseUrl, 'POST', '/comments/reply', { commentId: '9001', text: 'a' }),
        api(app.baseUrl, 'POST', '/comments/reply', { commentId: '9005', text: 'b' }),
      ]);
      expect(results.map((r) => r.status)).toEqual([200, 200, 200]);
      expect(active.max).toBe(1);
    } finally {
      await app.close();
    }
  });
});

// --- Spezialfälle (eigene Apps, eigene Fetcher/Poster) ---

describe('POST /comments/reply – Fehlerpfade', () => {
  it('antwortet 422 unsupported_reply_target ohne media_id', async () => {
    const modified = JSON.parse(fixtureRaw) as Record<string, unknown>;
    const stories = [
      ...(modified.new_stories as Array<Record<string, unknown>>),
      ...(modified.old_stories as Array<Record<string, unknown>>),
    ];
    for (const s of stories) {
      const args = s.args as Record<string, unknown>;
      if (args.comment_id === '9001') delete args.media_destination;
    }
    const app = await createTestApp({}, {
      fetchInbox: async () => ({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(modified),
      }),
      postReply: async () => okReply,
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const r = await api(app.baseUrl, 'POST', '/comments/reply', {
        commentId: '9001',
        text: 'Hallo',
      });
      expect(r.status).toBe(422);
      expect(r.json.error).toBe('unsupported_reply_target');
    } finally {
      await app.close();
    }
  });

  it('antwortet 429 instagram_rate_limited', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => okInbox,
      postReply: async () => ({
        status: 429,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'fail', message: 'rate limited' }),
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const r = await api(app.baseUrl, 'POST', '/comments/reply', {
        commentId: '9001',
        text: 'Hallo',
      });
      expect(r.status).toBe(429);
      expect(r.json.error).toBe('instagram_rate_limited');
    } finally {
      await app.close();
    }
  });

  it('antwortet 409 session_not_authenticated bei nicht-JSON-Antwort', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => okInbox,
      postReply: async () => ({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: '<html>login</html>',
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const r = await api(app.baseUrl, 'POST', '/comments/reply', {
        commentId: '9001',
        text: 'Hallo',
      });
      expect(r.status).toBe(409);
      expect(r.json.error).toBe('session_not_authenticated');
    } finally {
      await app.close();
    }
  });

  it('antwortet 409 session_not_authenticated bei login_required', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => okInbox,
      postReply: async () => ({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'fail', message: 'login_required' }),
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const r = await api(app.baseUrl, 'POST', '/comments/reply', {
        commentId: '9001',
        text: 'Hallo',
      });
      expect(r.status).toBe(409);
      expect(r.json.error).toBe('session_not_authenticated');
    } finally {
      await app.close();
    }
  });

  it('antwortet 502 instagram_rejected bei status=fail', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => okInbox,
      postReply: async () => ({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'fail', message: 'feedback_required' }),
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const r = await api(app.baseUrl, 'POST', '/comments/reply', {
        commentId: '9001',
        text: 'Hallo',
      });
      expect(r.status).toBe(502);
      expect(r.json.error).toBe('instagram_rejected');
    } finally {
      await app.close();
    }
  });

  it('antwortet 502 instagram_http_* bei HTTP-Fehler von Instagram', async () => {
    const app = await createTestApp({}, {
      fetchInbox: async () => okInbox,
      postReply: async () => ({
        status: 404,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'fail', message: 'not found' }),
      }),
    });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const r = await api(app.baseUrl, 'POST', '/comments/reply', {
        commentId: '9001',
        text: 'Hallo',
      });
      expect(r.status).toBe(502);
      expect(r.json.error).toBe('instagram_http_404');
    } finally {
      await app.close();
    }
  });

  it('der echte postReply lehnt Nicht-Instagram-Seiten ab', async () => {
    // Injizierter Fetcher (Ziel auflösbar), aber ECHTER postReply – die
    // Testseite liegt nicht auf instagram.com, der echte Poster lehnt ab.
    const app = await createTestApp({}, { fetchInbox: async () => okInbox });
    try {
      await api(app.baseUrl, 'POST', '/auth/start', { url: app.testPageUrl });
      const r = await api(app.baseUrl, 'POST', '/comments/reply', {
        commentId: '9001',
        text: 'Hallo',
      });
      expect(r.status).toBe(409);
      expect(r.json.error).toBe('browser_not_on_instagram');
    } finally {
      await app.close();
    }
  });
});
