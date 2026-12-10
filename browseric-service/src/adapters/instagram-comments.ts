import type { Page } from 'playwright';

/**
 * Instagram-Kommentar-Benachrichtigungen (read-only).
 *
 * Datenquelle: die Seiten-interne JSON-Antwort von
 * `GET /api/v1/news/inbox/`, per `fetch` im angemeldeten Seitenkontext
 * abgerufen (nur lesend – es wird NIE `inbox_seen` aufgerufen, das würde
 * alles als gelesen markieren).
 *
 * Read/Unread (anhand der echten Struktur verifiziert, 25.11.2026):
 *   - `new_stories`    → ungelesen
 *   - `priority_stories` → ungelesen (priorisierte Einträge)
 *   - `old_stories`    → gelesen
 *
 * Instagram-spezifische Logik bleibt KOMPLETT in diesem Modul (Pattern wie
 * `adapters/instagram.ts`). Ausgewertete `story_type`-Werte:
 *   12  → Kommentar            (`comment`)
 *   13  → Like auf eigenen Kommentar (`comment_like`)
 *   109 → Antwort auf eigenen Kommentar (`reply`)
 * Alles andere (Likes am Post, Follows, …) wird ignoriert.
 *
 * Es werden keine Stealth-, Fingerprint- oder Umgehungs-Mechanismen
 * eingesetzt; der Abruf läuft mit den normalen Session-Cookies der Seite.
 */

export type CommentKind = 'comment' | 'comment_like' | 'reply';
export type CommentFilter = 'all' | 'read' | 'unread';
export type CommentTargetType = 'post' | 'reel' | 'story' | 'unknown';

export interface CommentQuery {
  /** YYYY-MM-DD (lokal, ganztägig) oder null = unbegrenzt. */
  from: string | null;
  /** YYYY-MM-DD (lokal, ganztägig, inklusive) oder null = unbegrenzt. */
  to: string | null;
  filter: CommentFilter;
}

export interface CommentItem {
  kind: CommentKind;
  /** Kommentator (Profile-Name). */
  commentator: string | null;
  /** Der Kommentar-Text selbst (null, z. B. bei Foto-Kommentar ohne Text). */
  commentText: string | null;
  /** Vollständiger Benachrichtigungstext der Inbox. */
  notificationText: string;
  /** Kommentar-Zeitpunkt (ISO-8601, UTC) oder null ohne Zeitstempel. */
  commentedAt: string | null;
  /** false = ungelesen, true = gelesen. */
  read: boolean;
  commentId: string | null;
  /** Ort des Kommentars: Verweis auf den Beitrag. */
  target: {
    type: CommentTargetType;
    shortcode: string | null;
    url: string | null;
  };
}

export interface CommentsResult {
  /** Zeitpunkt des Requests (ISO-8601). */
  requestedAt: string;
  params: CommentQuery;
  source: {
    endpoint: string;
    /** Zeitpunkt des Inbox-Abrufs (ISO-8601). */
    fetchedAt: string;
    /** false → es gäbe ältere Einträge, die nicht geladen wurden. */
    isLastPage: boolean | null;
  };
  counts: {
    /** Alle Inbox-Einträge (alle Typen). */
    scanned: number;
    /** Kommentar-Einträge vor dem Filter. */
    comments: number;
    /** Kommentare nach Zeitraum-/Read-Filter. */
    matched: number;
    /** Gelesene unter den getroffenen. */
    read: number;
    /** Ungelesene unter den getroffenen. */
    unread: number;
  };
  comments: CommentItem[];
}

/** Fehler mit HTTP-Status und stabiltem Error-Code für die Route. */
export class InboxFetchError extends Error {
  constructor(
    readonly httpStatus: number,
    readonly errorCode: string,
    message?: string,
  ) {
    super(message ?? errorCode);
    this.name = 'InboxFetchError';
  }
}

const IG_ORIGIN = 'https://www.instagram.com';
const INBOX_PATH =
  '/api/v1/news/inbox/?exact_count=true&fetch_before=50&fetch_followed=true&fetch_location=true&fetch_postal=true';
/** Öffentliche Web-App-ID von instagram.com (kein Geheimnis). */
const IG_APP_ID = '936619743392459';

const STORY_KINDS: Record<number, CommentKind> = {
  12: 'comment',
  13: 'comment_like',
  109: 'reply',
};

const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
const FILTERS: CommentFilter[] = ['all', 'read', 'unread'];

export interface InboxResponse {
  status: number;
  contentType: string;
  body: string;
}

export type FetchInbox = (page: Page) => Promise<InboxResponse>;

/**
 * Prüft eine Inbox-Antwort (unabhängig vom Fetcher) auf Nutzbarkeit.
 * Wirft `InboxFetchError` (409 session_not_authenticated / 502 instagram_http_*).
 */
export function ensureUsableResponse(res: InboxResponse): void {
  if (res.status !== 200) {
    throw new InboxFetchError(
      502,
      `instagram_http_${res.status}`,
      `inbox responded with ${res.status}`,
    );
  }
  if (!res.contentType.includes('json')) {
    // Login-Redirect o. ä. → Seite ist nicht (mehr) angemeldet.
    throw new InboxFetchError(
      409,
      'session_not_authenticated',
      `inbox responded with ${res.contentType}`,
    );
  }
}

/**
 * Ruft die News-Inbox im Seitenkontext ab (read-only).
 *
 * Wirft `InboxFetchError`:
 *   409 browser_not_on_instagram – Seite ist nicht auf instagram.com
 *   502 inbox_fetch_failed        – Fetch/Navigation schlug fehl
 * (Status/ContentType prüft die Route über `ensureUsableResponse`.).
 */
export const fetchInbox: FetchInbox = async (page) => {
  if (!page.url().startsWith(IG_ORIGIN)) {
    throw new InboxFetchError(
      409,
      'browser_not_on_instagram',
      `page is not on ${IG_ORIGIN} (${page.url()})`,
    );
  }

  // WICHTIG (tsx/esbuild keepNames): evaluate-Ausdruck als String – kein
  // benannter/zugewiesener Funktionsausdruck im Seitenkontext.
  const script = `fetch(${JSON.stringify(INBOX_PATH)}, {
      credentials: 'same-origin',
      headers: { 'X-IG-App-ID': ${JSON.stringify(IG_APP_ID)}, 'X-Requested-With': 'XMLHttpRequest' },
    }).then(async r => ({
      status: r.status,
      contentType: r.headers.get('content-type') || '',
      body: await r.text(),
    }))`;

  try {
    return (await page.evaluate(script)) as InboxResponse;
  } catch (err) {
    throw new InboxFetchError(
      502,
      'inbox_fetch_failed',
      err instanceof Error ? err.message : String(err),
    );
  }
};

/** Prüft ein einzelnes YYYY-MM-DD-Datum inkl. Kalender-Gültigkeit. */
export function isValidDate(value: string): boolean {
  if (!DATE_RE.test(value)) return false;
  const year = Number(value.slice(0, 4));
  const month = Number(value.slice(5, 7));
  const day = Number(value.slice(8, 10));
  const d = new Date(year, month - 1, day);
  return (
    d.getFullYear() === year && d.getMonth() === month - 1 && d.getDate() === day
  );
}

/**
 * Validiert die Query-Parameter von GET /comments.
 * `from`/`to` sind optional (Default null), `filter` Default 'all'.
 */
export function validateQuery(
  raw: Record<string, unknown>,
): { ok: true; query: CommentQuery } | { ok: false; error: string } {
  const from = raw.from === undefined || raw.from === '' ? null : raw.from;
  const to = raw.to === undefined || raw.to === '' ? null : raw.to;

  if (from !== null && (typeof from !== 'string' || !isValidDate(from))) {
    return { ok: false, error: 'invalid_from' };
  }
  if (to !== null && (typeof to !== 'string' || !isValidDate(to))) {
    return { ok: false, error: 'invalid_to' };
  }
  // YYYY-MM-DD ist lexikografisch = chronologisch.
  if (from !== null && to !== null && from > to) {
    return { ok: false, error: 'invalid_range' };
  }

  const filterRaw = raw.filter === undefined || raw.filter === '' ? 'all' : raw.filter;
  if (typeof filterRaw !== 'string' || !FILTERS.includes(filterRaw as CommentFilter)) {
    return { ok: false, error: 'invalid_filter' };
  }

  return {
    ok: true,
    query: {
      from: from as string | null,
      to: to as string | null,
      filter: filterRaw as CommentFilter,
    },
  };
}

/** Lokaler Tagesbeginn/-ende (ganztägig) als [startMs, endMs] inklusive. */
function dayRange(from: string | null, to: string | null): [number, number] {
  const start = from ? new Date(`${from}T00:00:00`).getTime() : Number.NEGATIVE_INFINITY;
  // +24h - 1ms → Ende des `to`-Tages inklusive.
  const end = to ? new Date(`${to}T00:00:00`).getTime() + 86_400_000 - 1 : Number.POSITIVE_INFINITY;
  return [start, end];
}

function targetType(destination: string | undefined): CommentTargetType {
  if (!destination) return 'unknown';
  if (destination.startsWith('clips_home')) return 'reel';
  if (destination.startsWith('story_fullscreen')) return 'story';
  if (destination.startsWith('comments_v2') || destination.startsWith('media')) return 'post';
  return 'unknown';
}

function targetUrl(
  type: CommentTargetType,
  shortcode: string | null,
  commentId: string | null,
): string | null {
  if (!shortcode) return null;
  if (type === 'reel') return `${IG_ORIGIN}/reel/${shortcode}/`;
  if (type === 'story') return null; // Stories haben keinen Shortcode-Permalink.
  if (type === 'post' && commentId) return `${IG_ORIGIN}/p/${shortcode}/c/${commentId}/`;
  return `${IG_ORIGIN}/p/${shortcode}/`;
}

function extractCommentText(raw: unknown): string | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const args = raw as Record<string, unknown>;
  const explicit = args.comment_text;
  if (typeof explicit === 'string' && explicit.trim() !== '') return explicit;
  // Ohne expliziten Text: Teil nach "…commented: …" / "…liked your comment: …".
  const text = typeof args.text === 'string' ? args.text : '';
  const idx = text.indexOf(': ');
  if (idx >= 0 && idx + 2 < text.length) return text.slice(idx + 2).trim();
  return null;
}

/**
 * Parst die Inbox-JSON und wendet Zeitraum- plus Read/Unread-Filter an.
 * Wirft bei unerwarteter Struktur (`inbox_shape_invalid`).
 */
export function parseComments(payload: unknown, query: CommentQuery): CommentsResult {
  const p = payload as Record<string, unknown>;
  if (
    typeof p !== 'object' || p === null ||
    !Array.isArray(p.new_stories) ||
    !Array.isArray(p.old_stories)
  ) {
    throw new Error('inbox_shape_invalid');
  }
  const priority = Array.isArray(p.priority_stories) ? p.priority_stories : [];
  const isLastPage = typeof p.is_last_page === 'boolean' ? p.is_last_page : null;

  const [rangeStart, rangeEnd] = dayRange(query.from, query.to);
  const requestedAt = new Date().toISOString();

  interface Bucket { stories: unknown[]; read: boolean }
  const buckets: Bucket[] = [
    { stories: p.new_stories as unknown[], read: false },
    { stories: priority, read: false },
    { stories: p.old_stories as unknown[], read: true },
  ];

  const items: Array<{ item: CommentItem; timestamp: number }> = [];
  let scanned = 0;
  let commentCount = 0;

  for (const bucket of buckets) {
    for (const raw of bucket.stories) {
      scanned += 1;
      if (typeof raw !== 'object' || raw === null) continue;
      const story = raw as Record<string, unknown>;
      const storyType = story.story_type;
      const kind = typeof storyType === 'number' ? STORY_KINDS[storyType] : undefined;
      if (!kind) continue; // Kein Kommentar-Notification-Typ.
      commentCount += 1;

      const args = (story.args ?? {}) as Record<string, unknown>;
      const ts = typeof args.timestamp === 'number' ? args.timestamp : null;
      const timestampMs = ts !== null ? ts * 1000 : null;

      // Zeitraum: Einträge ohne Zeitstempel können nicht zugeordnet werden.
      if ((query.from || query.to) && timestampMs === null) continue;
      if (timestampMs !== null && (timestampMs < rangeStart || timestampMs > rangeEnd)) {
        continue;
      }

      const read = bucket.read;
      if (query.filter === 'read' && !read) continue;
      if (query.filter === 'unread' && read) continue;

      const media = Array.isArray(args.media) ? (args.media as unknown[])[0] : null;
      const shortcode =
        typeof media === 'object' && media !== null && typeof (media as Record<string, unknown>).shortcode === 'string'
          ? ((media as Record<string, unknown>).shortcode as string)
          : null;
      const destination =
        typeof args.media_destination === 'string' ? (args.media_destination as string) : undefined;
      const commentId = typeof args.comment_id === 'string' ? args.comment_id : null;
      const type = targetType(destination);

      items.push({
        timestamp: timestampMs ?? Number.NEGATIVE_INFINITY,
        item: {
          kind,
          commentator: typeof args.profile_name === 'string' ? args.profile_name : null,
          commentText: extractCommentText(args),
          notificationText: typeof args.text === 'string' ? args.text : '',
          commentedAt: timestampMs !== null ? new Date(timestampMs).toISOString() : null,
          read,
          commentId,
          target: {
            type,
            shortcode,
            url: targetUrl(type, shortcode, commentId),
          },
        },
      });
    }
  }

  // Neueste zuerst (stabile Sortierung).
  items.sort((a, b) => b.timestamp - a.timestamp);
  const comments = items.map((x) => x.item);

  return {
    requestedAt,
    params: query,
    source: {
      endpoint: INBOX_PATH,
      fetchedAt: requestedAt,
      isLastPage,
    },
    counts: {
      scanned,
      comments: commentCount,
      matched: comments.length,
      read: comments.filter((c) => c.read).length,
      unread: comments.filter((c) => !c.read).length,
    },
    comments,
  };
}

// ---------------------------------------------------------------------------
// Reply auf einen Kommentar (WRITE – der einzige schreibende Pfad des Moduls)
// ---------------------------------------------------------------------------

export const MAX_REPLY_TEXT = 2200;

export interface ReplyTargetLookup {
  found: boolean;
  /** media_id des Beitrags; null = Kommentar gefunden, aber nicht ableitbar. */
  mediaId: string | null;
  kind: CommentKind;
}

export interface ReplyRequest {
  mediaId: string;
  commentId: string;
  text: string;
}

export interface ReplyResponse {
  status: number;
  contentType: string;
  body: string;
}

export type PostReply = (page: Page, req: ReplyRequest) => Promise<ReplyResponse>;

export interface ReplyResult {
  /** comment_id des Kommentars, auf den antwortet wird. */
  repliedToCommentId: string;
  /** media_id des Beitrags. */
  mediaId: string;
  /** Abgesandter Text. */
  text: string;
  /** comment_id der neuen Antwort, sofern Instagram sie liefert. */
  replyCommentId: string | null;
  /** Zeitpunkt des Absendens (ISO-8601, UTC). */
  repliedAt: string;
}

/**
 * Liest die `media_id` aus `media_destination` (Query-String).
 * `comments_v2?media_id=…` (Posts) bzw. `clips_home?id=…` (Reels) /
 * `story_fullscreen?id=…` (Stories).
 */
export function mediaIdFromDestination(destination: string | undefined): string | null {
  if (!destination) return null;
  const qIndex = destination.indexOf('?');
  if (qIndex === -1) return null;
  const params = new URLSearchParams(destination.slice(qIndex + 1));
  return params.get('media_id') ?? params.get('id');
}

/**
 * Sucht den Reply-Ziel-Kommentar in der Inbox anhand seiner `comment_id`.
 *
 * - `found: false`                    → Kommentar ist nicht (mehr) in der Inbox
 * - `found: true, mediaId: null`      → Kommentar gefunden, aber es lässt sich
 *                                        keine media_id ableitbar (z. B. Story)
 * - `found: true, mediaId: string`    → Reply möglich
 *
 * `comment_like`-Einträge (story_type 13) tragen keine eigene `comment_id`
 * und werden deshalb nie gefunden.
 */
export function findReplyTarget(payload: unknown, commentId: string): ReplyTargetLookup {
  const p = payload as Record<string, unknown>;
  if (
    typeof p !== 'object' || p === null ||
    !Array.isArray(p.new_stories) ||
    !Array.isArray(p.old_stories)
  ) {
    throw new Error('inbox_shape_invalid');
  }
  const priority = Array.isArray(p.priority_stories) ? p.priority_stories : [];
  const buckets: unknown[] = [...p.new_stories, ...priority, ...p.old_stories];

  for (const raw of buckets) {
    if (typeof raw !== 'object' || raw === null) continue;
    const story = raw as Record<string, unknown>;
    const kind = typeof story.story_type === 'number' ? STORY_KINDS[story.story_type] : undefined;
    if (!kind || kind === 'comment_like') continue;
    const args = (story.args ?? {}) as Record<string, unknown>;
    if (typeof args.comment_id !== 'string' || args.comment_id !== commentId) continue;
    const destination =
      typeof args.media_destination === 'string' ? args.media_destination : undefined;
    return { found: true, mediaId: mediaIdFromDestination(destination), kind };
  }
  return { found: false, mediaId: null, kind: 'comment' };
}

// GraphQL-Mutation "Kommentar/Antwort erstellen" – so sendet die
// instagram.com-Web-UI selbst (via Capture-Sonde ermittelt, 25.11.2026;
// der alte Pfad /api/v1/comments/ antwortet mit HTML-404).
const GRAPHQL_PATH = '/api/graphql';
const REPLY_DOC_ID = '29086430320952860';
const REPLY_FRIENDLY_NAME = 'PolarisPostCommentInputRevampedMutation';
/** `x-asbd-id` der Web-UI (öffentlicher Wert, kein Geheimnis). */
const IG_ASB_ID = '359341';

/**
 * Liest die Session-Tokens, die die GraphQL-Mutation braucht.
 * Quellen (per Sonde verifiziert):
 *   fb_dtsg  → window.fb_dtsg (String)
 *   lsd      → ["LSD",[],{"token":…}] im HTML
 *   jazoest  → jazoest=NNNNN im HTML
 *   csrf     → csrftoken-Cookie
 * Werte werden NIE geloggt/retourniert – nur weiterverwendet.
 */
const READ_TOKENS_SCRIPT = String.raw`(() => {
  const html = document.documentElement.outerHTML;
  const lsdM = html.match(/\["LSD",\[\],\{"token":"([^"]+)"\}/);
  const jazM = html.match(/jazoest=(\d+)/);
  const csrfM = document.cookie.match(/(?:^|;\s*)csrftoken=([^;]+)/);
  return {
    fbDtsg: typeof window.fb_dtsg === 'string' ? window.fb_dtsg : null,
    lsd: lsdM ? lsdM[1] : null,
    jazoest: jazM ? jazM[1] : null,
    csrf: csrfM ? csrfM[1] : null,
  };
})()`;

interface PageTokens {
  fbDtsg: string | null;
  lsd: string | null;
  jazoest: string | null;
  csrf: string | null;
}

/**
 * Sendet eine Antwort an Instagram (WRITE) im Seitenkontext.
 *
 * Sendet die GraphQL-Mutation `PolarisPostCommentInputRevampedMutation`
 * (doc_id `29086430320952860`) mit `variables.data.comment_text`,
 * `media_id` und `replied_to_comment_id` (Zahl – so wie die Web-UI).
 * Session-Tokens werden pro Aufruf frisch aus dem Seitenkontext gelesen.
 * Alle Token-Werte bleiben im Seitenkontext – nie geloggt, nie in einer
 * Antwort zurückgegeben.
 *
 * Wirft `InboxFetchError`:
 *   409 browser_not_on_instagram – Seite ist nicht auf instagram.com
 *   409 session_not_authenticated – csrftoken/fb_dtsg/lsd/jazoest fehlen
 *   502 reply_post_failed        – Fetch schlug fehl
 * (Status/Body prüft die Route über `ensureReplyResponse`.)
 */
export const postReply: PostReply = async (page, req) => {
  if (!page.url().startsWith(IG_ORIGIN)) {
    throw new InboxFetchError(
      409,
      'browser_not_on_instagram',
      `page is not on ${IG_ORIGIN} (${page.url()})`,
    );
  }

  // WICHTIG (tsx/esbuild keepNames): evaluate-Ausdruck als String – kein
  // benannter/zugewiesener Funktionsausdruck im Seitenkontext.
  let tokens: PageTokens;
  try {
    tokens = (await page.evaluate(READ_TOKENS_SCRIPT)) as PageTokens;
  } catch (err) {
    throw new InboxFetchError(
      502,
      'reply_post_failed',
      err instanceof Error ? err.message : String(err),
    );
  }
  const missing = (
    [
      ['csrf', tokens.csrf],
      ['fb_dtsg', tokens.fbDtsg],
      ['lsd', tokens.lsd],
      ['jazoest', tokens.jazoest],
    ] as Array<[string, string | null]>
  )
    .filter(([, v]) => !v)
    .map(([k]) => k);
  if (missing.length > 0) {
    throw new InboxFetchError(
      409,
      'session_not_authenticated',
      `missing page tokens: ${missing.join(', ')}`,
    );
  }

  // replied_to_comment_id als Zahl (JSON) – exakt so wie die Web-UI;
  // comment_id-Werte sind numerische Strings.
  const commentIdNum = Number(req.commentId);
  if (!Number.isFinite(commentIdNum)) {
    throw new InboxFetchError(400, 'invalid_comment_id', 'commentId is not numeric');
  }
  const variables = JSON.stringify({
    data: {
      comment_text: req.text,
      media_id: req.mediaId,
      replied_to_comment_id: commentIdNum,
    },
    root_connections: [],
  });
  const form = new URLSearchParams({
    fb_dtsg: tokens.fbDtsg as string,
    lsd: tokens.lsd as string,
    jazoest: tokens.jazoest as string,
    fb_api_caller_class: 'RelayModern',
    fb_api_req_friendly_name: REPLY_FRIENDLY_NAME,
    server_timestamps: 'true',
    variables,
    doc_id: REPLY_DOC_ID,
  }).toString();

  const script = `fetch(${JSON.stringify(GRAPHQL_PATH)}, {
      method: 'POST',
      credentials: 'same-origin',
      headers: {
        'X-CSRFToken': ${JSON.stringify(tokens.csrf)},
        'X-IG-App-ID': ${JSON.stringify(IG_APP_ID)},
        'X-FB-Friendly-Name': ${JSON.stringify(REPLY_FRIENDLY_NAME)},
        'X-Asbd-Id': ${JSON.stringify(IG_ASB_ID)},
        'X-FB-LSD': ${JSON.stringify(tokens.lsd)},
        'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
      },
      body: ${JSON.stringify(form)},
    }).then(async r => ({
      status: r.status,
      contentType: r.headers.get('content-type') || '',
      body: await r.text(),
    }))`;

  try {
    return (await page.evaluate(script)) as ReplyResponse;
  } catch (err) {
    throw new InboxFetchError(
      502,
      'reply_post_failed',
      err instanceof Error ? err.message : String(err),
    );
  }
};

/** Kurzer Body-Ausschnitt für Logs (kein Token/Cookie darin erwartet). */
function snippet(body: string): string {
  return body.replace(/\s+/g, ' ').slice(0, 160);
}

/**
 * Prüft die Instagram-Antwort auf einen Reply und liefert die neue
 * `comment_id` (sofern vorhanden). Erwartet wird die GraphQL-Antwort des
 * `PolarisPostCommentInputRevampedMutation`-Endpunkts:
 *   Erfolg: `{"data":{"xig_comment_create":{…}}}`
 *   Fehler: `{"data":{…:null},"errors":[{"message":…}]}`
 * (content-type ist dort `text/javascript` – es wird der BODY geprüft,
 * nicht der content-type). Die frühere Web-API-Form (`status:"ok"/"fail"`)
 * wird weiterhin unterstützt (Fallback).
 *
 * Wirft `InboxFetchError`:
 *   409 session_not_authenticated (Login-/Challenge-Redirect o. ä.)
 *   429 instagram_rate_limited
 *   502 instagram_http_* / instagram_rejected
 */
export function ensureReplyResponse(res: ReplyResponse): { replyCommentId: string | null } {
  // Status ZUERST prüfen: ein HTML-404/500 darf nicht als
  // session_not_authenticated maskiert werden.
  if (res.status === 429) {
    throw new InboxFetchError(429, 'instagram_rate_limited', `reply responded with 429`);
  }
  if (res.status !== 200) {
    throw new InboxFetchError(
      502,
      `instagram_http_${res.status}`,
      `reply responded with ${res.status} ${res.contentType} (${snippet(res.body)})`,
    );
  }

  let payload: Record<string, unknown>;
  try {
    payload = JSON.parse(res.body) as Record<string, unknown>;
  } catch {
    // 200 + nicht-JSON: Redirect auf Login/Challenge o. ä.
    throw new InboxFetchError(
      409,
      'session_not_authenticated',
      `reply responded with ${res.contentType} (${snippet(res.body)})`,
    );
  }

  // --- GraphQL-Antwort (echter Endpunkt) ---
  if ('data' in payload || 'errors' in payload) {
    const errors = Array.isArray(payload.errors)
      ? (payload.errors as Array<Record<string, unknown>>)
      : [];
    const errText = errors
      .map((e) =>
        [e.summary, e.description, e.message]
          .filter((s): s is string => typeof s === 'string')
          .join(': '),
      )
      .filter((s) => s !== '')
      .join('; ');
    if (/login_required|checkpoint|challenge/i.test(errText)) {
      throw new InboxFetchError(409, 'session_not_authenticated', errText);
    }
    if (errors.length > 0) {
      throw new InboxFetchError(502, 'instagram_rejected', errText || 'reply was rejected');
    }
    return { replyCommentId: extractReplyCommentId(payload.data) };
  }

  // --- Fallback: frühere Web-API-Form (`status`/`message`) ---
  const message = typeof payload.message === 'string' ? payload.message : '';
  if (/login_required|checkpoint|challenge/i.test(message)) {
    throw new InboxFetchError(409, 'session_not_authenticated', message);
  }
  if (payload.status !== 'ok') {
    throw new InboxFetchError(502, 'instagram_rejected', message || 'reply was rejected');
  }

  const comment =
    typeof payload.comment === 'object' && payload.comment !== null
      ? (payload.comment as Record<string, unknown>)
      : null;
  return { replyCommentId: toIdString(comment?.pk ?? null) };
}

function toIdString(value: unknown): string | null {
  if (typeof value === 'string' && value !== '') return value;
  // ACHTUNG: Instagram-IDs überschreiten Number.MAX_SAFE_INTEGER – ein
  // numerischer Wert ist evtl. gerundet (die Web-UI sendet ihn genauso).
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  return null;
}

/**
 * Liest die comment_id aus der GraphQL-Erfolgs-Antwort.
 * Pfade sind defensiv abgefragt (Instagram ändert die Form häufig);
 * ohne Treffer → null (kein Fehler – die Antwort kam ja 200/ohne Errors).
 */
function extractReplyCommentId(data: unknown): string | null {
  if (typeof data !== 'object' || data === null) return null;
  const d = data as Record<string, unknown>;
  const created =
    (d.xig_comment_create as Record<string, unknown> | null | undefined) ??
    (d.comment_create as Record<string, unknown> | null | undefined) ??
    d;
  if (typeof created !== 'object' || created === null) return null;
  const c = created as Record<string, unknown>;

  const candidates: unknown[] = [
    c.pk,
    c.comment_id,
    typeof c.comment === 'object' && c.comment !== null
      ? (c.comment as Record<string, unknown>).pk
      : undefined,
    typeof c.comment === 'object' && c.comment !== null
      ? (c.comment as Record<string, unknown>).id
      : undefined,
    typeof c.created_comment === 'object' && c.created_comment !== null
      ? (c.created_comment as Record<string, unknown>).pk
      : undefined,
  ];
  for (const value of candidates) {
    const id = toIdString(value);
    if (id !== null) return id;
  }
  return null;
}
