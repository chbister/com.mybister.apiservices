import type { FastifyInstance } from 'fastify';
import type { Page } from 'playwright';
import {
  ensureReplyResponse,
  ensureUsableResponse,
  fetchInbox,
  findReplyTarget,
  InboxFetchError,
  MAX_REPLY_TEXT,
  parseComments,
  postReply,
  validateQuery,
  type CommentQuery,
  type CommentsResult,
  type FetchInbox,
  type PostReply,
  type ReplyResult,
} from '../adapters/instagram-comments.js';
import type { BrowserManager } from '../services/browser-manager.js';

/**
 * Kommentar-Endpunkte:
 *
 * GET  /comments       – liest Benachrichtigungen read-only aus der Inbox
 *                        Query: from/to (YYYY-MM-DD, lokal, ganztägig),
 *                               filter=all|read|unread
 *
 * POST /comments/reply – antwortet auf einen Kommentar (WRITE!)
 *                        Body: { commentId: string, text: string }
 *                        Ziel wird über die Inbox aufgelöst (comment_id →
 *                        media_id); nicht in der Inbox → 404.
 *
 * Fehler GET:
 *   400 invalid_from / invalid_to / invalid_range / invalid_filter
 *   409 browser_not_running | browser_not_on_instagram | session_not_authenticated
 *   502 instagram_http_* / inbox_fetch_failed / inbox_shape_invalid
 *
 * Fehler POST:
 *   400 invalid_comment_id / invalid_text / text_too_long
 *   404 comment_not_found
 *   409 browser_not_running | browser_not_on_instagram | session_not_authenticated
 *   422 unsupported_reply_target
 *   429 instagram_rate_limited
 *   502 instagram_http_* / instagram_rejected / reply_post_failed / inbox_*
 *
 * Beide Endpunkte steuern NICHT den Browser-Lebenszyklus. GET ruft nie
 * `inbox_seen` auf (kein Side-Effekt auf den Gelesen-Zustand); POST ist der
 * einzige schreibende Pfad und erzeugt einen echten Instagram-Kommentar.
 *
 * `fetchInbox` und `postReply` sind injizierbar (Tests).
 */
export function registerCommentsRoutes(
  app: FastifyInstance,
  manager: BrowserManager,
  fetchInboxImpl: FetchInbox = fetchInbox,
  postReplyImpl: PostReply = postReply,
): void {
  // Single-Flight-Guard: Inbox-Operationen (Scans UND Reply-Auflösungen)
  // laufen nacheinander, nie parallel – das verhindert doppelte
  // Inbox-Aufrufe und gleichzeitige Writes bei gleichzeitigen Requests.
  let inboxChain: Promise<unknown> = Promise.resolve();

  app.get('/comments', async (req, reply) => {
    const query = (req.query ?? {}) as Record<string, unknown>;
    const validated = validateQuery(query);
    if (!validated.ok) {
      return reply.code(400).send({ error: validated.error });
    }

    if (!manager.isRunning() || !manager.getPage()) {
      return reply.code(409).send({ error: 'browser_not_running' });
    }

    const page = manager.getPage() as Page;
    const params: CommentQuery = validated.query;

    const scan = (): Promise<CommentsResult> => doScan(page, params, fetchInboxImpl);
    const result = enqueue(inboxChain, scan);
    inboxChain = settle(result);

    try {
      return await result;
    } catch (err) {
      return sendCommentError(app, reply, err, 'comments scan');
    }
  });

  app.post('/comments/reply', async (req, reply) => {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const commentId = typeof body.commentId === 'string' ? body.commentId.trim() : '';
    const rawText = typeof body.text === 'string' ? body.text : '';

    // Validierung IMMER vor der Browser-Prüfung (400 schlägt 409).
    if (!commentId) {
      return reply.code(400).send({ error: 'invalid_comment_id' });
    }
    const text = rawText.trim();
    if (!text) {
      return reply.code(400).send({ error: 'invalid_text' });
    }
    if (text.length > MAX_REPLY_TEXT) {
      return reply.code(400).send({ error: 'text_too_long' });
    }

    if (!manager.isRunning() || !manager.getPage()) {
      return reply.code(409).send({ error: 'browser_not_running' });
    }

    const page = manager.getPage() as Page;
    const op = (): Promise<ReplyResult> =>
      doReply(page, commentId, text, fetchInboxImpl, postReplyImpl);
    const result = enqueue(inboxChain, op);
    inboxChain = settle(result);

    try {
      return await result;
    } catch (err) {
      return sendCommentError(app, reply, err, 'comments reply');
    }
  });
}

/** Hängt eine Operation an die Kette – auch bei vorherigen Fehlern. */
function enqueue<T>(chain: Promise<unknown>, op: () => Promise<T>): Promise<T> {
  return chain.then(op, op);
}

function settle(p: Promise<unknown>): Promise<unknown> {
  return p.then(
    () => undefined,
    () => undefined,
  );
}

/** Gemeinsame Fehlerabbildung für beide Endpunkte. */
function sendCommentError(
  app: FastifyInstance,
  reply: import('fastify').FastifyReply,
  err: unknown,
  context: string,
): import('fastify').FastifyReply | void {
  if (err instanceof InboxFetchError) {
    // message nennt z. B. ContentType/IG-Meldung – nie Cookies/Tokens.
    app.log.warn({ error: err.errorCode, message: err.message }, `${context} failed`);
    return reply.code(err.httpStatus).send({ error: err.errorCode });
  }
  const message = err instanceof Error ? err.message : String(err);
  if (message === 'inbox_shape_invalid') {
    app.log.warn('inbox returned unexpected shape');
    return reply.code(502).send({ error: 'inbox_shape_invalid' });
  }
  app.log.error({ err }, `${context} failed unexpectedly`);
  return reply.code(502).send({ error: context.includes('reply') ? 'reply_failed' : 'inbox_fetch_failed' });
}

async function doScan(
  page: Page,
  params: CommentQuery,
  fetchInboxImpl: FetchInbox,
): Promise<CommentsResult> {
  const res = await fetchInboxImpl(page);
  ensureUsableResponse(res);
  let payload: unknown;
  try {
    payload = JSON.parse(res.body) as unknown;
  } catch {
    throw new Error('inbox_shape_invalid');
  }
  return parseComments(payload, params);
}

async function doReply(
  page: Page,
  commentId: string,
  text: string,
  fetchInboxImpl: FetchInbox,
  postReplyImpl: PostReply,
): Promise<ReplyResult> {
  // 1. Ziel-Kommentar über die Inbox auflösen (comment_id → media_id).
  const inbox = await fetchInboxImpl(page);
  ensureUsableResponse(inbox);
  let payload: unknown;
  try {
    payload = JSON.parse(inbox.body) as unknown;
  } catch {
    throw new Error('inbox_shape_invalid');
  }

  const lookup = findReplyTarget(payload, commentId);
  if (!lookup.found) {
    throw new InboxFetchError(404, 'comment_not_found');
  }
  if (!lookup.mediaId) {
    throw new InboxFetchError(422, 'unsupported_reply_target');
  }

  // 2. Antwort absenden (WRITE).
  const res = await postReplyImpl(page, { mediaId: lookup.mediaId, commentId, text });
  const { replyCommentId } = ensureReplyResponse(res);

  return {
    repliedToCommentId: commentId,
    mediaId: lookup.mediaId,
    text,
    replyCommentId,
    repliedAt: new Date().toISOString(),
  };
}
