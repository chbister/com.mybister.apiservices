import path from 'node:path';
import { fileURLToPath } from 'node:url';
import fastifyStatic from '@fastify/static';
import websocket from '@fastify/websocket';
import Fastify, { type FastifyInstance } from 'fastify';
import { loadConfig, type Config } from './config.js';
import { registerAuthRoutes, isOriginAllowed } from './routes/auth.js';
import { registerBrowserRoutes } from './routes/browser.js';
import { registerCommentsRoutes } from './routes/comments.js';
import { registerHealthRoutes } from './routes/health.js';
import { BrowserManager } from './services/browser-manager.js';
import { BrowserStream } from './services/browser-stream.js';
import { SessionManager } from './services/session-manager.js';

export interface AppContext {
  app: FastifyInstance;
  config: Config;
  manager: BrowserManager;
  session: SessionManager;
  stream: BrowserStream;
  shutdown: () => Promise<void>;
}

export interface AppDeps {
  /** Test-Hook: Inbox-Fetcher austauschen (sonst echter Seitenkontext-Fetch). */
  fetchInbox?: import('./adapters/instagram-comments.js').FetchInbox;
  /** Test-Hook: Reply-Poster austauschen (sonst echter Instagram-POST). */
  postReply?: import('./adapters/instagram-comments.js').PostReply;
}

export async function buildApp(
  config: Config = loadConfig(),
  deps: AppDeps = {},
): Promise<AppContext> {
  const app = Fastify({
    logger: { level: config.logLevel },
    // Keine CORS-Header – fremde Origins werden aktiv abgelehnt.
    disableRequestLogging: false,
  });

  const manager = new BrowserManager(config);
  const session = new SessionManager(manager, config);
  const stream = new BrowserStream(
    manager,
    { width: config.viewportWidth, height: config.viewportHeight },
    config.screencastQuality,
    app.log,
  );

  // --- Origin-Validierung für alle HTTP-Requests ---
  app.addHook('onRequest', async (req, reply) => {
    // WebSocket-Upgrade wird am Route-Handler geprüft.
    if (req.headers.upgrade?.toLowerCase() === 'websocket') return;
    if (!isOriginAllowed(req)) {
      await reply.code(403).send({ error: 'origin_not_allowed' });
    }
  });

  await app.register(fastifyStatic, {
    root: path.join(config.packageRoot, 'public'),
    prefix: '/',
    index: ['index.html'],
  });

  await app.register(websocket, {
    options: { maxPayload: 4 * 1024 * 1024 },
  });

  registerHealthRoutes(app);
  registerAuthRoutes(app, session);
  registerBrowserRoutes(app, manager, stream);
  registerCommentsRoutes(app, manager, deps.fetchInbox, deps.postReply);

  const shutdown = async (): Promise<void> => {
    app.log.info('shutting down');
    session.dispose();
    await stream.shutdown();
    await manager.stop('shutdown').catch(() => undefined);
    await app.close();
  };

  return { app, config, manager, session, stream, shutdown };
}

async function main(): Promise<void> {
  const context = await buildApp();
  const { app, config } = context;

  const closeAndExit = async (signal: string): Promise<void> => {
    app.log.info({ signal }, 'received signal, closing browser session');
    try {
      await context.shutdown();
    } finally {
      process.exit(0);
    }
  };

  process.once('SIGINT', () => void closeAndExit('SIGINT'));
  process.once('SIGTERM', () => void closeAndExit('SIGTERM'));

  await app.listen({ host: config.host, port: config.port });
  app.log.info(
    `browseric listening on http://${config.host}:${config.port}/auth (profile: ${config.profileDirectory})`,
  );
}

// Nur direkt ausgeführt starten (nicht beim Import in Tests).
const isDirectRun = (() => {
  if (!process.argv[1]) return false;
  try {
    return fileURLToPath(import.meta.url) === path.resolve(process.argv[1]);
  } catch {
    return false;
  }
})();
if (isDirectRun) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
