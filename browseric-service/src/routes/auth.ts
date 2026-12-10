import type { FastifyInstance, FastifyRequest } from 'fastify';
import type { SessionManager } from '../services/session-manager.js';

/**
 * Auth-Endpunkte. `POST /auth/start` akzeptiert optional eine `url`,
 * damit die generische Streaming-Komponente unabhängig von Instagram
 * mit der lokalen Testseite getestet werden kann (Standard: Instagram).
 */
export function registerAuthRoutes(app: FastifyInstance, session: SessionManager): void {
  app.get('/auth', async (_req, reply) => {
    return reply.sendFile('index.html');
  });

  app.post('/auth/start', async (req, reply) => {
    const body = (req.body ?? {}) as { url?: unknown };
    let url: string | undefined;
    if (typeof body.url === 'string' && body.url.length > 0) {
      try {
        const parsed = new URL(body.url);
        if (!['http:', 'https:'].includes(parsed.protocol)) {
          return reply.code(400).send({ error: 'invalid_url_scheme' });
        }
        url = parsed.toString();
      } catch {
        return reply.code(400).send({ error: 'invalid_url' });
      }
    }
    const report = await session.start(url);
    return reply.code(report.status === 'error' ? 500 : 200).send(report);
  });

  app.get('/auth/status', async () => session.getStatus());

  app.post('/auth/verify', async (req, reply) => {
    const body = (req.body ?? {}) as { probeUrl?: unknown };
    let probeUrl: string | undefined;
    if (typeof body.probeUrl === 'string' && body.probeUrl.length > 0) {
      try {
        const parsed = new URL(body.probeUrl);
        if (!['http:', 'https:'].includes(parsed.protocol)) {
          return reply.code(400).send({ error: 'invalid_url_scheme' });
        }
        probeUrl = parsed.toString();
      } catch {
        return reply.code(400).send({ error: 'invalid_url' });
      }
    }
    const report = await session.verify(probeUrl);
    return reply.code(report.status === 'error' ? 500 : 200).send(report);
  });

  app.post('/auth/finish', async () => session.finish());

  app.post('/auth/cancel', async () => session.cancel());

  app.delete('/auth/session', async (req, reply) => {
    const report = await session.deleteSession();
    if (!report.deleted) {
      return reply.code(409).send({ ...report, error: 'browser_still_running' });
    }
    return report;
  });
}

/** Prüft, ob ein Request von einer erlaubten Origin kommt (Anti-CSRF). */
export function isOriginAllowed(req: FastifyRequest): boolean {
  const origin = req.headers.origin;
  if (origin === undefined || origin === '') return true; // z. B. curl, Same-Origin-Navigation
  const host = req.headers.host;
  if (!host) return false;
  try {
    const originUrl = new URL(origin);
    return originUrl.host === host;
  } catch {
    return false;
  }
}
