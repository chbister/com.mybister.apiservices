import type { FastifyInstance } from 'fastify';
import type { BrowserManager } from '../services/browser-manager.js';
import type { BrowserStream } from '../services/browser-stream.js';
import { isOriginAllowed } from './auth.js';

export function registerBrowserRoutes(
  app: FastifyInstance,
  manager: BrowserManager,
  stream: BrowserStream,
): void {
  app.get('/browser/status', async () => {
    return {
      browser: manager.getStatus(),
      stream: stream.getStats(),
    };
  });

  app.get(
    '/browser/stream',
    { websocket: true },
    (socket: import('ws').WebSocket, req: import('fastify').FastifyRequest) => {
      if (!isOriginAllowed(req)) {
        socket.close(4403, 'origin_not_allowed');
        return;
      }

      const send = (data: string): void => {
        if (socket.readyState === socket.OPEN) socket.send(data);
      };

      void stream.attach(socket, send).then((result) => {
        if (!result.ok) {
          send(JSON.stringify({ type: 'error', message: result.reason }));
          // Kurz verzögern, damit die Fehlermeldung noch ankommt.
          setTimeout(() => {
            try {
              socket.close(4409, result.reason);
            } catch {
              /* already closed */
            }
          }, 50);
        }
      });
    },
  );
}
