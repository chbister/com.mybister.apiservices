import type { FastifyInstance } from 'fastify';

export function registerHealthRoutes(app: FastifyInstance): void {
  app.get('/health', async () => ({
    status: 'ok',
    service: 'browseric',
    uptimeSeconds: Math.round(process.uptime()),
    timestamp: Date.now(),
  }));
}
