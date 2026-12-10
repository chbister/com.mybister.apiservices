import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { WebSocket as WSClient } from 'ws';
import { loadConfig, type Config } from '../src/config.js';
import { buildApp, type AppContext } from '../src/server.js';

export const packageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address();
      const port = typeof address === 'object' && address ? address.port : 0;
      server.close(() => resolve(port));
    });
  });
}

export interface TestEnv {
  ctx: AppContext;
  config: Config;
  baseUrl: string;
  sessionDir: string;
  testPageUrl: string;
  close: () => Promise<void>;
}

/** Startet die App auf einem freien Port mit temp Session-Verzeichnis. */
export async function createTestApp(
  env: Record<string, string> = {},
  deps: import('../src/server.js').AppDeps = {},
): Promise<TestEnv> {
  const sessionDir = env.SESSION_DIRECTORY ?? fs.mkdtempSync(path.join(os.tmpdir(), 'browseric-test-'));
  const config = loadConfig({
    SESSION_DIRECTORY: sessionDir,
    LOG_LEVEL: 'silent',
    AUTH_TIMEOUT_SECONDS: '600',
    ...env,
  });
  const ctx = await buildApp(config, deps);
  await ctx.app.listen({ host: '127.0.0.1', port: 0 });
  const address = ctx.app.server.address();
  const port = typeof address === 'object' && address ? address.port : 0;
  const baseUrl = `http://127.0.0.1:${port}`;
  return {
    ctx,
    config,
    baseUrl,
    sessionDir,
    testPageUrl: `${baseUrl}/test.html`,
    close: async () => {
      await ctx.shutdown().catch(() => undefined);
      if (!env.SESSION_DIRECTORY) {
        fs.rmSync(sessionDir, { recursive: true, force: true });
      }
    },
  };
}

interface CloseInfo {
  code: number;
  reason: string;
}

/** WebSocket-Testclient mit Auto-Ack für Screencast-Frames. */
export class WsProbe {
  readonly messages: Record<string, unknown>[] = [];
  readonly frames: Record<string, unknown>[] = [];
  closeInfo: CloseInfo | null = null;
  private socket: WSClient;
  private closePromise: Promise<CloseInfo>;

  private constructor(socket: WSClient) {
    this.socket = socket;
    this.closePromise = new Promise((resolve) => {
      socket.on('close', (code: number, reason: Buffer) => {
        this.closeInfo = { code, reason: reason.toString() };
        resolve(this.closeInfo);
      });
    });
    socket.on('message', (raw: Buffer) => {
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(raw.toString());
      } catch {
        return;
      }
      this.messages.push(msg);
      if (msg.type === 'frame') {
        this.frames.push(msg);
        // Auto-Ack, damit die Pipeline weiterläuft.
        this.send({ type: 'ack', frameId: msg.id });
      }
    });
  }

  static async connect(
    baseUrl: string,
    opts: { origin?: string } = {},
  ): Promise<WsProbe> {
    const url = `${baseUrl.replace(/^http/, 'ws')}/browser/stream`;
    const socket = new WSClient(
      url,
      opts.origin ? { headers: { Origin: opts.origin } } : {},
    );
    // WICHTIG: Listener VOR dem open-Event registrieren – die Serverseite
    // kann Handshake-Antwort und erste Nachricht in einem TCP-Segment
    // liefern; dann würde "message" synchron vor dem Constructor feuern.
    const probe = new WsProbe(socket);
    await new Promise<void>((resolve, reject) => {
      socket.once('open', () => resolve());
      socket.once('error', reject);
    });
    return probe;
  }

  send(obj: unknown): void {
    this.socket.send(JSON.stringify(obj));
  }

  get isOpen(): boolean {
    return this.socket.readyState === WSClient.OPEN;
  }

  /** Beendet die Verbindung hart (simuliert Abbruch). */
  terminate(): void {
    try {
      this.socket.terminate();
    } catch {
      /* already closed */
    }
  }

  /** Sendet einen Rohstring (für ungültige-Nachricht-Tests). */
  sendRaw(data: string): void {
    this.socket.send(data);
  }

  /** Wartet auf eine Nachricht (Predicate), ab startIndex aufwärts. */
  async waitFor(
    predicate: (msg: Record<string, unknown>) => boolean,
    timeoutMs = 10_000,
    startIndex = 0,
  ): Promise<{ msg: Record<string, unknown>; index: number }> {
    const start = Date.now();
    let i = startIndex;
    for (;;) {
      while (i < this.messages.length) {
        const msg = this.messages[i];
        i += 1;
        if (predicate(msg)) return { msg, index: i };
      }
      if (Date.now() - start > timeoutMs) {
        throw new Error(
          `waitFor timeout (${timeoutMs}ms); received: ${this.messages.map((m) => m.type).join(', ')}`,
        );
      }
      await sleep(25);
    }
  }

  /** Wartet auf den n+1-ten Frame. */
  async waitForFrame(count = 1, timeoutMs = 10_000): Promise<Record<string, unknown>> {
    const start = Date.now();
    while (this.frames.length < count) {
      if (Date.now() - start > timeoutMs) {
        throw new Error(`waitForFrame(${count}) timeout; got ${this.frames.length}`);
      }
      await sleep(25);
    }
    return this.frames[count - 1];
  }

  async waitForClose(timeoutMs = 10_000): Promise<CloseInfo> {
    return Promise.race([
      this.closePromise,
      sleep(timeoutMs).then(() => {
        throw new Error('waitForClose timeout');
      }),
    ]);
  }

  close(): void {
    try {
      this.socket.close();
    } catch {
      /* already closed */
    }
  }
}

/** Kleiner JSON-Helper für fetch-Requests. */
export async function api(
  baseUrl: string,
  method: string,
  pathName: string,
  body?: unknown,
  headers: Record<string, string> = {},
): Promise<{ status: number; json: Record<string, unknown> }> {
  const hasBody = body !== undefined;
  const res = await fetch(`${baseUrl}${pathName}`, {
    method,
    headers: {
      ...(hasBody ? { 'Content-Type': 'application/json' } : {}),
      ...headers,
    },
    body: hasBody ? JSON.stringify(body) : undefined,
  });
  let json: Record<string, unknown> = {};
  try {
    json = (await res.json()) as Record<string, unknown>;
  } catch {
    /* leere Antwort */
  }
  return { status: res.status, json };
}
