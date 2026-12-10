import type { CDPSession } from 'playwright';
import type { WebSocket } from 'ws';
import { InputDispatcher, type InputMessage, type Viewport } from './browser-input.js';
import type { BrowserManager } from './browser-manager.js';

/**
 * Generische Browser-Streaming-Komponente (CDP-Screencast).
 *
 * - `Page.startScreencast` erzeugt JPEG-Frames, die per WebSocket an das
 *   Frontend übertragen werden.
 * - Jeder Frame muss vom Frontend per `ack` quittiert werden; erst dann
 *   wird er an CDP (`Page.screencastFrameAck`) quittiert.
 * - Backlog-Steuerung: es befindet sich immer nur ein Frame im Flug.
 *   Kommen Frames schneller als das Frontend sie zeichnen kann, werden
 *   sie verworfen (sofortiges CDP-Ack), statt eine unbegrenzte
 *   Warteschlange aufzubauen.
 * - Nur eine steuernde Verbindung ist gleichzeitig zugelassen.
 */

type SendFn = (data: string) => void;

interface PendingFrame {
  cdpSessionId: number;
  frameId: number;
}

export interface StreamStats {
  connected: boolean;
  framesSent: number;
  framesDropped: number;
  framesAckedByClient: number;
  screencastActive: boolean;
}

export class BrowserStream {
  private socket: WebSocket | null = null;
  private cdp: CDPSession | null = null;
  private pending: PendingFrame | null = null;
  private nextFrameId = 1;
  private screencastActive = false;
  private framesSent = 0;
  private framesDropped = 0;
  private framesAckedByClient = 0;
  private input: InputDispatcher | null = null;
  private readonly onFrame: (params: {
    sessionId: number;
    data: string;
    metadata: unknown;
  }) => void;
  private readonly onStopped = (): void => {
    this.handleBrowserStopped();
  };

  constructor(
    private readonly manager: BrowserManager,
    private readonly viewport: Viewport,
    private readonly quality: number,
    private readonly logger: { warn: (obj: unknown, msg?: string) => void; info: (obj: unknown, msg?: string) => void },
  ) {
    this.onFrame = (params) => this.handleFrame(params);
    this.manager.on('stopped', this.onStopped);
  }

  getStats(): StreamStats {
    return {
      connected: this.socket !== null && this.socket.readyState === this.socket.OPEN,
      framesSent: this.framesSent,
      framesDropped: this.framesDropped,
      framesAckedByClient: this.framesAckedByClient,
      screencastActive: this.screencastActive,
    };
  }

  /** Nimmmt eine neue steuernde Verbindung an (nur eine gleichzeitig). */
  async attach(socket: WebSocket, send: SendFn): Promise<{ ok: true } | { ok: false; reason: string }> {
    if (this.socket && this.socket.readyState !== this.socket.CLOSED) {
      return { ok: false, reason: 'another_controlling_connection_active' };
    }
    if (!this.manager.isRunning()) {
      return { ok: false, reason: 'browser_not_running' };
    }

    this.socket = socket;
    this.input = new InputDispatcher(
      {
        sendCDP: async (method, params) => {
          const cdp = this.cdp;
          if (!cdp) throw new Error('Screencast nicht aktiv');
          await cdp.send(method as never, params as never);
        },
      },
      this.viewport,
    );

    socket.on('message', (raw: Buffer | ArrayBuffer | Buffer[]) => {
      void this.handleClientMessage(raw, send);
    });
    socket.on('close', () => {
      this.detach(socket);
    });
    socket.on('error', () => {
      this.detach(socket);
    });

    try {
      await this.startScreencast();
    } catch (err) {
      this.socket = null;
      this.input = null;
      return {
        ok: false,
        reason: `screencast_start_failed: ${err instanceof Error ? err.message : String(err)}`,
      };
    }

    send(
      JSON.stringify({
        type: 'info',
        viewport: this.viewport,
        quality: this.quality,
      }),
    );
    return { ok: true };
  }

  private async startScreencast(): Promise<void> {
    // Reste einer vorherigen Verbindung sicher stoppen (Reconnect-Race).
    if (this.screencastActive) {
      await this.stopScreencast();
    }
    const cdp = await this.manager.getCdpSession();
    this.cdp = cdp;
    cdp.on('Page.screencastFrame', this.onFrame);
    await cdp.send('Page.startScreencast', {
      format: 'jpeg',
      quality: this.quality,
      maxWidth: this.viewport.width,
      maxHeight: this.viewport.height,
      everyNthFrame: 1,
    });
    this.screencastActive = true;
    this.nextFrameId = 1;
    this.pending = null;
  }

  private async stopScreencast(): Promise<void> {
    const cdp = this.cdp;
    this.screencastActive = false;
    this.pending = null;
    this.cdp = null;
    if (!cdp) return;
    cdp.off('Page.screencastFrame', this.onFrame);
    try {
      await cdp.send('Page.stopScreencast');
    } catch {
      /* Browser ist evtl. bereits geschlossen */
    }
  }

  private handleFrame(params: { sessionId: number; data: string; metadata: unknown }): void {
    const socket = this.socket;
    if (!socket || socket.readyState !== socket.OPEN) {
      this.ackCdp(params.sessionId);
      return;
    }

    // Backlog-Steuerung: nur ein Frame im Flug, sonst verwerfen.
    if (this.pending) {
      this.framesDropped += 1;
      this.ackCdp(params.sessionId);
      return;
    }

    const frameId = this.nextFrameId++;
    this.pending = { cdpSessionId: params.sessionId, frameId };
    this.framesSent += 1;

    const md = (params.metadata ?? {}) as Record<string, unknown>;
    try {
      socket.send(
        JSON.stringify({
          type: 'frame',
          id: frameId,
          data: params.data,
          metadata: {
            deviceWidth: md.deviceWidth,
            deviceHeight: md.deviceHeight,
            pageScaleFactor: md.pageScaleFactor,
            scrollOffsetX: md.scrollOffsetX,
            scrollOffsetY: md.scrollOffsetY,
          },
        }),
      );
    } catch (err) {
      this.logger.warn(
        { error: err instanceof Error ? err.message : String(err) },
        'frame send failed',
      );
      this.pending = null;
      this.ackCdp(params.sessionId);
    }
  }

  private ackCdp(sessionId: number): void {
    const cdp = this.cdp;
    if (!cdp) return;
    cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {
      /* Kontext evtl. geschlossen */
    });
  }

  private async handleClientMessage(raw: Buffer | ArrayBuffer | Buffer[], send: SendFn): Promise<void> {
    let msg: unknown;
    try {
      const text = Buffer.isBuffer(raw)
        ? raw.toString('utf8')
        : Array.isArray(raw)
          ? Buffer.concat(raw).toString('utf8')
          : Buffer.from(raw as ArrayBuffer).toString('utf8');
      msg = JSON.parse(text);
    } catch {
      send(JSON.stringify({ type: 'error', message: 'invalid_json' }));
      return;
    }

    const message = msg as { type?: string; frameId?: number } & Record<string, unknown>;

    try {
      switch (message.type) {
        case 'ack': {
          const frameId = typeof message.frameId === 'number' ? message.frameId : -1;
          if (this.pending && this.pending.frameId === frameId) {
            this.framesAckedByClient += 1;
            this.ackCdp(this.pending.cdpSessionId);
            this.pending = null;
          }
          break;
        }
        case 'mouse':
        case 'key':
        case 'text':
        case 'paste': {
          if (!this.input) {
            send(JSON.stringify({ type: 'error', message: 'stream_not_ready' }));
            return;
          }
          await this.input.dispatch(message as unknown as InputMessage);
          break;
        }
        default:
          send(JSON.stringify({ type: 'error', message: `unknown_message_type: ${String(message.type)}` }));
      }
    } catch (err) {
      // Technischer Fehler ohne Inhalte (keine Eingabe-Logging!)
      send(
        JSON.stringify({
          type: 'error',
          message: `input_dispatch_failed: ${err instanceof Error ? err.message : String(err)}`,
        }),
      );
    }
  }

  private detach(closingSocket?: WebSocket): void {
    // Nur abmelden, wenn noch dieselbe Verbindung aktiv ist
    // (Schutz gegen Race bei schnellem Reconnect).
    if (closingSocket && this.socket !== closingSocket) return;
    if (!this.socket) return;
    this.socket = null;
    this.input = null;
    void this.stopScreencast().catch(() => undefined);
  }

  private handleBrowserStopped(): void {
    const socket = this.socket;
    this.socket = null;
    this.input = null;
    this.screencastActive = false;
    this.pending = null;
    this.cdp = null;
    if (socket && socket.readyState === socket.OPEN) {
      try {
        socket.send(JSON.stringify({ type: 'closed', reason: 'browser_stopped' }));
        socket.close(1000, 'browser_stopped');
      } catch {
        /* Socket bereits weg */
      }
    }
  }

  async shutdown(): Promise<void> {
    this.manager.off('stopped', this.onStopped);
    const socket = this.socket;
    this.handleBrowserStopped();
    if (socket && socket.readyState === socket.OPEN) {
      try {
        socket.close(1001, 'server_shutdown');
      } catch {
        /* ignore */
      }
    }
    await this.stopScreencast();
  }
}
