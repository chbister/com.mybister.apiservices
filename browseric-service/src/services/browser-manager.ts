import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import path from 'node:path';
import { chromium, type BrowserContext, type CDPSession, type Page } from 'playwright';
import type { Config } from '../config.js';

export type BrowserState = 'stopped' | 'starting' | 'running' | 'error';

export interface BrowserStatus {
  state: BrowserState;
  url: string;
  viewport: { width: number; height: number };
  profileDirectory: string;
  error: string | null;
  startedAt: number | null;
}

/**
 * Verwaltet genau eine Chromium-Instanz mit persistentem Profil.
 *
 * - `start()` ist idempotent: gleichzeitige Aufrufe teilen sich denselben
 *   Startvorgang und erzeugen nie eine zweite Instanz.
 * - Ein Lockfile im Profilverzeichnis verhindert den Zugriff zweiter
 *   Node-Prozesse auf dasselbe Profil.
 */
export class BrowserManager extends EventEmitter {
  private context: BrowserContext | null = null;
  private page: Page | null = null;
  private cdpSession: CDPSession | null = null;
  private state: BrowserState = 'stopped';
  private error: string | null = null;
  private startedAt: number | null = null;
  private currentUrl = '';
  private startPromise: Promise<void> | null = null;
  private readonly lockFile: string;
  /** Anzahl gestarteter Chromium-Instanzen (Diagnose/Tests). */
  private launches = 0;

  constructor(private readonly config: Config) {
    super();
    this.lockFile = path.join(config.profileDirectory, '.profile.lock');
  }

  getLaunchCount(): number {
    return this.launches;
  }

  getStatus(): BrowserStatus {
    return {
      state: this.state,
      url: this.currentUrl,
      viewport: {
        width: this.config.viewportWidth,
        height: this.config.viewportHeight,
      },
      profileDirectory: this.config.profileDirectory,
      error: this.error,
      startedAt: this.startedAt,
    };
  }

  isRunning(): boolean {
    return this.state === 'running' && this.context !== null && !this.context.isClosed();
  }

  getPage(): Page | null {
    if (this.page && !this.page.isClosed()) return this.page;
    return null;
  }

  /** Startet Chromium (idempotent) und öffnet die Ziel-URL. */
  async start(targetUrl: string): Promise<{ reused: boolean }> {
    if (this.startPromise) {
      await this.startPromise;
      return { reused: true };
    }
    if (this.isRunning()) {
      return { reused: true };
    }

    this.startPromise = this.doStart(targetUrl);
    try {
      await this.startPromise;
      return { reused: false };
    } finally {
      this.startPromise = null;
    }
  }

  private async doStart(targetUrl: string): Promise<void> {
    this.state = 'starting';
    this.error = null;
    this.emit('status');

    try {
      this.assertProfileFree();
      fs.mkdirSync(this.config.profileDirectory, { recursive: true, mode: 0o700 });
      try {
        fs.chmodSync(this.config.profileDirectory, 0o700);
      } catch {
        /* chmod ist nice-to-have */
      }
      this.writeProfileLock();

      const context = await chromium.launchPersistentContext(this.config.profileDirectory, {
        headless: this.config.headless,
        viewport: {
          width: this.config.viewportWidth,
          height: this.config.viewportHeight,
        },
        deviceScaleFactor: 1,
      });
      this.launches += 1;
      this.context = context;

      context.on('close', () => {
        if (this.context === context) {
          this.handleExternalClose();
        }
      });

      let page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
      this.attachPageListeners(page);
      this.page = page;

      this.state = 'running';
      this.startedAt = Date.now();
      this.emit('status');

      await page.goto(targetUrl, { waitUntil: 'domcontentloaded', timeout: 45_000 });
      this.currentUrl = page.url();
      this.emit('url', this.currentUrl);
      this.emit('status');
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      this.error = message;
      this.state = 'error';
      await this.teardownContext();
      this.removeProfileLock();
      this.emit('status');
      throw err instanceof Error ? err : new Error(message);
    }
  }

  private attachPageListeners(page: Page): void {
    const onNavigate = () => {
      if (this.page === page && !page.isClosed()) {
        const url = page.url();
        if (url !== this.currentUrl) {
          this.currentUrl = url;
          this.emit('url', url);
        }
      }
    };
    page.on('framenavigated', (frame) => {
      if (frame === page.mainFrame()) onNavigate();
    });
    page.on('load', onNavigate);
    page.on('close', () => {
      if (this.page === page) {
        this.page = null;
        this.cdpSession = null;
      }
    });
  }

  /** CDP-Session der aktiven Seite (lazy, Cached). */
  async getCdpSession(): Promise<CDPSession> {
    const context = this.context;
    const page = this.page;
    if (!context || context.isClosed() || !page || page.isClosed()) {
      throw new Error('Browser läuft nicht');
    }
    if (this.cdpSession) return this.cdpSession;
    this.cdpSession = await context.newCDPSession(page);
    return this.cdpSession;
  }

  invalidateCdpSession(): void {
    this.cdpSession = null;
  }

  /** Beendet den Browser sauber und gibt das Profil frei. */
  async stop(reason = 'stopped'): Promise<void> {
    if (this.startPromise) {
      try {
        await this.startPromise;
      } catch {
        /* Startfehler ignorieren – wir wollen ohnehin beenden */
      }
    }
    const hadContext = this.context !== null;
    this.state = 'stopped';
    this.error = null;
    this.startedAt = null;
    this.currentUrl = '';
    this.emit('stopped', reason);
    await this.teardownContext();
    this.removeProfileLock();
    if (hadContext) this.emit('status');
  }

  private async teardownContext(): Promise<void> {
    const context = this.context;
    this.context = null;
    this.page = null;
    this.cdpSession = null;
    if (context && !context.isClosed()) {
      try {
        await context.close();
      } catch {
        /* Kontext war bereits geschlossen */
      }
    }
  }

  private handleExternalClose(): void {
    if (this.state === 'stopped') return;
    this.context = null;
    this.page = null;
    this.cdpSession = null;
    this.state = 'stopped';
    this.startedAt = null;
    this.currentUrl = '';
    this.removeProfileLock();
    this.emit('stopped', 'context-closed');
    this.emit('status');
  }

  // --- Profil-Lock (schützt vor zwei Chromium-Instanzen auf dem Profil) ---

  private assertProfileFree(): void {
    if (!fs.existsSync(this.lockFile)) return;
    const pid = Number.parseInt(fs.readFileSync(this.lockFile, 'utf8').trim(), 10);
    if (Number.isFinite(pid) && pid > 0 && isPidAlive(pid)) {
      throw new Error(
        `Browser-Profil wird bereits von Prozess ${pid} genutzt (${this.config.profileDirectory})`,
      );
    }
    fs.rmSync(this.lockFile, { force: true });
  }

  private writeProfileLock(): void {
    fs.writeFileSync(this.lockFile, String(process.pid), { mode: 0o600 });
  }

  private removeProfileLock(): void {
    try {
      if (fs.existsSync(this.lockFile)) {
        const pid = Number.parseInt(fs.readFileSync(this.lockFile, 'utf8').trim(), 10);
        if (pid === process.pid) fs.rmSync(this.lockFile, { force: true });
      }
    } catch {
      /* Lockfile-Räumen ist best effort */
    }
  }
}

function isPidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === 'EPERM';
  }
}
