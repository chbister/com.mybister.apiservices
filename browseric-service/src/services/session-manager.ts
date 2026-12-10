import type { Config } from '../config.js';
import {
  detect as instagramDetect,
  verifyReachability,
  type InstagramDetection,
} from '../adapters/instagram.js';
import type { BrowserManager } from './browser-manager.js';

/**
 * Verwaltet den Authentifizierungs-Status und die Lebenszyklus-Endpunkte
 * (/auth/*). Instagram-Details liegen ausschließlich im Adapter.
 */

export type AuthStatus =
  | 'not_authenticated'
  | 'starting'
  | 'awaiting_login'
  | 'challenge_required'
  | 'authenticated'
  | 'session_expired'
  | 'error';

export interface AuthStatusReport {
  status: AuthStatus;
  detection: InstagramDetection | null;
  error: string | null;
  startedAt: number | null;
  timeoutSeconds: number;
  browserRunning: boolean;
  url: string;
}

export class SessionManager {
  private status: AuthStatus = 'not_authenticated';
  private detection: InstagramDetection | null = null;
  private error: string | null = null;
  private startedAt: number | null = null;
  private pollTimer: NodeJS.Timeout | null = null;
  private timeoutTimer: NodeJS.Timeout | null = null;
  private operation = Promise.resolve();

  constructor(
    private readonly manager: BrowserManager,
    private readonly config: Config,
  ) {}

  getStatus(): AuthStatusReport {
    const browserStatus = this.manager.getStatus();
    return {
      status: this.status,
      detection: this.detection,
      error: this.error,
      startedAt: this.startedAt,
      timeoutSeconds: this.config.authTimeoutSeconds,
      browserRunning: this.manager.isRunning(),
      url: browserStatus.url,
    };
  }

  /**
   * Startet Chromium (idempotent) und öffnet die Login-URL.
   * Mehrfache Aufrufe erzeugen keine zweite Instanz.
   */
  async start(targetUrl?: string): Promise<AuthStatusReport> {
    return this.serialize(async () => {
      const url = targetUrl ?? this.config.loginUrl;
      if (this.manager.isRunning()) {
        // Bereits aktiv – nur Status beibehenden/abfragen.
        await this.refreshDetection();
        if (this.status === 'starting' || this.status === 'not_authenticated') {
          this.setStatus('awaiting_login');
        }
        return this.getStatus();
      }

      this.error = null;
      this.detection = null;
      this.startedAt = Date.now();
      this.setStatus('starting');

      try {
        await this.manager.start(url);
      } catch (err) {
        this.error = err instanceof Error ? err.message : String(err);
        this.setStatus('error');
        this.clearTimers();
        return this.getStatus();
      }

      this.setStatus('awaiting_login');
      this.armTimers();
      await this.refreshDetection();
      return this.getStatus();
    });
  }

  /**
   * Prüft die Session (lebend oder temporärer Kontext) und schließt ggf.
   * wieder. Die Probe-URL leitet sich von der Ziel-Origin ab
   * (Instagram-Standard, für Tests konfigurierbar).
   */
  async verify(probeUrl?: string): Promise<AuthStatusReport & { temporaryContextUsed: boolean }> {
    return this.serialize(async () => {
      let temporaryContextUsed = false;
      const probe = probeUrl ?? defaultProbeUrl(this.config.loginUrl);

      if (!this.manager.isRunning()) {
        // Temporär mit vorhandenem Profil starten, prüfen, sauber schließen.
        temporaryContextUsed = true;
        try {
          await this.manager.start(probe);
        } catch (err) {
          this.error = err instanceof Error ? err.message : String(err);
          this.setStatus('error');
          return { ...this.getStatus(), temporaryContextUsed };
        }
      }

      try {
        const page = this.manager.getPage();
        if (!page) throw new Error('Keine aktive Seite');
        const detection = await instagramDetect(page);
        this.applyDetection(detection);

        if (temporaryContextUsed) {
          // Zusätzlich: Erreichbarkeit der authentifizierten Seite prüfen.
          const context = page.context();
          const reach = await verifyReachability(context, probe);
          if (reach.detection) this.applyDetection(reach.detection);
          if (!reach.reachable && this.status === 'authenticated') {
            // Nicht eindeutig -> keine erfolgreiche Meldung.
            if (reach.error) {
              this.setStatus('error');
              this.error = reach.error;
            } else {
              this.setStatus('session_expired');
              this.error = 'authenticated_page_not_reachable';
            }
          }
          await this.manager.stop('verify-complete');
        } else {
          this.error = null;
        }
      } catch (err) {
        this.error = err instanceof Error ? err.message : String(err);
        if (temporaryContextUsed) await this.manager.stop('verify-error').catch(() => undefined);
        if (this.status !== 'error') this.setStatus('error');
      }

      return { ...this.getStatus(), temporaryContextUsed };
    });
  }

  /** Schließt den Browser sauber; Status bleibt erhalten. */
  async finish(): Promise<AuthStatusReport> {
    return this.serialize(async () => {
      if (this.manager.isRunning()) {
        await this.refreshDetection();
        await this.manager.stop('auth-finished');
      }
      this.clearTimers();
      if (this.status === 'starting' || this.status === 'awaiting_login') {
        this.setStatus(
          this.detection?.state === 'authenticated' ? 'authenticated' : 'not_authenticated',
        );
      } else if (this.status === 'challenge_required' && this.detection?.state === 'authenticated') {
        this.setStatus('authenticated');
      }
      return this.getStatus();
    });
  }

  /** Bricht ab: Browser schließen, Status zurücksetzen. */
  async cancel(): Promise<AuthStatusReport> {
    return this.serialize(async () => {
      if (this.manager.isRunning()) {
        await this.manager.stop('auth-cancelled');
      }
      this.clearTimers();
      this.detection = null;
      this.error = null;
      this.startedAt = null;
      this.setStatus('not_authenticated');
      return this.getStatus();
    });
  }

  /** Löscht das lokale Browser-Profil (Browser muss geschlossen sein). */
  async deleteSession(): Promise<AuthStatusReport & { deleted: boolean }> {
    return this.serialize(async () => {
      if (this.manager.isRunning()) {
        return { ...this.getStatus(), deleted: false };
      }
      const fs = await import('node:fs');
      const path = await import('node:path');
      const profile = this.config.profileDirectory;
      fs.rmSync(profile, { recursive: true, force: true });
      fs.mkdirSync(profile, { recursive: true, mode: 0o700 });
      try {
        fs.chmodSync(profile, 0o700);
      } catch {
        /* ignore */
      }
      this.clearTimers();
      this.detection = null;
      this.error = null;
      this.startedAt = null;
      this.setStatus('not_authenticated');
      return { ...this.getStatus(), deleted: true };
    });
  }

  /** Stoppt Timer (für Tests/Shutdown). */
  dispose(): void {
    this.clearTimers();
  }

  // --- interne Hilfe ---

  private setStatus(status: AuthStatus): void {
    this.status = status;
  }

  private applyDetection(detection: InstagramDetection): void {
    const previous = this.status;
    this.detection = detection;
    switch (detection.state) {
      case 'authenticated':
        this.setStatus('authenticated');
        this.error = null;
        break;
      case 'challenge_required':
        this.setStatus('challenge_required');
        break;
      case 'session_expired':
        this.setStatus('session_expired');
        break;
      case 'awaiting_login':
        this.setStatus('awaiting_login');
        break;
      case 'not_authenticated':
        // Während eines laufenden Login-Vorgangs bedeutet "keine
        // Indikatoren", dass der Nutzer noch auf der Login-Seite steht.
        if (
          previous === 'starting' ||
          previous === 'awaiting_login' ||
          previous === 'challenge_required'
        ) {
          this.setStatus('awaiting_login');
        } else {
          this.setStatus('not_authenticated');
        }
        break;
    }
  }

  private async refreshDetection(): Promise<void> {
    const page = this.manager.getPage();
    if (!page) return;
    try {
      const detection = await instagramDetect(page);
      this.applyDetection(detection);
    } catch {
      /* Seite evtl. zwischen Navigation – Status unverändert lassen */
    }
  }

  private armTimers(): void {
    this.clearTimers();
    this.pollTimer = setInterval(() => {
      void this.refreshDetection();
    }, 3_000);
    this.pollTimer.unref?.();

    this.timeoutTimer = setTimeout(
      () => {
        if (this.status === 'starting' || this.status === 'awaiting_login' || this.status === 'challenge_required') {
          this.error = `auth_timeout_after_${this.config.authTimeoutSeconds}s`;
          this.setStatus('error');
          this.clearTimers();
          void this.manager.stop('auth-timeout').catch(() => undefined);
        }
      },
      this.config.authTimeoutSeconds * 1_000,
    );
    this.timeoutTimer.unref?.();
  }

  private clearTimers(): void {
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
    if (this.timeoutTimer) {
      clearTimeout(this.timeoutTimer);
      this.timeoutTimer = null;
    }
  }

  /** Führt Operationen nacheinander aus (keine parallelen Statuswechsel). */
  private serialize<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.operation.then(fn, fn);
    this.operation = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }
}

/** Wurzel-URL der Ziel-Origin (z. B. https://www.instagram.com/). */
function defaultProbeUrl(targetUrl: string): string {
  try {
    const url = new URL(targetUrl);
    return `${url.origin}/`;
  } catch {
    return targetUrl;
  }
}
