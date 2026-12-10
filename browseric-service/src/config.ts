import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * browseric – zentrale Konfiguration.
 *
 * Pfade in Umgebungsvariablen werden relativ zum Paketverzeichnis
 * aufgelöst, damit der Service unabhängig vom aktuellen Arbeitsverzeichnis
 * deterministisch startet.
 */

const packageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

/** Minimaler .env-Loader (keine externe Abhängigkeit). */
function loadDotEnv(): void {
  const file = path.join(packageRoot, '.env');
  if (!fs.existsSync(file)) return;
  for (const rawLine of fs.readFileSync(file, 'utf8').split('\n')) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim();
    let value = line.slice(eq + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    if (process.env[key] === undefined) process.env[key] = value;
  }
}

function envString(env: NodeJS.ProcessEnv, key: string, fallback: string): string {
  const value = env[key];
  return value !== undefined && value !== '' ? value : fallback;
}

function envInt(env: NodeJS.ProcessEnv, key: string, fallback: number): number {
  const value = env[key];
  if (value === undefined || value === '') return fallback;
  const parsed = Number.parseInt(value, 10);
  if (Number.isNaN(parsed)) {
    throw new Error(`Ungültiger Zahlenwert für ${key}: "${value}"`);
  }
  return parsed;
}

function envBool(env: NodeJS.ProcessEnv, key: string, fallback: boolean): boolean {
  const value = env[key];
  if (value === undefined || value === '') return fallback;
  return ['1', 'true', 'yes', 'on'].includes(value.toLowerCase());
}

export interface Config {
  host: string;
  port: number;
  headless: boolean;
  viewportWidth: number;
  viewportHeight: number;
  /** Wurzelverzeichnis der Browser-Profile. */
  sessionDirectory: string;
  /** Vollständiges Profilverzeichnis einzelner Session. */
  profileDirectory: string;
  screencastQuality: number;
  authTimeoutSeconds: number;
  logLevel: string;
  /** Ziel-URL des Interaktions-Login. */
  loginUrl: string;
  packageRoot: string;
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  loadDotEnv();

  const sessionDirectoryRaw = envString(env, 'SESSION_DIRECTORY', './data/sessions');
  const sessionDirectory = path.isAbsolute(sessionDirectoryRaw)
    ? sessionDirectoryRaw
    : path.resolve(packageRoot, sessionDirectoryRaw);

  return {
    host: envString(env, 'HOST', '127.0.0.1'),
    port: envInt(env, 'PORT', 3000),
    headless: envBool(env, 'BROWSER_HEADLESS', true),
    viewportWidth: envInt(env, 'BROWSER_VIEWPORT_WIDTH', 1280),
    viewportHeight: envInt(env, 'BROWSER_VIEWPORT_HEIGHT', 900),
    sessionDirectory,
    profileDirectory: path.join(sessionDirectory, 'default'),
    screencastQuality: Math.min(100, Math.max(1, envInt(env, 'SCREENCAST_QUALITY', 80))),
    authTimeoutSeconds: Math.max(1, envInt(env, 'AUTH_TIMEOUT_SECONDS', 600)),
    logLevel: envString(env, 'LOG_LEVEL', 'info'),
    loginUrl: 'https://www.instagram.com/accounts/login/',
    packageRoot,
  };
}
