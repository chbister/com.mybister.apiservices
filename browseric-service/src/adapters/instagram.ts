import type { BrowserContext, Page } from 'playwright';

/**
 * Instagram-spezifischer Adapter – kapselt ALLE Instagram-Erkennungen.
 *
 * Der Authentifizierungsstatus basiert nie auf einem einzelnen Indikator.
 * Geprüft werden:
 *   1. Vorhandensein relevanter Session-Cookies (nur Präsenz, nie Werte)
 *   2. Aktuelle URL (Login-/Challenge-Seiten ausgeschlossen)
 *   3. Sichtbarkeit authentifizierter UI-Elemente
 *   4. Abwesenheit eines Login-Formulars
 *   5. (verify) Erreichbarkeit einer authentifizierten Seite
 *
 * Ist die Lage mehrdeutig, wird NICHT als authentifiziert gemeldet.
 *
 * Es werden keine Stealth-, Fingerprint- oder Umgehungs-Mechanismen
 * eingesetzt. 2FA/CAPTCHA/Sicherheitsfragen werden manuell über die
 * interaktive Oberfläche durchlaufen.
 */

export type InstagramAuthState =
  | 'not_authenticated'
  | 'awaiting_login'
  | 'challenge_required'
  | 'authenticated'
  | 'session_expired';

export interface InstagramIndicators {
  /** Relevante Session-Cookies vorhanden (Werte werden nie weitergegeben). */
  sessionCookiesPresent: boolean;
  /** URL ist keine Login- und keine Challenge-Seite. */
  urlLooksAuthenticated: boolean;
  /** Authentifizierte Instagram-Elemente sichtbar. */
  authenticatedUiVisible: boolean;
  /** Kein Login-Formular sichtbar. */
  loginFormAbsent: boolean;
  /** Challenge-/2FA-/Sicherheitsseite erkannt. */
  challengeDetected: boolean;
  /** Seite vollständig geladen und auswertbar. */
  pageEvaluable: boolean;
}

export interface InstagramDetection {
  state: InstagramAuthState;
  indicators: InstagramIndicators;
  /** Anzahl der erfüllten positiven Indikatoren (ohne challenge/pageEvaluable). */
  positiveCount: number;
  /** Mindestanzahl für "authenticated". */
  requiredPositive: number;
  /** Kurze, technische Begründung – nie Cookie-Werte oder Eingaben. */
  reason: string;
  url: string;
  checkedAt: number;
}

const LOGIN_URL_PATTERNS = [
  /\/accounts\/login/,
  /\/accounts\/login\/two_factor/,
  /\/accounts\/onetap/,
];
const CHALLENGE_URL_PATTERNS = [
  /\/challenge\//,
  /\/accounts\/login\/challenge/,
  /\/checkpoint\//,
];
const AUTHENTICATED_URL_PATTERNS = [
  /\/direct\//,
  /\/explore\//,
  /\/reels\//,
  /\/notifications\//,
  /\/accounts\/activity/,
  /\/.+\//, // beliebige Unterseite (Profil etc.)
];

const REQUIRED_POSITIVE = 3;

/** Präsenz-Prüfung der Session-Cookies – Werte bleiben unangetastet. */
async function checkSessionCookies(context: BrowserContext): Promise<boolean> {
  try {
    const cookies = await context.cookies('https://www.instagram.com');
    const names = new Set(cookies.map((c) => c.name));
    // sessionid ist das zentrale Session-Cookie; csrftoken+ds_user_id stützen.
    return names.has('sessionid') && (names.has('csrftoken') || names.has('ds_user_id'));
  } catch {
    return false;
  }
}

interface PageSignals {
  loginFormAbsent: boolean;
  authenticatedUiVisible: boolean;
  challengeDetected: boolean;
  evaluable: boolean;
  /** Technische Fehlermeldung des Evaluate-Fehlers (keine Seitendaten). */
  error?: string;
}

/** DOM-Signalseite der aktiven Seite (read-only, keine Eingaben). */
async function readSignalsOnce(page: Page): Promise<PageSignals> {
  try {
    // WICHTIG: Innerhalb der Evaluate-Fürfung dürfen keine benannten
    // Funktionen oder Funktionszuweisungen vorkommen. Unter tsx (esbuild
    // keepNames) würden diese mit einem `__name`-Helfer umwickelt, der in
    // der serialisierten Funktion nicht existiert -> ReferenceError im
    // fernen Browser. Deshalb überall Inline-Ausdrücke.
    const signals = await page.evaluate(() => ({
      loginFormAbsent:
        document.querySelector('input[name="username"]') === null &&
        document.querySelector('input[name="password"]') === null &&
        document.querySelector('form[action*="/login"]') === null,
      authenticatedUiVisible:
        document.querySelector('svg[aria-label="Home"]') !== null ||
        document.querySelector('svg[aria-label="Direct"]') !== null ||
        document.querySelector('svg[aria-label="New post"]') !== null ||
        document.querySelector('a[href="/direct/inbox/"]') !== null ||
        document.querySelector('nav a[href="/explore/"]') !== null ||
        document.querySelector('main section article') !== null,
      challengeDetected:
        document.querySelector('input[name="verification_code"]') !== null ||
        document.querySelector('form[action*="challenge"]') !== null ||
        document.querySelector('[data-challenge-id]') !== null ||
        document.querySelector('input[name="security_code"]') !== null,
      evaluable: true,
    }));
    return signals;
  } catch (err) {
    return {
      loginFormAbsent: false,
      authenticatedUiVisible: false,
      challengeDetected: false,
      evaluable: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

async function readPageSignals(page: Page): Promise<PageSignals> {
  const first = await readSignalsOnce(page);
  if (first.evaluable) return first;
  // Einmaliger Retry: "Execution context was destroyed" tritt bei
  // parallelen Navigationen/Redirects transient auf.
  await new Promise((r) => setTimeout(r, 300));
  return readSignalsOnce(page);
}

/**
 * Prüft die aktuelle Seite auf Authentifizierung (mehrere Indikatoren).
 * Keine Navigation – nur Beobachtung der laufenden Seite.
 */
export async function detect(page: Page): Promise<InstagramDetection> {
  const url = page.url();
  const checkedAt = Date.now();

  const sessionCookiesPresent = await checkSessionCookies(page.context());
  const signals = await readPageSignals(page);

  const urlIsLogin = LOGIN_URL_PATTERNS.some((p) => p.test(url));
  const challengeFromUrl = CHALLENGE_URL_PATTERNS.some((p) => p.test(url));
  const urlLooksAuthenticated =
    signals.evaluable && !urlIsLogin && !challengeFromUrl && !url.endsWith('/accounts/login/');

  const challengeDetected = signals.challengeDetected || challengeFromUrl;

  const indicators: InstagramIndicators = {
    sessionCookiesPresent,
    urlLooksAuthenticated,
    authenticatedUiVisible: signals.authenticatedUiVisible,
    loginFormAbsent: signals.evaluable && signals.loginFormAbsent,
    challengeDetected,
    pageEvaluable: signals.evaluable,
  };

  if (!indicators.pageEvaluable) {
    return {
      state: 'awaiting_login',
      indicators,
      positiveCount: 0,
      requiredPositive: REQUIRED_POSITIVE,
      reason: signals.error
        ? `page_not_evaluable: ${signals.error}`
        : 'page_not_evaluable',
      url,
      checkedAt,
    };
  }

  if (challengeDetected) {
    return {
      state: 'challenge_required',
      indicators,
      positiveCount: countPositive(indicators),
      requiredPositive: REQUIRED_POSITIVE,
      reason: 'challenge_or_2fa_detected',
      url,
      checkedAt,
    };
  }

  const positiveCount = countPositive(indicators);

  // Authentifizierung nur bei Session-Cookies UND mindestens
  // REQUIRED_POSITIVE positiven Indikatoren (mehrere Quellen, nie nur URL).
  if (
    sessionCookiesPresent &&
    positiveCount >= REQUIRED_POSITIVE &&
    indicators.loginFormAbsent &&
    !urlIsLogin
  ) {
    return {
      state: 'authenticated',
      indicators,
      positiveCount,
      requiredPositive: REQUIRED_POSITIVE,
      reason: 'multiple_indicators_confirmed',
      url,
      checkedAt,
    };
  }

  if (sessionCookiesPresent && (urlIsLogin || !indicators.loginFormAbsent)) {
    // Cookies da, aber Login-Seite/Login-Formular sichtbar:
    // Session evtl. abgelaufen oder Instagram fordert erneuten Login an.
    return {
      state: 'session_expired',
      indicators,
      positiveCount,
      requiredPositive: REQUIRED_POSITIVE,
      reason: 'cookies_present_but_login_visible',
      url,
      checkedAt,
    };
  }

  return {
    state: 'not_authenticated',
    indicators,
    positiveCount,
    requiredPositive: REQUIRED_POSITIVE,
    reason: positiveCount > 0 ? 'insufficient_indicators' : 'no_indicators',
    url,
    checkedAt,
  };
}

function countPositive(ind: InstagramIndicators): number {
  let n = 0;
  if (ind.sessionCookiesPresent) n += 1;
  if (ind.urlLooksAuthenticated) n += 1;
  if (ind.authenticatedUiVisible) n += 1;
  if (ind.loginFormAbsent) n += 1;
  return n;
}

/**
 * Öffnet eine authentifizierte Seite im Kontext (für /auth/verify) und
 * prüft die Erreichbarkeit. `probeUrl` ist die Wurzel der Ziel-Origin
 * (bei Instagram: https://www.instagram.com/). Der Kontext wird vom
 * Aufrufer danach geschlossen.
 */
export async function verifyReachability(
  context: BrowserContext,
  probeUrl: string,
): Promise<{ reachable: boolean; detection: InstagramDetection | null; error?: string }> {
  try {
    const page = context.pages().find((p) => !p.isClosed()) ?? (await context.newPage());
    await page.goto(probeUrl, {
      waitUntil: 'domcontentloaded',
      timeout: 30_000,
    });
    // Kurz warten, bis die Seite gerendert hat.
    await page.waitForLoadState('networkidle', { timeout: 10_000 }).catch(() => undefined);
    const detection = await detect(page);
    const reachable =
      detection.state === 'authenticated' ||
      (detection.indicators.sessionCookiesPresent &&
        detection.indicators.loginFormAbsent &&
        !detection.indicators.challengeDetected);
    return { reachable, detection };
  } catch (err) {
    return {
      reachable: false,
      detection: null,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
