# browseric-service

MVP für **interaktive Browser-Authentifizierung**: Ein headless Chromium wird per
Playwright gestartet, dessen Oberfläche wird über **CDP-Screencast + WebSocket**
auf eine lokale Web-Seite gestreamt. Der Nutzer meldet sich **manuell** auf der
echten Instagram-Seite an – Zugangsdaten werden nie in eigene Formulare
eingetastet und nie gespeichert. Das Browser-Profil (Cookies, localStorage,
IndexedDB) bleibt über Neustarts des Services erhalten.

> **Scope (MVP):** Keine Multi-Accounts, keine Datenbank, keine automatischen
> Instagram-Interaktionen (Folgen, Likes, Kommentare am Stück), kein Graph API,
> kein GlitchTip, kein CI/CD. Ausnahme ist der explizite Reply-Endpunkt
> `POST /comments/reply` (ein Kommentar pro Aufruf, vom Nutzer ausgelöst).
> Docker/Traefik-Anbindung und API-Key-Auth für `/comments*` sind ergänzt
> (siehe „Docker & Traefik").

---

## Voraussetzungen

- **Node.js ≥ 22** (`node --version`)
- macOS/Linux/Windows (getestet auf macOS)
- Ausreichend Diskplatz für Chromium (~400 MB beim ersten `playwright install`)

## Installation

```bash
cd browseric-service
npm install
npx playwright install chromium
```

## Starten

```bash
npm run dev
```

Danach im Browser öffnen:

```
http://localhost:3100/auth
```

> **Hinweis Port:** Der Default-Port ist `3000` (`.env`/Umgebung). Auf dieser
> Maschine belegt OrbStack bereits `localhost:3000` (IPv6) – dort wurde der
> Dev-Server deshalb mit `PORT=3100 npm run dev` gestartet. Alternativ per
> IPv4 ansprechen: `http://127.0.0.1:3000/auth`.

Produktiv-Build:

```bash
npm run build   # tsc -> dist/
npm start       # node dist/server.js
```

Tests:

```bash
npm test        # vitest run (119 Tests)
npm run typecheck
```

## Docker & Traefik (analog zu den anderen Services)

Der Service ist wie die anderen Services des Repos in `docker-compose.yml`
eingebunden (Build-Kontext `./browseric-service`):

| Profil | Container | Routing | Auth |
| --- | --- | --- | --- |
| `dev` | `browseric-dev` (Image `browseric:local`, Quellen per `tsx watch`) | pfadbasiert `http://localhost/browseric/…` | **keine** (wie alle `*-dev`-Router) |
| `prod` | `browseric` (Image `ghcr.io/chbister/browseric:latest`) | `https://browseric.api.mybister.com/…` | `/comments` über `apikey-auth`-ForwardAuth (`X-API-Key` gegen `API_KEY`), UI (`/auth`, `/browser/*`) über **Traefik-BasicAuth** (`BROWSERIC_UI_USERS`), `/health` frei |
| `build` | `browseric-image-builder` | – | – |

- **`/comments`-Endpunkte sind über `apikey-auth` geschützt** – eigener
  Traefik-Router (`Host(...) && Path(/comments, /comments/reply)`, Priorität
  150) mit Middleware `apikey-auth`.
- **Die UI (`/auth`, `/browser/*`) hängt an Traefik-BasicAuth** (Router
  `browseric-ui`, Priorität 120, Middleware `browseric-basic-auth`). Grund:
  Die UI steuert die **einzige Instagram-Session** (Bildschirm-Stream +
  Tastatur, `auth/start`, `DELETE /auth/session`). Ohne Schutz könnte jeder,
  der die URL kennt, die Session ersetzen oder als eingeloggter Nutzer
  handeln. Zugangsdaten stehen als htpasswd-Zeile in `.env`
  (`BROWSERIC_UI_USERS=admin:$$apr1$$…` – `$$` ist docker-compose-Escape
  für `$`; erzeugen mit `openssl passwd -apr1`). Der Browser fragt die
  Zugangsdaten einmal ab und schickt sie dann auch auf `/browser/stream`.
- **`/health` bleibt frei** (eigener Router, Priorität 100).
- **Der Service selbst braucht kein `API_KEY`** – der Key-Check sitzt wie bei
  allen anderen Services ausschließlich im Traefik-ForwardAuth `apikey-auth`.
  Ohne gesetztes `API_KEY` (Dev) ist der Zugang offen; der In-Service-Code
  bleibt unverändert.
- **Session-Persistenz:** Volume `browseric-sessions` (`/data/sessions`,
  Prod) bzw. `browseric-dev-sessions` (Dev). Echte Cookies liegen nie im
  Image (`.dockerignore` schließt `data/` aus) und nie im Git-Workspace.
- Der Container bindet mit `HOST=0.0.0.0` (Service-Default ist `127.0.0.1`,
  sonst erreicht Traefik ihn nicht); intern nur `expose: 3000`, kein
  Host-Port-Mapping.

```bash
# Dev (nutzt das laufende traefik-dev):
docker compose --profile dev up -d browseric-dev
curl http://localhost/browseric/health

# Prod-Image bauen (Deploy-Runner nutzt ghcr.io/chbister/browseric:latest):
docker compose --profile build up browseric-image-builder
```

> ✅ **Docker lokal getestet** (25.11.2026): Image-Build (inkl. Chromium),
> Container-Start, `/health`, 400-/409-Fehlerpfade, Chromium-Start bis zur
> echten Instagram-Login-Seite (`awaiting_login`), `/comments` mit
> `409 session_not_authenticated` bei nicht eingeloggtem Container sowie das
> pfadbasierte Dev-Routing (`/browseric/…`) über das laufende `traefik-dev`.
> **Nicht getestet:** der Prod-ForwardAuth-Pfad
> (`browseric.api.mybister.com` + `apikey-auth`) – der braucht das deployte
> Traefik mit TLS und Domain; Tests gegen Prod-Domains sind hier
> ausgeschlossen.

## Konfiguration (Umgebungsvariablen)

| Variable | Default | Beschreibung |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind-Adresse (nur localhost) |
| `PORT` | `3000` | HTTP/WS-Port |
| `BROWSER_HEADLESS` | `true` | Chromium komplett headless |
| `BROWSER_VIEWPORT_WIDTH` | `1280` | Viewport-Breite des fernen Chromium |
| `BROWSER_VIEWPORT_HEIGHT` | `900` | Viewport-Höhe |
| `SESSION_DIRECTORY` | `./data/sessions` | Wurzel der Browser-Profile |
| `SCREENCAST_QUALITY` | `80` | JPEG-Qualität der Screencast-Frames (1–100) |
| `AUTH_TIMEOUT_SECONDS` | `600` | Timeout für den Authentifizierungsvorgang |
| `LOG_LEVEL` | `info` | Fastify-Log-Level (`silent` in Tests) |
| `LOGIN_URL` | – (intern `https://www.instagram.com/accounts/login/`) | Ziel-Login-URL |

Eine Vorlage liegt in `.env.example` (Kopie nach `.env` genügt; der Service
liest `.env` beim Start automatisch ein).

## REST-API

Alle Endpunkte sind auf localhost beschränkt; **fremde `Origin`-Header werden
mit `403 origin_not_allowed` abgelehnt** (Anti-CSRF). Requests ohne `Origin`
(z. B. `curl`) sind erlaubt.

> **Prod-Betrieb (Traefik):** Zusätzlich ist `GET /comments` +
> `POST /comments/reply` per ForwardAuth (`X-API-Key` gegen `API_KEY`)
> geschützt, die UI-Endpunkte (`/auth`, `/browser/*`) per BasicAuth –
> siehe Abschnitt „Docker & Traefik". Dev-Routing und der Betrieb ohne
> Compose brauchen keinen Key.

| Methode | Pfad | Beschreibung |
| --- | --- | --- |
| `GET` | `/health` | Service-Status |
| `GET` | `/auth` | Authentifizierungs-Oberfläche (HTML) |
| `POST` | `/auth/start` | Startet Chromium und öffnet die Login-URL. **Idempotent.** Optionaler Body: `{"url": "..."}` (Test-Hook, siehe „Test-Hooks") |
| `GET` | `/auth/status` | Statusreport (State, Detection, URL, Browser-Laufzeit) |
| `POST` | `/auth/verify` | Prüft die Session mit mehreren Indikatoren. Optionaler Body: `{"probeUrl": "..."}` (Test-Hook) |
| `POST` | `/auth/finish` | Schließt den Browser sauber (Status bleibt) |
| `POST` | `/auth/cancel` | Bricht ab, setzt den Status zurück |
| `DELETE` | `/auth/session` | Löscht das lokale Profil (`409`, solange der Browser läuft) |
| `GET` | `/browser/status` | Browser- und Stream-Statistik |
| `WS` | `/browser/stream` | Screencast-Stream + Eingabe-Steuerung |
| `GET` | `/comments` | Kommentar-Benachrichtigungen (read-only, siehe unten) |
| `POST` | `/comments/reply` | Antwort auf einen Kommentar (WRITE, erzeugt einen echten Instagram-Kommentar) |

### Auth-Status

```
not_authenticated → starting → awaiting_login → authenticated
                                  ↓
                        challenge_required / session_expired / error
```

`GET /auth/status` liefert u. a.:

```json
{
  "status": "awaiting_login",
  "detection": {
    "state": "authenticated",
    "indicators": {
      "sessionCookiesPresent": true,
      "urlLooksAuthenticated": true,
      "authenticatedUiVisible": true,
      "loginFormAbsent": true,
      "challengeDetected": false,
      "pageEvaluable": true
    },
    "positiveCount": 4,
    "requiredPositive": 3,
    "reason": "multiple_indicators_confirmed"
  },
  "error": null,
  "browserRunning": true,
  "url": "https://www.instagram.com/..."
}
```

**Erkennungslogik (mehrere Indikatoren, nie einer allein):**

1. Session-Cookies vorhanden (`sessionid` + `csrftoken`/`ds_user_id`) – nur
   Präsenz, Werte werden nie weitergegeben oder geloggt.
2. URL ist keine Login-/Challenge-Seite.
3. Authentifizierte UI-Elemente sichtbar (z. B. Direct-Link, Feed-Artikel).
4. Kein Login-Formular sichtbar.
5. (bei `verify`) Erreichbarkeit einer authentifizierten Seite.

Erst wenn die Cookies **und** ≥ 3 positive Indikatoren vorliegen und kein
Login/Challenge sichtbar ist, wird `authenticated` gemeldet. Ist die Lage
mehrdeutig, wird **nie** Erfolg gemeldet. 2FA/CAPTCHA werden manuell über die
Oberfläche durchlaufen – es gibt keinen Umgehungs-Mechanismus.

## `GET /comments` – Kommentar-Benachrichtigungen

Liest Kommentar-Benachrichtigungen **read-only** aus der Instagram-News-Inbox
(`GET /api/v1/news/inbox/`, per `fetch` im angemeldeten Seitenkontext). Es wird
**nie `inbox_seen` aufgerufen** – der Gelesen-Zustand des Kontos bleibt unberührt.

### Query-Parameter

| Parameter | Typ | Default | Beschreibung |
| --- | --- | --- | --- |
| `from` | `YYYY-MM-DD` | – (unbegrenzt) | Startdatum, lokal, ganztägig, inklusive |
| `to` | `YYYY-MM-DD` | – (unbegrenzt) | Enddatum, lokal, ganztägig, inklusive |
| `filter` | `all` \| `read` \| `unread` | `all` | Read/Unread-Filter |

```bash
curl "http://127.0.0.1:3100/comments?from=2026-11-01&to=2026-11-25&filter=unread"
```

### Antwort

```json
{
  "requestedAt": "2026-11-25T10:22:25.627Z",
  "params": { "from": "2026-11-01", "to": "2026-11-25", "filter": "unread" },
  "source": {
    "endpoint": "/api/v1/news/inbox/?exact_count=true&fetch_before=50&…",
    "fetchedAt": "2026-11-25T10:22:25.627Z",
    "isLastPage": true
  },
  "counts": { "scanned": 83, "comments": 10, "matched": 6, "read": 6, "unread": 0 },
  "comments": [
    {
      "kind": "comment",
      "commentator": "afmr77",
      "commentText": "Was? Freiburg ohne hallo? Ja hallo!",
      "notificationText": "afmr77 commented: Was? Freiburg ohne hallo? Ja hallo!",
      "commentedAt": "2026-11-24T21:20:46.186Z",
      "read": true,
      "commentId": "18101961395662499",
      "target": {
        "type": "post",
        "shortcode": "DgIpggziqtc",
        "url": "https://www.instagram.com/p/DgIpggziqtc/c/18101961395662499/"
      }
    }
  ]
}
```

Felder pro Kommentar:

- **Ort des Kommentars** = `target` – Verweis auf den Beitrag:
  `type` (`post` | `reel` | `story` | `unknown`), `shortcode` und `url`
  (`/p/SC/c/CID/` für Posts, `/reel/SC/` für Reels; Stories haben keinen
  Permalink → `url: null`).
- `commentator` (Profil-Name), `commentedAt` (ISO-8601, UTC), `commentText`
  (eigentlicher Kommentar; `null` z. B. bei Foto-Kommentaren ohne Text),
  `notificationText` (vollständiger Inbox-Text), `read` (`false` = ungelesen),
  `kind` (`comment` | `comment_like` | `reply`).
- Sortierung: **neueste zuerst**.

`counts` ist **vor** dem Read/Unread-Filter identisch (`scanned` = alle
Inbox-Einträge, `comments` = Kommentar-Einträge) und `matched`/`read`/`unread`
bezogen auf die Treffer nach allen Filtern.

### Read/Unread-Semantik (live verifiziert, 25.11.2026)

Quelle sind die seiten-internen Inbox-Felder:

- `new_stories` + `priority_stories` → **ungelesen**
- `old_stories` → **gelesen**

Verifiziert an einem echten, neuen Kommentar: er lag in `new_stories`
(`counts.comments = 1`); nach dem Lesen im Browser wanderte derselbe Eintrag
nach `old_stories` (`counts.comments = 0`), Gesamtzahl konstant. Der reine
`GET /api/v1/news/inbox/`-Abruf hat **keinen** Nebenwirkung – `inbox_seen`
(feiert nur beim Öffnen des Benachrichtigungs-Panels) wird nie aufgerufen.

### Kommentar-Art (`story_type`-Mapping)

| `story_type` | `kind` | Bedeutung |
| --- | --- | --- |
| `12` | `comment` | Kommentar zum eigenen Beitrag/Story |
| `13` | `comment_like` | Like auf den eigenen Kommentar |
| `109` | `reply` | Antwort auf den eigenen Kommentar |

Alle anderen `story_type`-Werte (Post-Likes, Follows, …) werden ignoriert.

### Fehler

| Status | `error` | Bedingung |
| --- | --- | --- |
| `400` | `invalid_from` / `invalid_to` / `invalid_range` / `invalid_filter` | Parameter ungültig (wird **vor** der Browser-Prüfung geprüft) |
| `409` | `browser_not_running` | Browser nicht gestartet – Endpoint steuert den Lebenszyklus **nicht**, erst `POST /auth/start` ausführen |
| `409` | `browser_not_on_instagram` | Seite zeigt nicht auf `instagram.com` |
| `409` | `session_not_authenticated` | Inbox antwortet nicht mit JSON (Login-Redirect) |
| `502` | `instagram_http_*`, `inbox_fetch_failed`, `inbox_shape_invalid` | Instagram-/Struktur-Fehler |

Parallele Inbox-Operationen (Scans **und** Reply-Auflösungen) laufen über
einen Single-Flight-Guard seriell – nie zwei Inbox-Aufrufe oder Writes
gleichzeitig.

### Antwort auf Kommentar – `POST /comments/reply`

```bash
curl -X POST http://127.0.0.1:3100/comments/reply \
  -H 'Content-Type: application/json' \
  -d '{"commentId": "18101961395662499", "text": "Danke fürs Feedback!"}'
```

| Body-Feld | Pflicht | Beschreibung |
| --- | --- | --- |
| `commentId` | ja | `commentId` eines Eintrags aus `GET /comments` (Zielkommentar) |
| `text` | ja | Antworttext (wird getrimmt, max. 2200 Zeichen) |

Ablauf: Der Endpunkt ruft die Inbox auf, löst `commentId` über `comment_id`
zur `media_id` des Beitrags auf und sendet dann einen **echten**
Instagram-Kommentar als GraphQL-Mutation `POST /api/graphql`
(`PolarisPostCommentInputRevampedMutation`, `doc_id 29086430320952860`) im
angemeldeten Seitenkontext ab – mit frisch gelesenen Session-Tokens
(`fb_dtsg`, `lsd`, `jazoest`, `csrftoken`; nie geloggt). Antwort (200):

```json
{
  "repliedToCommentId": "18101961395662499",
  "mediaId": "4037659620092324700",
  "text": "Danke fürs Feedback!",
  "replyCommentId": "1840000000000000000",
  "repliedAt": "2026-11-25T12:00:00.000Z"
}
```

Fehler:

| Status | `error` | Bedingung |
| --- | --- | --- |
| `400` | `invalid_comment_id` / `invalid_text` / `text_too_long` | Body ungültig (vor der Browser-Prüfung) |
| `404` | `comment_not_found` | Kommentar ist nicht (mehr) in der Inbox (nur erste Seite, `fetch_before=50`) |
| `409` | `browser_not_running` / `browser_not_on_instagram` / `session_not_authenticated` | wie `GET /comments` |
| `422` | `unsupported_reply_target` | `media_id` nicht ableitbar (z. B. Story-Verweis) |
| `429` | `instagram_rate_limited` | Instagram drosselt |
| `502` | `instagram_http_*` / `instagram_rejected` / `reply_post_failed` | Instagram abgelehnt oder Fetch fehlgeschlagen |

Einschränkungen des Reply-Pfads:

- **Nur Kommentare mit `comment_id`** (Art `comment`/`reply`) sind replybar;
  `comment_like`-Einträge (Like auf den eigenen Kommentar) tragen keine
  eigene `comment_id` und werden nie gefunden.
- Das Ziel muss in der **ersten Inbox-Seite** liegen.
- Der Reply markiert nichts als gelesen und ruft nie `inbox_seen` auf.
- **Absendeweg live verifiziert** (25.11.2026): echte GraphQL-Mutationen
  über den browseric-dev-Container erzeugten kommentare (`xig_comment_create`
  mit neuer `pk`). Der manuelle Bruno-Live-Test (`_bruno/browseric/comments
  reply`) läuft weiterhin ohne Automatisierung.

### Bruno-Requests

Kompletter Request-Satz in `_bruno/browseric/` (Umgebungen `local` =
`http://browseric-dev.commybisterapiservices.orb.local` – browseric-dev-
Container, `api.mybister.com` = `https://browseric.api.mybister.com`):
`health`, `auth start`, `auth status`, `comments list`, `comments reply`.
Getestet mit `npx @usebruno/cli@4.3.0` (4 Requests, 11/11 Tests grün,
25.11.2026); `comments reply` dort bewusst manuell.

## WebSocket-Protokoll (`/browser/stream`)

- **Nur eine steuernde Verbindung** gleichzeitig. Eine zweite wird mit
  Fehlermeldung und Close-Code **`4409`** abgewiesen; fremder `Origin` →
  **`4403`**.
- Beim Verbinden sendet der Server zuerst:

```json
{ "type": "info", "viewport": { "width": 1280, "height": 900 }, "quality": 80 }
```

- Frames (JPEG-Basis64) – **der Client muss jeden Frame quittieren**:

```json
{ "type": "frame", "id": 42, "data": "/9j/4AAQ...", "metadata": { "deviceWidth": 1280, "deviceHeight": 900 } }
```

```json
{ "type": "ack", "frameId": 42 }
```

Backpressure: Es befindet sich immer **genau ein Frame im Flug**. Kommen mehr
Frames an, als der Client quittiert, werden sie verworfen (sofortiges
CDP-Ack) – die Warteschlange bleibt bounded, das Frontend hängt nie durch.

- Eingaben (Koordinaten sind **relativ zur Canvas-Darstellung**, das Backend
  rechnet auf den echten Viewport um):

```json
{ "type": "mouse", "event": "mouseMoved|mousePressed|mouseReleased|mouseWheel",
  "x": 640, "y": 450, "canvasWidth": 1280, "canvasHeight": 900,
  "button": "left", "buttons": 1, "clickCount": 1, "deltaX": 0, "deltaY": 0, "modifiers": 0 }

{ "type": "key", "action": "down|up", "key": "ä", "code": "KeyA",
  "modifiers": 0, "text": "ä", "windowsVirtualKeyCode": 228 }

{ "type": "paste", "text": "Text aus der Zwischenablage" }
```

- Weitere Nachrichten vom Server: `{"type":"error","message":"..."}`,
  `{"type":"closed","reason":"browser_stopped"}`.
- Fehlercodes: `invalid_json`, `unknown_message_type: …`,
  `another_controlling_connection_active`, `browser_not_running`,
  `stream_not_ready`, `input_dispatch_failed: …`.

**Tastatur-Regeln (keine Doppelverarbeitung):** druckbare Zeichen werden als
Key-Event **mit** `text` gesendet, Sondertasten als `rawKeyDown` **ohne**
`text`, Paste ausschließlich als `Input.insertText`. Nie beides für denselben
Tastendruck.

## Manueller Login-Test (durch dich auszuführen)

1. Service starten: `npm run dev`
2. `http://localhost:3100/auth` öffnen.
3. **„Authentifizierung starten"** – Chromium öffnet
   `https://www.instagram.com/accounts/login/`.
4. Im Stream die echten Zugangsdaten direkt auf der Instagram-Seite eingeben.
   2FA/CAPTCHA erscheinen als `challenge_required` und werden manuell gelöst.
5. Der Status wechselt automatisch zu `authenticated` (Polling alle 3 s).
   Bei Zweifel **„Session überprüfen"** klicken.
6. **„Authentifizierung abschließen"** schließt den Browser sauber.
7. Service beenden und neu starten (`Ctrl+C`, `npm run dev`), dann erneut
   **„Session überprüfen"** – die Session muss weiterhin `authenticated`
   melden (Profil-Persistenz).

> ✅ **Manueller Instagram-Login erfolgreich getestet** (25.11.2026):
> Login über die gestreamte Oberfläche funktioniert, die Status-Erkennung
> meldet `authenticated` (`multiple_indicators_confirmed`, 4/4 Indikatoren),
> und die Session überlebt einen vollständigen Neustart des Services
> (echte, persistente Instagram-Cookies im Profil). Die automatischen
> Tests laufen weiterhin nur gegen lokale Fixture-Seiten und erfundene
> Cookies.

## Persistenz-Test (automatisiert)

```bash
npm test -- tests/persistence.test.ts
```

- Teil 1: Zwei getrennte Node-Prozesse schreiben bzw. lesen `localStorage`
  und Cookies aus demselben Profil.
- Teil 2: Der Service startet zweimal mit gleichem `SESSION_DIRECTORY`;
  `verify` meldet nach dem Neustart weiterhin `authenticated`.

## Automatische Tests

```bash
npm test
```

119 Tests in 10 Dateien:

| Datei | Inhalt |
| --- | --- |
| `tests/input.test.ts` | Koordinaten-Mapping, Wheel-Delta, Key-Codes, keine Doppelverarbeitung |
| `tests/rest.test.ts` | Alle REST-Endpunkte, Validierung, Origin-Schutz |
| `tests/lifecycle.test.ts` | Browser-Start/Stop, Idempotenz, Profilrechte, Lockfile, Löschen |
| `tests/stream.test.ts` | Frames, Klick/Doppelklick, Tastatur inkl. Umlaute, Paste, Scroll, Single-Controller, Reconnect, Origin |
| `tests/session.test.ts` | Statusmaschine an Fixture-Seiten, Timeout |
| `tests/concurrent.test.ts` | Parallele REST/WS-Last, Rennen um den Controller |
| `tests/persistence.test.ts` | Profil über Prozessneustarts |
| `tests/comments.test.ts` | `/comments`-Validierung, `parseComments` an der Inbox-Fixture (Zeitraum, Read/Unread, `story_type`-Mapping, Ort des Kommentars, Metadaten), 409 ohne Browser |
| `tests/comments-route.test.ts` | `/comments` mit laufendem Browser + injiziertem Inbox-Fetcher, Single-Scan-Guard, 409/502-Fehlerpfade |
| `tests/reply.test.ts` | `POST /comments/reply`: Validierung (400 vor 409), Reply-Ziel-Auflösung (`findReplyTarget`/`media_id`), Single-Flight über Scans + Writes, 404/422/429/409/502-Fehlerpfade, URL-Guard des echten Posters |

Test-Hooks (nur für Tests, erweitern die öffentliche API):

- `POST /auth/start {"url": "..."}` – öffnet eine lokale Testseite statt
  Instagram.
- `POST /auth/verify {"probeUrl": "..."}` – prüft gegen eine lokale
  Fixture-URL statt `https://www.instagram.com/`.

Fixtures: `public/test.html` (Interaktions-Testseite) und
`public/fixtures/*.html` (gebaute Instagram-Ansichten, keine echten Daten).
Fixture für `/comments`: `tests/fixtures/news-inbox.json` (synthetisch, 10
Stories → 9 Kommentare: 3 unread, 6 read; Zeitstempel mittags UTC für
Zeitzonen-Robustheit).

Dev-Sonden (`scripts/probe-*.ts`, nur gegen `127.0.0.1` mit gestopptem
Browser nutzbar – sie starten ihren eigenen Browser-Kontext):
`probe-unread.ts` (Inbox-Abgleich `new`/`old`/`priority`, optional `--seen`)
sowie `probe-notifications{,2,3,4,5}.ts` (Struktur-Exploration der
Benachrichtigungs-Seite). Referenzdaten aus der Exploration liegen unter
`.debug/` (gitignored, echte Daten – nie committen).

## Grenzen und Einschränkungen (wichtig)

1. **Status-Erkennung gegen die echte Instagram-Seite ist manuell getestet**
   (25.11.2026): Login, `authenticated`-Meldung und Persistenz über
   Neustarts funktionieren. Automatisierte Tests decken weiterhin nur
   lokale Fixtures ab – Instagram-Änderungen (Selektoren/Struktur) können
   die Erkennung brechen.
2. **Nur persistente Cookies überstehen Neustarts.** Chromium schreibt
   Cookies ohne Ablaufdatum (`session`-Cookies) nicht ins Profil. Instagrams
   Session-Cookies sind persistent – der echte Login hat einen
   Prozessneustart überlebt. Setzt ein anderer Anbieter nur Session-Cookies,
   geht die Session beim Neustart verloren.
3. **Nur eine steuernde WS-Verbindung** und **nur ein Chromium-Prozess** pro
   Profil (Lockfile verhindert parallele Instanzen).
4. **Profil darf nie in Git** (`.gitignore` schließt `data/` aus), Verzeichnis
   wird mit `0700` angelegt.
5. **Koordinaten-Skalierung** setzt ein lineares Canvas-/Viewport-Verhältnis
   voraus (gleiche Seitenverhältnisse) – bei stark abweichenden Formaten kann
   es minimal abweichen.
6. **Screencast-Frames sind JPEG** – keine pixelgenaue Darstellung, aber für
   Login-Oberflächen ausreichend.
7. **Kein Stealth/Fingerprinting/Bot-Bypass** – die Software ist bewusst
   transparent; Instagram kann die Session jederzeit ablehnen
   (`session_expired`/`challenge_required`).
8. **Test-Hooks `url`/`probeUrl`** erlauben beliebige http(s)-Ziele im
   Request-Body – für das MVP akzeptiert (localhost-Service), vor einem
   produktiven Einsatz einschränken.
9. **Kein automatischer Reconnect-Backoff** – das Frontend verbindet sich bei
   Tab-Reload automatisch neu, die Session des Remot-Browsers bleibt davon
   unberührt.
10. **`verify` ohne laufenden Browser** startet kurz einen temporären
    Kontext mit demselben Profil und schließt ihn wieder.
11. **`/comments` liest nur die erste Inbox-Seite** (`fetch_before=50`;
    `source.isLastPage` meldet, ob es ältere Einträge gibt). Eine Pagination
    ist nicht implementiert.
12. **Inbox-Struktur ist Instagram-intern** und kann sich jederzeit ändern
    (`story_type`-Werte, Feldnamen). Bei Abweichung antwortet der Endpoint
    mit `502 inbox_shape_invalid` statt falsche Daten zu liefern.
13. **Ungelesen-Zustand ist seiten-intern** (`new_stories`/`old_stories`) und
    hängt an der echten Instagram-Inbox; der Endpoint selbst markiert nichts
    als gelesen (read-only, kein `inbox_seen`).
14. **Stories haben keinen Permalink** (`target.url: null`), Likes/Kommentare
    ohne `media`-Eintrag ergeben `shortcode: null` bzw. `type: unknown`.
15. **Zeitfilter arbeitet lokal** (`YYYY-MM-DD`, ganztägig) gegen den
    UTC-Zeitstempel der Inbox-Einträge – Einträge ohne Zeitstempel fallen bei
    gesetztem Zeitraum heraus.
16. **Kein In-Service-API-Key-Check.** Der `X-Key`-Schutz greift ausschließlich
    hinter Traefik (Prod-Router + `apikey-auth`). Wer den Container direkt
    öffnet (Port-Mapping, Dev-Router, lokaler Start), hat vollen Zugang –
    wie bei allen anderen Services des Repos auch.
17. **Die UI (`/auth`, `/browser/*`) ist in PROD nur durch Traefik-BasicAuth
    geschützt.** Jeder mit diesen Zugangsdaten hat vollen Zugriff auf die
    Browser-Steuerung: Er sieht den Bildschirm-Stream, kann Tastatur/Maus
    steuern, `POST /auth/start` mit beliebiger URL aufrufen, die Session
    ersetzen (anderer Instagram-Login) oder `DELETE /auth/session` die
    gesamte Session löschen. Die Zugangsdaten sind daher geheim zu halten
    (`.env`-Eintrag `BROWSERIC_UI_USERS`, rotieren = neue htpasswd-Zeile).
18. **Genau eine Browser-Session global.** Es gibt genau ein Profil
    (`SESSION_DIRECTORY/default`), einen Browser (`launchPersistentContext`)
    und eine kontrollierende Stream-Verbindung (weitere → Close `4409`).
    Mehrere Sessions parallel laufen nicht; alle Clients teilen dieselbe
    Sitzung. Wer die UI bedient, verdrängt also immer auch andere Nutzer.
19. **`POST /comments/reply` hängt an einem Instagram-internen
    GraphQL-Endpunkt.** `POST /api/graphql` +
    `PolarisPostCommentInputRevampedMutation` (`doc_id 29086430320952860`)
    ist nicht öffentlich dokumentiert und kann sich ändern; die Fehlerpfade
    (`instagram_rejected`, `instagram_http_*`, `instagram_rate_limited`)
    melden solche Änderungen. Der Absendeweg wurde am 25.11.2026 live
    verifiziert (echte Kommentare entstanden); der Bruno-Test bleibt dem
    Nutzer vorbehalten (`_bruno/browseric/comments reply`).

## Fehlerbehebung

| Symptom | Ursache / Lösung |
| --- | --- |
| `browseric` antwortet nicht | Port belegt? `lsof -nP -iTCP:3000 -sTCP:LISTEN` |
| `localhost:3000` zeigt einen anderen Dienst | OrbStack o. ä. lauscht auf `::1` → `http://127.0.0.1:3000/auth` nutzen oder anderen Port |
| `Browser-Profil wird bereits von Prozess X genutzt` | Alte Node-Instanz hängt → Prozess beenden; `.profile.lock` im Profil löschen |
| Schwarzes Stream-Bild | Browser nicht gestartet → „Authentifizierung starten"; WS-Status-Pill prüfen |
| WS schließt mit `4409` | Zweite Steuerverbindung → anderen Tab schließen |
| WS schließt mit `4403` | Origin passt nicht → Seite über denselben Host/Port öffnen |
| `playwright install chromium` vergessen | `npx playwright install chromium` ausführen |
| Status bleibt `awaiting_login`, `reason` enthält `page_not_evaluable: … __name is not defined` | Pitfall tsx/esbuild `keepNames`: In `page.evaluate()`-Funktionen dürfen **keine benannten Funktionen/Funktionszuweisungen** vorkommen (sonst Referenz auf den nicht mitgelieferten `__name`-Helfer) – nur Inline-Ausdrücke nutzen |
| Status `error` mit `auth_timeout_after_…` | `AUTH_TIMEOUT_SECONDS` erhöhen |
| Chromium startet nicht | `BROWSER_HEADLESS=true` prüfen; erster Start lädt Browser-Caches |

## Sicherheit

- Nur `127.0.0.1` gebunden; keine öffentlichen CDP-Ports.
- **Keine Passwörter, Cookie-Werte, Token oder Tastatureingaben werden
  gespeichert oder geloggt** – nur technische Statusmeldungen.
- Keine Frame-Aufzeichnung auf die Festplatte.
- WS-Origin-Validierung + HTTP-Origin-Ablehnung; ein Single-Controller.
- Sauberes Beenden bei `SIGINT`/`SIGTERM` (Browser schließen, Profil freigeben).
- Profilverzeichnis mit restriktiven Rechten (`0700`).
