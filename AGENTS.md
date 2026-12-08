# Agent-Regeln

## Requests gegen Produktivumgebung

**Keine Requests gegen produktive URLs (`*.api.mybister.com`) ausführen – einzige Ausnahme: der
`/health`-Endpoint eines Services.**

- ✅ Erlaubt: `curl https://qrcode.api.mybister.com/health`
- ❌ Verboten: `curl "https://qrcode.api.mybister.com/v1/qrcode?data=foobar"`
- ✅ Funktional-/API-Tests laufen gegen die **dev-Umgebung** (localhost), z. B.:
  - `curl "http://localhost/qrcode/v1/qrcode?data=foobar"` (Traefik-Dev-Routing, Pfad-basiert)
  - direkt gegen den Container-Port, z. B. `http://localhost:8000/…`
  - siehe `make up-dev` / `docker compose --profile dev up -d`

### Warum

1. **Produktion ist Live-System**: Requests erzeugen echte Last, echte Logs, echte
   Metriken/Transaktionen (z. B. GlitchTip) und können Daten verändern.
2. **ForwardAuth-Bann trifft die ganze IP**: `apikey-auth` bannt nach `MAX_FAILED=2`
   Fehlversuchen für `BAN_MS` (Default **24 h**) – **vor** der Key-Prüfung. Ein Verstoß sperrt
   alle geschützten Routen des Hosts für diese öffentliche IP, auch mit korrektem API-Key
   (Antwort `429 too_many_failed_attempts`).
3. **Rate-Limits**: Produktive Router droppen schneller in `429`; Fehlerbilder sind dann
   nicht von echten Problemen zu unterscheiden.

### Praxis

- Im Zweifel vor dem Test prüfen: URL auf `*.api.mybister.com`? → nur `/health`, sonst localhost.
- Braucht ein Test einen produktiven Endpoint (z. B. manuelle Verifikation), ist das **vom
  Nutzer anzuordnen** – der Agent führt solche Requests nicht eigenständig aus.
- API-Keys (`API_KEY` in `.env`) sind nur gegen dev-Umgebungen zu verwenden.
