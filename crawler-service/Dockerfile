# crawler-service – Stellenanzeigen-Crawler (Node.js, analog zu ics-service/ocrpdf-service).
# bookworm-slim statt alpine, weil Playwright-Chromium via
# `npx playwright install --with-deps` Debian-Pakete braucht.
FROM node:20-bookworm-slim

WORKDIR /app

# Browser-Download im npm-Postinstall ueberspringen und Chromium explizit
# inkl. System-Abhaengigkeiten installieren (fuer generic_playwright).
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1

# Lockfile zuerst – Layer-Cache bleibt bei Code-Aenderungen gueltig.
COPY package.json package-lock.json ./
RUN npm ci --omit=dev

RUN npx playwright install --with-deps chromium

COPY . .

# Nicht-root-Betrieb; Chromium liegt unter PLAYWRIGHT_BROWSERS_PATH=/ms-playwright.
RUN chown -R node:node /app
USER node

ENV PORT=3000
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||3000)+'/health').then((r)=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["node", "src/server.js"]
