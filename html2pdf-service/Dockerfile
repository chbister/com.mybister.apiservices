# html2pdf-service – HTML -> PDF mit Playwright/Chromium (Node.js).
# bookworm-slim statt alpine, weil Chromium via `npx playwright install
# --with-deps` Debian-Pakete braucht (analog crawler-service/browseric-service).
FROM node:20-bookworm-slim

WORKDIR /app

# Browser-Download im npm-Postinstall ueberspringen und Chromium explizit
# inkl. System-Abhaengigkeiten installieren.
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1

# Lockfile zuerst – Layer-Cache bleibt bei Code-Aenderungen gueltig.
# playwright ist in package.json EXAKT gepinnt (Version = installierte
# Chromium-Version), deshalb kein Caret-Zeichen.
COPY package.json package-lock.json ./
RUN npm ci --omit=dev

RUN npx playwright install --with-deps chromium

COPY . .

# Nicht-root-Betrieb; Chromium liegt unter PLAYWRIGHT_BROWSERS_PATH=/ms-playwright.
RUN chown -R node:node /app
USER node

ENV PORT=3000
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||3000)+'/health').then((r)=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["node", "server.js"]
