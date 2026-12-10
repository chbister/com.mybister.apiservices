# browseric-service – Produktiv-/Dev-Image (analog zu den anderen Node-Services,
# z. B. ocrpdf-service). Chromium wird passend zur installierten Playwright-Version
# samt OS-Abhängigkeiten nachinstalliert.
FROM node:22-bookworm-slim

WORKDIR /app

# Lockfile zuerst – Layer-Cache bleibt bei Code-Änderungen gültig.
COPY package.json package-lock.json ./
RUN npm ci

COPY tsconfig.json tsconfig.build.json ./
COPY public ./public
COPY src ./src

# Chromium + OS-Abhängigkeiten (Version folgt der playwright-Pin in package.json)
RUN npx playwright install --with-deps chromium

RUN npm run build

# Profilverzeichnis für die persistente Session (liegt als Volume außerhalb
# des Images – echte Cookies landen nie in einem Image-Layer).
RUN mkdir -p /data/sessions

# Traefik erreicht den Container nur über 0.0.0.0 (Default im Service ist 127.0.0.1).
ENV HOST=0.0.0.0 \
    PORT=3000 \
    SESSION_DIRECTORY=/data/sessions \
    BROWSER_HEADLESS=true

EXPOSE 3000

CMD ["node", "dist/server.js"]
