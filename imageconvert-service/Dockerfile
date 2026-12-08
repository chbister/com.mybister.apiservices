# imageconvert-service – Bildkonvertierung mit sharp (Node.js, analog zu ics-service).
# sharp bringt vorab kompilierte libvips-Binaries mit (inkl. HEIF/WebP/AVIF) –
# es sind keine Systembibliotheken noetig.
FROM node:22-alpine

WORKDIR /app

# Lockfile zuerst – Layer-Cache bleibt bei Code-Aenderungen gueltig.
COPY package.json package-lock.json ./
RUN npm ci --omit=dev

COPY . .

EXPOSE 3000

CMD ["node", "server.js"]
