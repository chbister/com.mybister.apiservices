# audiosplit-service – Audio-Kapitel-Splitting mit ffmpeg (Node.js, analog
# zu convert-service/ics-service; ffmpeg kommt aus Alpine-Paketen).
FROM node:20-alpine

# ffmpeg noetig fuer das Kapitel-Splitting (fluent-ffmpeg).
RUN apk add --no-cache ffmpeg

WORKDIR /app

# Lockfile zuerst – Layer-Cache bleibt bei Code-Aenderungen gueltig.
COPY package.json package-lock.json ./
RUN npm ci --omit=dev

COPY . .

# Upload-/Chunk-Verzeichnis als Volume (siehe docker-compose: audiosplit_data).
RUN mkdir -p /data/uploads && chown -R node:node /app /data
USER node

ENV PORT=3000 \
    AUDIOSPLIT_UPLOAD_DIR=/data/uploads
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||3000)+'/health').then((r)=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["node", "server.js"]
