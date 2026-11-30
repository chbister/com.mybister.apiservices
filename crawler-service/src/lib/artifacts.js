/**
 * Optionale Artefakt-Ablage in S3 (content-addressable):
 * Key = ARTIFACT_PREFIX + sha256.slice(0,2) + "/" + sha256
 *
 * Konfiguration via Env (alle optional):
 *   S3_ENDPOINT, S3_BUCKET, S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY,
 *   S3_REGION, ARTIFACT_PREFIX (Default "ri-artifacts/")
 *
 * OHNE Konfiguration findet KEIN Upload statt und das CrawlResult enthaelt
 * artifacts = [].
 */
import { createHash } from 'node:crypto';

export const DEFAULT_ARTIFACT_PREFIX = 'ri-artifacts/';

/**
 * Liest die S3-Konfiguration aus der Umgebung.
 *
 * @param {NodeJS.ProcessEnv} [env]
 * @returns {{bucket: string|null, endpoint: string|null, region: string|null,
 *   accessKeyId: string|null, secretAccessKey: string|null, prefix: string}}
 */
export function readArtifactConfig(env = process.env) {
  return {
    bucket: env.S3_BUCKET || null,
    endpoint: env.S3_ENDPOINT || null,
    region: env.S3_REGION || null,
    accessKeyId: env.S3_ACCESS_KEY_ID || null,
    secretAccessKey: env.S3_SECRET_ACCESS_KEY || null,
    prefix: env.ARTIFACT_PREFIX || DEFAULT_ARTIFACT_PREFIX,
  };
}

/**
 * Content-addressable Storage-Key fuer einen Inhalt.
 *
 * @param {Buffer} buffer
 * @param {string} prefix
 * @returns {{sha256: string, storageKey: string}}
 */
export function artifactKey(buffer, prefix = DEFAULT_ARTIFACT_PREFIX) {
  const sha256 = createHash('sha256').update(buffer).digest('hex');
  return { sha256, storageKey: `${prefix}${sha256.slice(0, 2)}/${sha256}` };
}

/**
 * Erzeugt den Artefakt-Store.
 *
 * @param {object} [options]
 * @param {ReturnType<typeof readArtifactConfig>} [options.config]
 * @param {Function} [options.upload] async ({key, body, contentType}) => void; in Tests austauschbar.
 * @param {object} [options.logger]
 * @param {() => Date} [options.now]
 */
export function createArtifactStore({ config = readArtifactConfig(), upload = null, logger = null, now = () => new Date() } = {}) {
  const enabled = Boolean(config.bucket);

  /**
   * Default-Upload via @aws-sdk/client-s3 (lazy importiert, damit der Service
   * ohne S3-Config ohne SDK-Import laeuft).
   *
   * @param {{key: string, body: Buffer, contentType: string}} job
   */
  async function defaultUpload({ key, body, contentType }) {
    const { S3Client, PutObjectCommand } = await import('@aws-sdk/client-s3');
    const client = new S3Client({
      region: config.region || 'eu-central-1',
      endpoint: config.endpoint || undefined,
      forcePathStyle: Boolean(config.endpoint),
      credentials:
        config.accessKeyId && config.secretAccessKey
          ? { accessKeyId: config.accessKeyId, secretAccessKey: config.secretAccessKey }
          : undefined,
    });
    await client.send(
      new PutObjectCommand({ Bucket: config.bucket, Key: key, Body: body, ContentType: contentType })
    );
  }

  return {
    enabled,
    /**
     * Laedt einen Artefakt hoch und liefert den CrawlResult-Eintrag
     * (oder null, wenn keine S3-Konfiguration vorliegt).
     *
     * @param {object} input
     * @param {string} input.artifactType html|api_response|text|normalized_text|json|screenshot|pdf
     * @param {string|Buffer} input.body
     * @param {string} input.mimeType
     * @param {string|null} [input.sourceUrl]
     * @param {string|null} [input.sourceJobId]
     * @returns {Promise<object|null>}
     */
    async add({ artifactType, body, mimeType, sourceUrl = null, sourceJobId = null }) {
      if (!enabled) {
        return null;
      }
      const buffer = Buffer.isBuffer(body) ? body : Buffer.from(String(body), 'utf8');
      const { sha256, storageKey } = artifactKey(buffer, config.prefix);
      const doUpload = upload ?? defaultUpload;
      try {
        await doUpload({ key: storageKey, body: buffer, contentType: mimeType });
      } catch (err) {
        logger?.warn?.('Artefakt-Upload fehlgeschlagen', {
          storage_key: storageKey,
          error: String(err.message ?? err),
        });
        return null;
      }
      return {
        artifact_type: artifactType,
        storage_key: storageKey,
        sha256,
        file_size: buffer.length,
        mime_type: mimeType,
        source_url: sourceUrl,
        source_job_id: sourceJobId,
        captured_at: now().toISOString(),
      };
    },
  };
}
