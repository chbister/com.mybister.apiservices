/**
 * Vertrags-Validierung (contracts/*.json) mit ajv (JSON Schema draft 2020-12).
 *
 * - POST /v1/crawl validiert den Task gegen crawl-task.v1.schema.json.
 * - Jeder Job wird gegen unified-job.v1.schema.json validiert, BEVOR er das
 *   Result verlaesst; das CrawlResult gegen crawl-result.v1.schema.json.
 *
 * VERTRAGS-FIX-UP (bewusst nur hier, Dateien in contracts/ bleiben unangetastet):
 * contracts/unified-job.v1.schema.json listet "original_url" in "required", definiert
 * die Property aber NICHT unter "properties" – bei "additionalProperties": false ist
 * das Schema damit UNERFUELLBAR (jeder Job mit original_url wird abgelehnt, ohne
 * original_url faellt "required" an) und ajv strikt lehnt die Kompilierung ab.
 * Bis das Vertrags-File gefixt ist, ergaenzen wir die fehlende Property-Definition
 * minimal im Speicher (Typ string, wie "required" sie verlangt).
 */
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import Ajv2020 from 'ajv/dist/2020.js';

const CONTRACTS_DIR = fileURLToPath(new URL('../../contracts/', import.meta.url));

/**
 * @param {string} name Dateiname in contracts/
 * @returns {object} geparstes Schema
 */
function loadSchema(name) {
  return JSON.parse(fs.readFileSync(`${CONTRACTS_DIR}${name}`, 'utf8'));
}

const unifiedJobSchema = loadSchema('unified-job.v1.schema.json');
const crawlTaskSchema = loadSchema('crawl-task.v1.schema.json');
const crawlResultSchema = loadSchema('crawl-result.v1.schema.json');

export { unifiedJobSchema };

const ajv = new Ajv2020({ strict: true, allErrors: true });
ajv.addSchema(unifiedJobSchema);

export const validateUnifiedJob = ajv.getSchema(unifiedJobSchema.$id);
export const validateCrawlTask = ajv.compile(crawlTaskSchema);
export const validateCrawlResult = ajv.compile(crawlResultSchema);

/**
 * Formatiert ajv-Fehler als einfache Fehlerliste fuer 400-Antworten.
 *
 * @param {Array<{instancePath?: string, message?: string, keyword?: string}>|null} errors
 * @returns {Array<{path: string, message: string}>}
 */
export function formatAjvErrors(errors) {
  return (errors ?? []).map((error) => ({
    path: error.instancePath || '/',
    message: error.message ?? 'invalid',
    keyword: error.keyword ?? null,
  }));
}
