/**
 * Adapter-Registry: haelt alle Adapter nach adapter_type und stellt
 * detectAdapter() fuer die ATS-Erkennung (POST /v1/detect) bereit.
 *
 * detectAdapter laedt die Ziel-URL einmal (SSRF-guarded, inkl. Redirect-Kette)
 * und laesst jeden Adapter erkennen; die beste Confidence gewinnt.
 */
import greenhouse from './greenhouse.js';
import lever from './lever.js';
import personio from './personio.js';
import taleo from './taleo.js';
import genericJsonld from './generic_jsonld.js';
import genericHtml from './generic_html.js';
import genericPlaywright from './generic_playwright.js';

const adapters = [greenhouse, lever, personio, taleo, genericJsonld, genericHtml, genericPlaywright];
const byType = new Map(adapters.map((adapter) => [adapter.type, adapter]));

/**
 * @param {string} type adapter_type aus dem CrawlTask
 * @returns {object|null}
 */
export function getAdapter(type) {
  return byType.get(String(type ?? '')) ?? null;
}

/**
 * @returns {string[]} alle bekannten adapter_type-Werte
 */
export function adapterTypes() {
  return [...byType.keys()];
}

/**
 * @returns {object[]} alle Adapter (fuer Iteration/Tests)
 */
export function allAdapters() {
  return [...adapters];
}

/**
 * ATS-Erkennung: prueft URL-Muster, HTML-Marker und API-Signale aller Adapter.
 *
 * @param {object} ctx Kontext mit http-Client (SSRF-guarded) und logger
 * @param {string} url zu untersuchende URL
 * @returns {Promise<{ats_provider: string|null, adapter_type: string|null,
 *   confidence: number, evidence: string[], redirect_chain: string[]}>}
 */
export async function detectAdapter(ctx, url) {
  /** @type {{requestedUrl: string, finalUrl: string, html: string, status: number}|null} */
  let page = null;
  let fetchError = null;
  let redirectChain = [String(url)];

  try {
    const response = await ctx.http.get(url);
    redirectChain = response.redirectChain?.length > 0 ? response.redirectChain : [String(url)];
    page = {
      requestedUrl: String(url),
      finalUrl: response.url,
      html: response.body ?? '',
      status: response.status,
    };
  } catch (err) {
    if (err.errorClass === 'SsrfBlocked') {
      throw err;
    }
    fetchError = err;
  }

  const candidates = [];
  for (const adapter of adapters) {
    try {
      const result = await adapter.detect(ctx, url, page);
      if (result && typeof result.confidence === 'number') {
        candidates.push(result);
      }
    } catch {
      // Erkennung darf den Endpoint nie fehlschlagen lassen.
    }
  }
  candidates.sort((a, b) => b.confidence - a.confidence);

  const best = candidates[0] ?? null;
  const evidence = [...(best?.evidence ?? [])];
  if (fetchError) {
    evidence.push(`Abruf fehlgeschlagen, nur URL-Signale geprueft: ${String(fetchError.message ?? fetchError)}`);
  }
  if (!best) {
    evidence.push('Keine ATS-Signale erkannt');
  }

  return {
    ats_provider: best?.ats_provider ?? null,
    adapter_type: best?.adapter_type ?? null,
    confidence: best?.confidence ?? 0,
    evidence,
    redirect_chain: redirectChain,
  };
}
