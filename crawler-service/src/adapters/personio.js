/**
 * Personio-Adapter (XML-Feed):
 * https://{subdomain}.jobs.personio.de/xml
 *
 * XML-Parsing ohne Extra-Dependency via cheerio (xmlMode: true).
 * Realer Feed-Aufbau (geprueft): workzag-jobs > position mit id, name,
 * subcompany, office, additionalOffices/office, department, employmentType,
 * seniority, schedule, yearsOfExperience, keywords, occupation,
 * occupationCategory, createdAt, salaryInformation und jobDescriptions.
 */
import { load } from 'cheerio';
import {
  AdapterError,
  detectByUrlAndHtml,
  personioSubdomain,
} from './common.js';
import {
  collapseWhitespace,
  createUnifiedJob,
  formatSalary,
  joinOrNull,
  nullIfEmpty,
  toIsoDate,
  uniqueStrings,
} from '../normalize.js';

const TYPE = 'personio';

/**
 * Parst den Personio-XML-Feed in flache Positions-Objekte.
 *
 * @param {string} xml
 * @returns {object[]}
 */
export function parsePersonioXml(xml) {
  const $ = load(String(xml ?? ''), { xmlMode: true });
  const positions = [];

  $('position').each((_, element) => {
    const node = $(element);
    const childText = (name) => nullIfEmpty(node.children(name).first().text().trim());

    const jobDescriptions = [];
    node.find('jobDescription').each((_, descriptionElement) => {
      const descriptionNode = $(descriptionElement);
      const name = nullIfEmpty(descriptionNode.children('name').first().text().trim());
      const sections = [];
      descriptionNode.children('section').each((_, sectionElement) => {
        const text = collapseWhitespace($(sectionElement).text());
        if (text !== '') {
          sections.push(text);
        }
      });
      jobDescriptions.push({ name, sections });
    });

    const salaryNode = node.children('salaryInformation').first();
    const salary = salaryNode.length > 0 ? {
      min: nullIfEmpty(salaryNode.children('min').first().text().trim()),
      max: nullIfEmpty(salaryNode.children('max').first().text().trim()),
      currencyCode: nullIfEmpty(salaryNode.children('currencyCode').first().text().trim()),
      currencySymbol: nullIfEmpty(salaryNode.children('currencySymbol').first().text().trim()),
      type: nullIfEmpty(salaryNode.children('type').first().text().trim()),
    } : null;

    positions.push({
      id: childText('id'),
      name: childText('name'),
      // "position" ist das Element aelterer Personio-Feeds (Ebene/Kategorie).
      position: childText('position'),
      department: childText('department'),
      subcompany: childText('subcompany'),
      office: childText('office'),
      additionalOffices: node
        .children('additionalOffices')
        .children('office')
        .toArray()
        .map((office) => nullIfEmpty($(office).text().trim()))
        .filter(Boolean),
      schedule: childText('schedule'),
      employmentType: childText('employmentType'),
      seniority: childText('seniority'),
      yearsOfExperience: childText('yearsOfExperience'),
      keywords: childText('keywords'),
      occupation: childText('occupation'),
      occupationCategory: childText('occupationCategory'),
      createdAt: childText('createdAt'),
      updatedAt: childText('updatedAt'),
      link: childText('link'),
      salaryInformation: salary,
      jobDescriptions,
    });
  });

  return positions;
}

/**
 * Job-URL: bevorzugt das <link>-Element des Feeds, sonst das feste
 * Personio-Muster https://{subdomain}.jobs.personio.de/job/{id}.
 *
 * @param {string} subdomain
 * @param {object} position
 * @returns {string|null}
 */
function positionUrl(subdomain, position) {
  if (position.link) {
    return position.link;
  }
  if (position.id && subdomain) {
    return `https://${subdomain}.jobs.personio.de/job/${encodeURIComponent(position.id)}`;
  }
  return null;
}

export default {
  type: TYPE,

  /**
   * @param {object} ctx
   * @param {string} url
   * @param {{html: string|null}|null} page
   */
  async detect(ctx, url, page = null) {
    return detectByUrlAndHtml({
      url,
      html: page?.html ?? null,
      provider: 'personio',
      adapterType: TYPE,
      urlPattern: /(^|\.)(jobs\.personio\.de|personio\.de)([:/]|$)/i,
      htmlPattern: /(jobs\.personio\.de|personio\.de\/xml|workzag-jobs|data-personio)/i,
      urlLabel: 'URL-Muster: Personio-Host in der URL',
      htmlLabel: 'HTML-Marker: Personio-Script/Feed im Markup',
    });
  },

  /**
   * @param {object} config adapter_config
   * @returns {{valid: boolean, errors: string[]}}
   */
  validateConfiguration(config = {}) {
    const errors = [];
    const subdomain = config.subdomain;
    if (subdomain !== undefined && subdomain !== null) {
      if (typeof subdomain !== 'string' || subdomain.trim() === '') {
        errors.push('adapter_config.subdomain muss ein nicht-leerer String sein');
      } else if (!/^[a-z0-9-]+$/i.test(subdomain.trim())) {
        errors.push('adapter_config.subdomain enthaelt ungueltige Zeichen');
      }
    }
    return { valid: errors.length === 0, errors };
  },

  /**
   * @param {object} ctx
   * @returns {Promise<Array<{source_job_id: string, url: string|null, raw: object}>>}
   */
  async discoverJobs(ctx) {
    const subdomain = personioSubdomain(ctx.careerSource);
    if (!subdomain) {
      throw new AdapterError(
        'adapter_config.subdomain fehlt und aus career_url liess sich kein Subdomain ableiten',
        'InvalidAdapterConfig'
      );
    }
    const url = `https://${subdomain}.jobs.personio.de/xml`;
    const response = await ctx.http.get(url);
    if (response.notModified) {
      throw new AdapterError('Not Modified (bedingter Abruf)', 'NotModified');
    }
    if (!response.ok) {
      throw new AdapterError(`Personio-XML antwortet mit status ${response.status}`, 'HttpStatus');
    }
    await ctx.artifacts.add({
      artifactType: 'api_response',
      body: response.body ?? '',
      mimeType: 'application/xml',
      sourceUrl: url,
    });

    const positions = parsePersonioXml(response.body ?? '');
    return positions
      .filter((position) => position.id || positionUrl(subdomain, position))
      .map((position) => {
        const jobUrl = positionUrl(subdomain, position);
        return {
          source_job_id: String(position.id ?? jobUrl),
          url: jobUrl,
          raw: { ...position, url: jobUrl },
          listedOnUrl: url,
          http: { status: response.status, content_type: response.contentType, url },
        };
      });
  },

  /**
   * @param {object} ctx
   * @param {object} ref
   */
  async fetchJob(ctx, ref) {
    return {
      raw: ref.raw,
      http: ref.http ?? { status: 200, content_type: 'application/xml', url: ref.url },
      listedOnUrl: ref.listedOnUrl ?? null,
    };
  },

  /**
   * @param {object} raw geparste Position
   * @param {object} meta
   * @returns {object} UnifiedJob
   */
  normalizeJob(raw, meta) {
    const originalUrl = raw.url ?? meta.http.url;
    const description = joinOrNull(
      raw.jobDescriptions.map((section) => joinOrNull([section.name, ...section.sections], '\n')),
      '\n\n'
    );
    return createUnifiedJob({
      source_job_id: String(raw.id ?? originalUrl),
      original_url: originalUrl,
      external_reference_number: null,
      source: {
        job_title: nullIfEmpty(raw.name),
        job_description: description,
        // "department" im Feed, "position" in aelteren Feeds (gleiche Ebene).
        department: nullIfEmpty(raw.department) ?? nullIfEmpty(raw.position),
        // "subcompany" = Konzern-/Gesellschaftseinheit.
        business_unit: nullIfEmpty(raw.subcompany),
        // schedule = Arbeitszeitmodell (full-time, ...), aequivalent zu Lever
        // categories.commitment; employmentType (permanent, ...) ist der
        // Vertragstyp und bleibt in source_metadata erhalten.
        employment_type: nullIfEmpty(raw.schedule) ?? nullIfEmpty(raw.employmentType),
        seniority_level: nullIfEmpty(raw.seniority),
        location: nullIfEmpty(raw.office),
        locations: uniqueStrings([raw.office, ...(raw.additionalOffices ?? [])]),
        salary_information: formatSalary(raw.salaryInformation),
        published_date: toIsoDate(raw.createdAt),
        expiration_date: null,
        application_url: originalUrl,
      },
      observed: {
        crawled_at: meta.crawledAt,
        original_url: originalUrl,
        http_status: meta.http.status ?? null,
        content_type: meta.http.content_type ?? null,
        listed_on_url: meta.listedOnUrl ?? null,
      },
      derived: {
        canonical_url: originalUrl,
        normalized_language: null,
        adapter_type: TYPE,
      },
      source_metadata: raw,
    });
  },

  /**
   * @param {object} ctx
   * @returns {Promise<{ok: boolean, message: string}>}
   */
  async healthCheck(ctx) {
    const subdomain = personioSubdomain(ctx.careerSource);
    if (!subdomain) {
      return { ok: false, message: 'subdomain nicht ermittelbar' };
    }
    try {
      const response = await ctx.http.get(`https://${subdomain}.jobs.personio.de/xml`);
      return { ok: response.ok, message: `Personio-XML status ${response.status}` };
    } catch (err) {
      return { ok: false, message: String(err.message ?? err) };
    }
  },
};
