/**
 * SSRF-Schutz fuer alle ausgehenden Crawl-Requests:
 * - nur http/https, keine URL-Credentials,
 * - keine privaten/loopback/link-lokalen/reserved IPs (IPv4 + IPv6 inkl. IPv4-Mapped),
 * - Hostnamen wie localhost werden direkt abgelehnt,
 * - DNS-Aufloesung wird geprueft (Schutz vor internen Hostnamen).
 *
 * Wird VOR jedem Request und NACH jedem Redirect aufgerufen (siehe lib/http.js).
 */
import dnsPromises from 'node:dns/promises';
import net from 'node:net';

export class SsrfError extends Error {
  /**
   * @param {string} message
   * @param {string|null} [url]
   */
  constructor(message, url = null) {
    super(message);
    this.name = 'SsrfError';
    this.errorClass = 'SsrfBlocked';
    this.url = url;
  }
}

/** CIDR-Blöcke aus dem nicht-öffentlichen/reservierten IPv4-Bereich. */
const BLOCKED_V4_CIDRS = [
  '0.0.0.0/8', // "dieses Netz"
  '10.0.0.0/8', // RFC 1918
  '100.64.0.0/10', // CGNAT
  '127.0.0.0/8', // Loopback
  '169.254.0.0/16', // Link-Local inkl. Cloud-Metadata (169.254.169.254)
  '172.16.0.0/12', // RFC 1918
  '192.0.0.0/24', // IETF Protocol Assignments
  '192.168.0.0/16', // RFC 1918
  '198.18.0.0/15', // Benchmarking
  '224.0.0.0/4', // Multicast
  '240.0.0.0/4', // Reserved (inkl. 255.255.255.255)
];

/**
 * @param {string} ip IPv4-Adresse
 * @param {string} cidr z. B. "10.0.0.0/8"
 * @returns {boolean}
 */
function ipv4InCidr(ip, cidr) {
  const [base, bitsText] = cidr.split('/');
  const bits = Number(bitsText);
  const toInt = (address) =>
    address.split('.').reduce((acc, octet) => (acc << 8) + Number(octet), 0) >>> 0;
  const ipInt = toInt(ip);
  const baseInt = toInt(base);
  const mask = bits === 0 ? 0 : (0xffffffff << (32 - bits)) >>> 0;
  return (ipInt & mask) === (baseInt & mask);
}

/**
 * @param {string} hostname Hostname ohne Punkt am Ende, kleingeschrieben.
 * @returns {boolean}
 */
export function isBlockedHostname(hostname) {
  const host = String(hostname ?? '').toLowerCase().replace(/\.$/, '');
  if (host === '') {
    return true;
  }
  return (
    host === 'localhost' ||
    host === 'localhost.localdomain' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host.endsWith('.internal')
  );
}

/**
 * @param {string} ip
 * @returns {boolean} true, wenn die Adresse blockiert ist.
 */
export function isBlockedAddress(ip) {
  const raw = String(ip ?? '').trim().toLowerCase();
  if (raw === '') {
    return true;
  }
  // IPv4-Mapped IPv6 (::ffff:a.b.c.d) als IPv4 pruefen.
  const mapped = /^::ffff:(\d{1,3}(?:\.\d{1,3}){3})$/.exec(raw);
  if (mapped) {
    return isBlockedAddress(mapped[1]);
  }
  if (net.isIPv4(raw)) {
    return BLOCKED_V4_CIDRS.some((cidr) => ipv4InCidr(raw, cidr));
  }
  if (net.isIPv6(raw)) {
    if (raw === '::' || raw === '::1') {
      return true;
    }
    const firstHextet = Number.parseInt(raw.split(':')[0] || '0', 16);
    // ff00::/8 Multicast, fe80::/10 Link-Local, fc00::/7 Unique Local.
    if (firstHextet >= 0xff00) {
      return true;
    }
    if (firstHextet >= 0xfe80 && firstHextet <= 0xfebf) {
      return true;
    }
    if (firstHextet >= 0xfc00 && firstHextet <= 0xfdff) {
      return true;
    }
    return false;
  }
  // Weder IPv4 noch IPv6: lieber ablehnen.
  return true;
}

/**
 * Prueft eine URL vor einem Request (oder Redirect-Ziel) auf SSRF-Sicherheit.
 *
 * @param {string|URL} rawUrl
 * @param {{lookup?: Function}} [options] lookup ist in Tests austauschbar.
 * @returns {Promise<URL>} die validierte URL.
 * @throws {SsrfError}
 */
export async function assertSafeUrl(rawUrl, { lookup = dnsPromises.lookup } = {}) {
  let url;
  try {
    url = rawUrl instanceof URL ? rawUrl : new URL(String(rawUrl));
  } catch {
    throw new SsrfError(`ungueltige URL: ${String(rawUrl)}`);
  }
  const href = url.toString();

  if (url.protocol !== 'http:' && url.protocol !== 'https:') {
    throw new SsrfError(`nur http/https erlaubt (Protokoll ${url.protocol})`, href);
  }
  if (url.username !== '' || url.password !== '') {
    throw new SsrfError('URL-Credentials sind nicht erlaubt', href);
  }

  const hostname = url.hostname.toLowerCase().replace(/\.$/, '');
  if (isBlockedHostname(hostname)) {
    throw new SsrfError(`Hostname ist blockiert: ${hostname}`, href);
  }

  if (net.isIP(hostname)) {
    if (isBlockedAddress(hostname)) {
      throw new SsrfError(`Adresse ist nicht oeffentlich: ${hostname}`, href);
    }
    return url;
  }

  let records;
  try {
    records = await lookup(hostname, { all: true, verbatim: true });
  } catch (err) {
    // Fail-closed: ohne Aufloesung kein Request.
    throw new SsrfError(`DNS-Aufloesung fehlgeschlagen fuer ${hostname}: ${err.code ?? err.message}`, href);
  }
  const addresses = (Array.isArray(records) ? records : [records]).map((record) =>
    typeof record === 'string' ? record : record.address
  );
  if (addresses.length === 0) {
    throw new SsrfError(`DNS-Aufloesung lieferte keine Adresse fuer ${hostname}`, href);
  }
  for (const address of addresses) {
    if (isBlockedAddress(address)) {
      throw new SsrfError(`Hostname ${hostname} loest auf eine nicht-oeffentliche Adresse auf: ${address}`, href);
    }
  }
  return url;
}
