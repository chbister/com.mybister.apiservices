import { describe, expect, it } from 'vitest';
import { assertSafeUrl, isBlockedAddress, isBlockedHostname, SsrfError } from '../src/lib/ssrf.js';

// Lookup-Stub: kein DNS noetig, deterministische Ergebnisse.
const lookupTo = (address, family = 4) => async () => [{ address, family }];

describe('isBlockedAddress', () => {
  it('blockiert private/loopback/link-lokale/reserved IPv4-Bereiche', () => {
    for (const ip of [
      '0.0.0.0',
      '10.0.0.5',
      '100.64.0.1',
      '127.0.0.1',
      '169.254.169.254',
      '172.16.0.1',
      '172.31.255.255',
      '192.0.0.1',
      '192.168.1.1',
      '198.18.0.1',
      '224.0.0.1',
      '240.0.0.1',
      '255.255.255.255',
    ]) {
      expect(isBlockedAddress(ip), ip).toBe(true);
    }
  });

  it('blockiert IPv6-Loopback/Link-Local/Unique-Local und IPv4-Mapped', () => {
    for (const ip of ['::1', '::', 'fe80::1', 'fd00::1', 'ff02::1', '::ffff:127.0.0.1', 'garbage']) {
      expect(isBlockedAddress(ip), ip).toBe(true);
    }
  });

  it('laesst oeffentliche Adressen zu', () => {
    expect(isBlockedAddress('93.184.216.34')).toBe(false);
    expect(isBlockedAddress('2606:2800:220:1:248:1893:25c8:1946')).toBe(false);
    expect(isBlockedAddress('8.8.8.8')).toBe(false);
  });
});

describe('isBlockedHostname', () => {
  it('blockiert localhost-Varianten', () => {
    expect(isBlockedHostname('localhost')).toBe(true);
    expect(isBlockedHostname('foo.localhost')).toBe(true);
    expect(isBlockedHostname('printer.local')).toBe(true);
    expect(isBlockedHostname('db.internal')).toBe(true);
    expect(isBlockedHostname('')).toBe(true);
    expect(isBlockedHostname('acme.example')).toBe(false);
  });
});

describe('assertSafeUrl', () => {
  it('lehnt nicht-http(s)-Protokolle ab (file, ftp, gopher)', async () => {
    for (const url of ['file:///etc/passwd', 'ftp://acme.example/x', 'gopher://acme.example/', 'data:text/html,x']) {
      await expect(assertSafeUrl(url)).rejects.toBeInstanceOf(SsrfError);
    }
  });

  it('lehnt private IPs, localhost und Cloud-Metadata ab', async () => {
    for (const url of [
      'http://127.0.0.1/',
      'http://10.1.2.3/x',
      'http://172.16.0.1/',
      'http://192.168.0.1/',
      'http://169.254.169.254/latest/meta-data/',
      'http://[::1]/',
      'http://[fe80::1]/',
      'http://[fd00::1]/',
      'http://localhost/',
      'http://0.0.0.0/',
    ]) {
      await expect(assertSafeUrl(url), url).rejects.toBeInstanceOf(SsrfError);
    }
  });

  it('lehnt URL-Credentials ab', async () => {
    await expect(assertSafeUrl('https://user:pass@93.184.216.34/')).rejects.toBeInstanceOf(SsrfError);
  });

  it('prueft die DNS-Aufloesung (interne Hostnamen blockiert)', async () => {
    await expect(
      assertSafeUrl('https://intranet.acme.example/', { lookup: lookupTo('10.9.8.7') })
    ).rejects.toBeInstanceOf(SsrfError);
    await expect(
      assertSafeUrl('https://evil.acme.example/', { lookup: () => [{ address: '127.0.0.1', family: 4 }] })
    ).rejects.toBeInstanceOf(SsrfError);
  });

  it('laesst oeffentliche Ziele zu', async () => {
    const url = await assertSafeUrl('https://93.184.216.34/jobs/1', { lookup: lookupTo('93.184.216.34') });
    expect(url.hostname).toBe('93.184.216.34');
    const viaDns = await assertSafeUrl('https://acme.example/', { lookup: lookupTo('93.184.216.34') });
    expect(viaDns.hostname).toBe('acme.example');
  });

  it('faellt bei DNS-Fehlern geschlossen (fail-closed)', async () => {
    await expect(
      assertSafeUrl('https://does-not-exist.invalid/', {
        lookup: async () => {
          const error = new Error('getaddrinfo ENOTFOUND');
          error.code = 'ENOTFOUND';
          throw error;
        },
      })
    ).rejects.toBeInstanceOf(SsrfError);
  });
});
