import { describe, expect, it } from 'vitest';
import { createRobotsChecker, isPathAllowed, parseRobotsTxt, parseSitemapHints } from '../src/lib/robots.js';
import { createTestLogger, stubHttpClient } from './helpers.js';

describe('parseRobotsTxt', () => {
  it('parst Gruppen, Allow/Disallow und Kommentare', () => {
    const groups = parseRobotsTxt(
      [
        '# Kommentar',
        'User-agent: *',
        'Disallow: /intern/',
        'Allow: /intern/public/',
        '',
        'User-agent: CareerGraphCrawler',
        'Disallow: /privat',
        'Sitemap: https://acme.example/sitemap.xml',
      ].join('\n')
    );
    expect(groups).toHaveLength(2);
    expect(groups[0].agents).toEqual(['*']);
    expect(groups[0].rules).toEqual([
      { allow: false, pattern: '/intern/' },
      { allow: true, pattern: '/intern/public/' },
    ]);
    expect(groups[1].agents).toEqual(['careergraphcrawler']);
    expect(groups[1].rules).toEqual([{ allow: false, pattern: '/privat' }]);
  });

  it('behandelt leeres Disallow als "alles erlaubt"', () => {
    const groups = parseRobotsTxt('User-agent: *\nDisallow:');
    expect(groups[0].rules).toEqual([]);
  });
});

describe('isPathAllowed', () => {
  const groups = parseRobotsTxt(
    ['User-agent: *', 'Disallow: /jobs/privat/', 'Allow: /jobs/'].join('\n')
  );

  it('laengstes Match gewinnt, Allow schlaegt Disallow bei Gleichstand', () => {
    expect(isPathAllowed(groups, '/jobs/software-engineer', 'Bot/1.0')).toEqual({
      allowed: true,
      matched: 'Allow: /jobs/',
    });
    expect(isPathAllowed(groups, '/jobs/privat/geheim', 'Bot/1.0').allowed).toBe(false);
    expect(isPathAllowed(groups, '/karriere', 'Bot/1.0').allowed).toBe(true);
  });

  it('bevorzugt eine passende User-agent-Gruppe gegenueber *', () => {
    const specific = parseRobotsTxt(
      ['User-agent: *', 'Disallow:', '', 'User-agent: CareerGraphCrawler', 'Disallow: /alles/'].join('\n')
    );
    expect(isPathAllowed(specific, '/alles/x', 'CareerGraphCrawler/1.0').allowed).toBe(false);
    expect(isPathAllowed(specific, '/alles/x', 'OtherBot/1.0').allowed).toBe(true);
  });

  it('unterstuetzt Wildcards und $-Anker', () => {
    const wildcard = parseRobotsTxt('User-agent: *\nDisallow: /*.pdf$\nDisallow: /a/*/b');
    expect(isPathAllowed(wildcard, '/docs/x.pdf', 'Bot/1.0').allowed).toBe(false);
    expect(isPathAllowed(wildcard, '/docs/x.pdf?x=1', 'Bot/1.0').allowed).toBe(true);
    expect(isPathAllowed(wildcard, '/a/1/b', 'Bot/1.0').allowed).toBe(false);
    expect(isPathAllowed(wildcard, '/a/1/c', 'Bot/1.0').allowed).toBe(true);
  });
});

describe('createRobotsChecker', () => {
  it('erlaubt bei 404 und cached Abrufe pro Host', async () => {
    const http = stubHttpClient({
      'https://acme.example/robots.txt': { status: 404, body: '' },
    });
    const checker = createRobotsChecker({ client: http, logger: createTestLogger().logger });
    expect(await checker.isAllowed('https://acme.example/jobs/1')).toBe(true);
    expect(await checker.isAllowed('https://acme.example/jobs/2')).toBe(true);
    expect(http.calls).toHaveLength(1); // robots.txt nur einmal abgerufen
  });

  it('sperrt Disallow-Pfade (Job wird uebersprungen)', async () => {
    const http = stubHttpClient({
      'https://acme.example/robots.txt': {
        status: 200,
        body: 'User-agent: *\nDisallow: /jobs/privat/',
      },
    });
    const checker = createRobotsChecker({ client: http, logger: createTestLogger().logger });
    expect(await checker.isAllowed('https://acme.example/jobs/privat/1')).toBe(false);
    expect(await checker.isAllowed('https://acme.example/jobs/oeffentlich')).toBe(true);
  });

  it('erlaubt bei Abruffehlern (mit Warnung)', async () => {
    const http = stubHttpClient({
      'https://acme.example/robots.txt': () => {
        throw Object.assign(new Error('timeout'), { errorClass: 'Timeout' });
      },
    });
    const { logger, lines } = createTestLogger();
    const checker = createRobotsChecker({ client: http, logger });
    expect(await checker.isAllowed('https://acme.example/jobs/1')).toBe(true);
    expect(lines.some((line) => line.level === 'warn')).toBe(true);
  });
});

describe('parseSitemapHints', () => {
  it('liest alle Sitemap:-Hinweise unabhaengig von Gruppen', () => {
    const hints = parseSitemapHints(
      [
        '# Kommentar',
        'User-agent: *',
        'Allow: /',
        '',
        'Sitemap: https://acme.example/sitemap.xml',
        'sitemap: https://acme.example/more-sitemaps.xml',
        'Disallow: /intern/',
        'X-Sitemap: https://acme.example/kein-hinweis.xml',
      ].join('\n')
    );
    expect(hints).toEqual([
      'https://acme.example/sitemap.xml',
      'https://acme.example/more-sitemaps.xml',
    ]);
  });

  it('gibt [] fuer leeren/unvollstaendigen Inhalt zurueck', () => {
    expect(parseSitemapHints('')).toEqual([]);
    expect(parseSitemapHints('User-agent: *\nAllow: /')).toEqual([]);
    expect(parseSitemapHints('Sitemap:')).toEqual([]);
    expect(parseSitemapHints(null)).toEqual([]);
  });
});

describe('checker.getSitemaps', () => {
  it('liefert die robots-Hinweise und cached den Abruf', async () => {
    const http = stubHttpClient({
      'https://acme.example/robots.txt': {
        status: 200,
        body: 'User-agent: *\nAllow: /\nSitemap: https://acme.example/sitemap.xml',
      },
    });
    const checker = createRobotsChecker({ client: http, logger: createTestLogger().logger });
    expect(await checker.getSitemaps('https://acme.example/karriere')).toEqual([
      'https://acme.example/sitemap.xml',
    ]);
    // Zweiter Aufruf (auch mit anderer Pfad-URL) nutzt den Cache.
    expect(await checker.getSitemaps('https://acme.example/jobs/1')).toEqual([
      'https://acme.example/sitemap.xml',
    ]);
    expect(http.calls).toHaveLength(1);
  });

  it('gibt [] bei 404, Abruffehler und blockierten Hostnamen zurueck', async () => {
    const http = stubHttpClient({
      'https://acme.example/robots.txt': { status: 404, body: '' },
      'https://down.example/robots.txt': () => {
        throw Object.assign(new Error('timeout'), { errorClass: 'Timeout' });
      },
    });
    const checker = createRobotsChecker({ client: http, logger: createTestLogger().logger });
    expect(await checker.getSitemaps('https://acme.example/')).toEqual([]);
    expect(await checker.getSitemaps('https://down.example/')).toEqual([]);
    expect(await checker.getSitemaps('http://127.0.0.1/')).toEqual([]);
    expect(await checker.getSitemaps('nicht-eine-url')).toEqual([]);
  });

  it('teilt sich den Cache mit isAllowed (ein robots.txt-Abruf)', async () => {
    const http = stubHttpClient({
      'https://acme.example/robots.txt': {
        status: 200,
        body: 'User-agent: *\nDisallow: /privat/\nSitemap: https://acme.example/sitemap.xml',
      },
    });
    const checker = createRobotsChecker({ client: http, logger: createTestLogger().logger });
    expect(await checker.getSitemaps('https://acme.example/')).toHaveLength(1);
    expect(await checker.isAllowed('https://acme.example/privat/x')).toBe(false);
    expect(http.calls).toHaveLength(1);
  });
});
