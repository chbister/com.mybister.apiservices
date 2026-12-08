import { describe, expect, it } from 'vitest';
import { createRobotsChecker, isPathAllowed, parseRobotsTxt } from '../src/lib/robots.js';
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
