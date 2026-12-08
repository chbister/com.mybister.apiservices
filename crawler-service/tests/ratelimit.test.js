import { describe, expect, it } from 'vitest';
import { createRateLimiter } from '../src/lib/ratelimit.js';

describe('createRateLimiter', () => {
  it('verteilt Requests derselben Domain auf 1/rate Sekunden', async () => {
    let clock = 0;
    const delays = [];
    const limiter = createRateLimiter({
      requestsPerSecond: 2, // 500 ms Abstand
      now: () => clock,
      sleep: async (ms) => {
        delays.push(ms);
        clock += ms;
      },
    });

    await limiter.acquire('acme.example');
    await limiter.acquire('acme.example');
    await limiter.acquire('acme.example');
    // 1. Request sofort, danach je 500 ms Abstand.
    expect(delays).toEqual([500, 500]);
  });

  it('haelt Domains unabhaengig voneinander', async () => {
    let clock = 0;
    const delays = [];
    const limiter = createRateLimiter({
      requestsPerSecond: 1,
      now: () => clock,
      sleep: async (ms) => {
        delays.push(ms);
        clock += ms;
      },
    });
    await limiter.acquire('a.example');
    await limiter.acquire('b.example');
    expect(delays).toEqual([]);
    await limiter.acquire('a.example');
    expect(delays).toEqual([1000]);
  });

  it('grober Realzeil-Test: mindestens intervalMs Abstand', async () => {
    const limiter = createRateLimiter({ requestsPerSecond: 20 }); // 50 ms
    const started = Date.now();
    await limiter.acquire('acme.example');
    await limiter.acquire('acme.example');
    await limiter.acquire('acme.example');
    const elapsed = Date.now() - started;
    // 3 Requests brauchen mindestens 2 Intervalle (100 ms), mit Toleranz nach unten.
    expect(elapsed).toBeGreaterThanOrEqual(80);
  });
});
