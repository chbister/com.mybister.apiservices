import { describe, expect, it } from 'vitest';
import { deliverCallback } from '../src/lib/callback.js';
import { stubFetch } from './helpers.js';

const CALLBACK_URL = 'https://mgmt.example/hooks/crawl';
const RESULT = {
  task_id: 't-1',
  status: 'succeeded',
  started_at: '2026-11-30T12:00:00.000Z',
  finished_at: '2026-11-30T12:00:05.000Z',
  jobs: [],
  errors: [],
};

describe('deliverCallback', () => {
  it('liefert das CrawlResult mit den Vertrags-Headern', async () => {
    const fetchImpl = stubFetch({ [CALLBACK_URL]: { status: 200, body: 'ok' } });
    const delivery = await deliverCallback({
      callbackUrl: CALLBACK_URL,
      taskId: 't-1',
      result: RESULT,
      userAgent: 'CareerGraphCrawler/1.0',
      fetchImpl,
      sleep: async () => {},
    });

    expect(delivery).toMatchObject({ delivered: true, attempts: 1, status: 200 });
    const call = fetchImpl.calls[0];
    expect(call.options.method).toBe('POST');
    expect(call.options.headers['Content-Type']).toBe('application/json');
    expect(call.options.headers['User-Agent']).toBe('CareerGraphCrawler/1.0');
    expect(call.options.headers['X-Crawl-Task-Id']).toBe('t-1');
    expect(JSON.parse(call.options.body)).toMatchObject({ task_id: 't-1', status: 'succeeded' });
  });

  it('retried bei 5xx und liefert dann erfolgreich', async () => {
    let calls = 0;
    const fetchImpl = stubFetch({
      [CALLBACK_URL]: () => {
        calls += 1;
        return { status: calls < 2 ? 502 : 200, body: '' };
      },
    });
    const delays = [];
    const delivery = await deliverCallback({
      callbackUrl: CALLBACK_URL,
      taskId: 't-1',
      result: RESULT,
      userAgent: 'test',
      fetchImpl,
      sleep: async (ms) => {
        delays.push(ms);
      },
    });
    expect(delivery).toMatchObject({ delivered: true, attempts: 2 });
    expect(delays).toEqual([500]);
  });

  it('gibt nach 3 fehlgeschlagenen Versuchen auf', async () => {
    const fetchImpl = stubFetch({ [CALLBACK_URL]: { status: 500, body: 'boom' } });
    const delivery = await deliverCallback({
      callbackUrl: CALLBACK_URL,
      taskId: 't-1',
      result: RESULT,
      userAgent: 'test',
      fetchImpl,
      sleep: async () => {},
    });
    expect(delivery).toMatchObject({ delivered: false, attempts: 3, status: 500 });
    expect(delivery.error).toContain('500');
    expect(fetchImpl.calls).toHaveLength(3);
  });

  it('behandelt Netzwerkfehler als Fehlversuch', async () => {
    const fetchImpl = stubFetch({}); // keine Route -> TypeError
    const delivery = await deliverCallback({
      callbackUrl: CALLBACK_URL,
      taskId: 't-1',
      result: RESULT,
      userAgent: 'test',
      fetchImpl,
      sleep: async () => {},
    });
    expect(delivery.delivered).toBe(false);
    expect(delivery.attempts).toBe(3);
  });
});
