import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { api, createTestApp, sleep, WsProbe, type TestEnv } from './helpers.js';

let env: TestEnv;

/** Liest einen Wert von der Testseite. */
async function evalOnPage<T>(expression: string): Promise<T> {
  const page = env.ctx.manager.getPage();
  if (!page) throw new Error('keine aktive Seite');
  return page.evaluate(expression as never) as Promise<T>;
}

beforeAll(async () => {
  env = await createTestApp();
  const start = await api(env.baseUrl, 'POST', '/auth/start', { url: env.testPageUrl });
  expect(start.status).toBe(200);
  // Seite muss vollständig geladen sein.
  await sleep(500);
});

afterAll(async () => {
  await env.close();
});

describe('WebSocket-Streaming', () => {
  it('liefert Info-Nachricht und Screencast-Frames', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    const info = await probe.waitFor((m) => m.type === 'info');
    expect(info.msg.viewport).toEqual({ width: 1280, height: 900 });
    expect(info.msg.quality).toBe(80);

    // Frame erzwingen: Seite ändern.
    await evalOnPage(`document.title = 'frame-trigger-' + Date.now()`);
    const frame = await probe.waitForFrame(1, 15_000);
    expect(typeof frame.data).toBe('string');
    expect(String(frame.data).length).toBeGreaterThan(100);
    expect(frame.id).toBeTypeOf('number');

    const status = (await api(env.baseUrl, 'GET', '/browser/status')).json;
    const stream = status.stream as Record<string, unknown>;
    expect(stream.connected).toBe(true);
    expect(stream.screencastActive).toBe(true);
    expect(stream.framesSent as number).toBeGreaterThanOrEqual(1);

    probe.close();
    await probe.waitForClose();
  });

  it('verarbeitet Mausklicks mit korrekter Koordinaten-Umrechnung', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    await probe.waitFor((m) => m.type === 'info');

    // Button-Position auf der Testseite ermitteln (CSS-Koordinaten).
    const rect = (await evalOnPage(`(() => {
      const r = document.getElementById('btn-inc').getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    })()`)) as { x: number; y: number };

    // Canvas wird halb so groß gerendet -> Koordinaten halb senden,
    // Backend rechnet auf den echten Viewport hoch.
    const canvasScale = 0.5;
    probe.send({
      type: 'mouse',
      event: 'mouseMoved',
      x: rect.x * canvasScale,
      y: rect.y * canvasScale,
      canvasWidth: 1280 * canvasScale,
      canvasHeight: 900 * canvasScale,
      button: 'none',
      buttons: 0,
      modifiers: 0,
    });
    probe.send({
      type: 'mouse',
      event: 'mousePressed',
      x: rect.x * canvasScale,
      y: rect.y * canvasScale,
      canvasWidth: 1280 * canvasScale,
      canvasHeight: 900 * canvasScale,
      button: 'left',
      buttons: 1,
      clickCount: 1,
      modifiers: 0,
    });
    probe.send({
      type: 'mouse',
      event: 'mouseReleased',
      x: rect.x * canvasScale,
      y: rect.y * canvasScale,
      canvasWidth: 1280 * canvasScale,
      canvasHeight: 900 * canvasScale,
      button: 'left',
      buttons: 0,
      clickCount: 1,
      modifiers: 0,
    });

    const counter = await waitForValue('counter', '1', 5_000);
    expect(counter).toBe('1');
    probe.close();
    await probe.waitForClose();
  });

  it('verarbeitet Doppelklicks', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    await probe.waitFor((m) => m.type === 'info');

    const rect = (await evalOnPage(`(() => {
      const r = document.getElementById('btn-dbl').getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    })()`)) as { x: number; y: number };

    const click = (clickCount: number) => {
      for (const event of ['mousePressed', 'mouseReleased']) {
        probe.send({
          type: 'mouse',
          event,
          x: rect.x,
          y: rect.y,
          canvasWidth: 1280,
          canvasHeight: 900,
          button: 'left',
          buttons: event === 'mousePressed' ? 1 : 0,
          clickCount,
          modifiers: 0,
        });
      }
    };

    click(1);
    await sleep(30);
    click(2);

    const log = await waitForValue(
      'click-log',
      'Doppelklick erkannt',
      5_000,
    );
    expect(log).toContain('Doppelklick erkannt');
    probe.close();
    await probe.waitForClose();
  });

  it('verarbeitet Tastatureingaben inkl. Umlauten und Sondertasten', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    await probe.waitFor((m) => m.type === 'info');

    // Textfeld fokussieren.
    const rect = (await evalOnPage(`(() => {
      const r = document.getElementById('inp-text').getBoundingClientRect();
      return { x: r.x + 20, y: r.y + r.height / 2 };
    })()`)) as { x: number; y: number };
    probe.send({
      type: 'mouse',
      event: 'mousePressed',
      x: rect.x,
      y: rect.y,
      canvasWidth: 1280,
      canvasHeight: 900,
      button: 'left',
      buttons: 1,
      clickCount: 1,
      modifiers: 0,
    });
    probe.send({
      type: 'mouse',
      event: 'mouseReleased',
      x: rect.x,
      y: rect.y,
      canvasWidth: 1280,
      canvasHeight: 900,
      button: 'left',
      buttons: 0,
      clickCount: 1,
      modifiers: 0,
    });
    await sleep(200);

    // Druckbare Zeichen inkl. Umlaute als Key-Events mit text.
    for (const ch of 'Häuser') {
      probe.send({
        type: 'key',
        action: 'down',
        key: ch,
        code: `Key${ch.toUpperCase()}`,
        modifiers: 0,
        text: ch,
        windowsVirtualKeyCode: ch.charCodeAt(0),
      });
      probe.send({
        type: 'key',
        action: 'up',
        key: ch,
        code: `Key${ch.toUpperCase()}`,
        modifiers: 0,
        windowsVirtualKeyCode: ch.charCodeAt(0),
      });
      await sleep(20);
    }

    let value = await waitForInputValue('Häuser', 5_000);
    expect(value).toBe('Häuser');

    // Backspace: letztes Zeichen entfernen.
    probe.send({
      type: 'key',
      action: 'down',
      key: 'Backspace',
      code: 'Backspace',
      modifiers: 0,
      windowsVirtualKeyCode: 8,
    });
    probe.send({
      type: 'key',
      action: 'up',
      key: 'Backspace',
      code: 'Backspace',
      modifiers: 0,
      windowsVirtualKeyCode: 8,
    });
    value = await waitForInputValue('Häuser'.slice(0, -1), 5_000);
    expect(value).toBe('Häuse');

    // Enter: löst den Formular-Handler der Testseite aus.
    probe.send({
      type: 'key',
      action: 'down',
      key: 'Enter',
      code: 'Enter',
      modifiers: 0,
      text: '\r',
      windowsVirtualKeyCode: 13,
    });
    probe.send({
      type: 'key',
      action: 'up',
      key: 'Enter',
      code: 'Enter',
      modifiers: 0,
      windowsVirtualKeyCode: 13,
    });
    const out = await waitForValue('text-out', 'Häuse', 5_000);
    expect(out).toContain('Häuse');

    // Escape und Pfeiltasten werden als reine Key-Events gesendet
    // (kein text -> keine doppelte Verarbeitung).
    for (const [key, code, vk] of [
      ['Escape', 'Escape', 27],
      ['ArrowLeft', 'ArrowLeft', 37],
      ['ArrowRight', 'ArrowRight', 39],
    ] as const) {
      probe.send({
        type: 'key',
        action: 'down',
        key,
        code,
        modifiers: 0,
        windowsVirtualKeyCode: vk,
      });
      probe.send({
        type: 'key',
        action: 'up',
        key,
        code,
        modifiers: 0,
        windowsVirtualKeyCode: vk,
      });
      await sleep(30);
    }

    const keyLog = await waitForValue('key-log', 'Escape', 5_000);
    expect(keyLog).toContain('Escape');
    expect(keyLog).toContain('ArrowLeft');
    expect(keyLog).toContain('ArrowRight');
    // Genau ein Keydown pro Taste (keine Dopplung durch Text-Events).
    const escapeDowns = String(keyLog).split('\n').filter((l) => l.includes('down') && l.includes('key="Escape"'));
    expect(escapeDowns).toHaveLength(1);

    probe.close();
    await probe.waitForClose();
  });

  it('fügt Text per Paste-Nachricht ein (Zwischenablage)', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    await probe.waitFor((m) => m.type === 'info');

    // Textfeld fokussieren und Inhalt leeren.
    const rect = (await evalOnPage(`(() => {
      const el = document.getElementById('inp-text');
      el.value = '';
      const r = el.getBoundingClientRect();
      return { x: r.x + 20, y: r.y + r.height / 2 };
    })()`)) as { x: number; y: number };
    probe.send({
      type: 'mouse',
      event: 'mousePressed',
      x: rect.x,
      y: rect.y,
      canvasWidth: 1280,
      canvasHeight: 900,
      button: 'left',
      buttons: 1,
      clickCount: 1,
      modifiers: 0,
    });
    probe.send({
      type: 'mouse',
      event: 'mouseReleased',
      x: rect.x,
      y: rect.y,
      canvasWidth: 1280,
      canvasHeight: 900,
      button: 'left',
      buttons: 0,
      clickCount: 1,
      modifiers: 0,
    });
    await sleep(200);

    probe.send({ type: 'paste', text: 'Aus der Zwischenablage: ÜÖÄ' });
    const value = await waitForInputValue('Aus der Zwischenablage: ÜÖÄ', 5_000);
    expect(value).toBe('Aus der Zwischenablage: ÜÖÄ');

    probe.close();
    await probe.waitForClose();
  });

  it('verarbeitet Mausrad-/Scroll-Eingaben', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    await probe.waitFor((m) => m.type === 'info');

    const rect = (await evalOnPage(`(() => {
      const r = document.getElementById('scrollbox').getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    })()`)) as { x: number; y: number };

    probe.send({
      type: 'mouse',
      event: 'mouseMoved',
      x: rect.x,
      y: rect.y,
      canvasWidth: 1280,
      canvasHeight: 900,
      button: 'none',
      buttons: 0,
      modifiers: 0,
    });
    probe.send({
      type: 'mouse',
      event: 'mouseWheel',
      x: rect.x,
      y: rect.y,
      canvasWidth: 1280,
      canvasHeight: 900,
      button: 'none',
      buttons: 0,
      deltaX: 0,
      deltaY: 300,
      modifiers: 0,
    });

    let scrollTop = 0;
    const start = Date.now();
    while (scrollTop <= 0 && Date.now() - start < 5_000) {
      scrollTop = (await evalOnPage(`document.getElementById('scrollbox').scrollTop`)) as number;
      if (scrollTop <= 0) await sleep(50);
    }
    expect(scrollTop).toBeGreaterThan(0);

    probe.close();
    await probe.waitForClose();
  });

  it('erlaubt nur eine steuernde Verbindung gleichzeitig', async () => {
    const first = await WsProbe.connect(env.baseUrl);
    await first.waitFor((m) => m.type === 'info');

    const second = await WsProbe.connect(env.baseUrl);
    const err = await second.waitFor((m) => m.type === 'error');
    expect(err.msg.message).toBe('another_controlling_connection_active');
    const closeInfo = await second.waitForClose();
    expect(closeInfo.code).toBe(4409);

    // Erste Verbindung bleibt aktiv.
    expect(first.isOpen).toBe(true);

    // Nach Trennung der ersten ist wieder eine Verbindung möglich.
    first.close();
    await first.waitForClose();
    await sleep(300);

    const third = await WsProbe.connect(env.baseUrl);
    await third.waitFor((m) => m.type === 'info');
    expect(third.isOpen).toBe(true);
    third.close();
    await third.waitForClose();
  });

  it('ermöglicht Wiederverbindung nach WebSocket-Abbruch', async () => {
    const first = await WsProbe.connect(env.baseUrl);
    await first.waitFor((m) => m.type === 'info');
    await evalOnPage(`document.title = 'reconnect-1-' + Date.now()`);
    await first.waitForFrame(1, 15_000);

    // Harte Trennung.
    first.terminate();
    await sleep(500);

    const second = await WsProbe.connect(env.baseUrl);
    const info = await second.waitFor((m) => m.type === 'info', 10_000);
    expect(info.msg.viewport).toEqual({ width: 1280, height: 900 });

    // Frames laufen nach der Wiederverbindung wieder.
    await evalOnPage(`document.title = 'reconnect-2-' + Date.now()`);
    const frame = await second.waitForFrame(1, 15_000);
    expect(String(frame.data).length).toBeGreaterThan(100);

    second.close();
    await second.waitForClose();
  });

  it('lehnt Verbindungen mit fremdem Origin ab', async () => {
    const probe = await WsProbe.connect(env.baseUrl, {
      origin: 'http://evil.example',
    });
    const closeInfo = await probe.waitForClose();
    expect(closeInfo.code).toBe(4403);
  });

  it('akzeptiert Verbindungen mit gleichem Origin', async () => {
    const probe = await WsProbe.connect(env.baseUrl, { origin: env.baseUrl });
    await probe.waitFor((m) => m.type === 'info');
    expect(probe.isOpen).toBe(true);
    probe.close();
    await probe.waitForClose();
  });

  it('meldet einen Fehler bei ungültigen Nachrichten', async () => {
    const probe = await WsProbe.connect(env.baseUrl);
    await probe.waitFor((m) => m.type === 'info');
    probe.sendRaw('kein json');
    const err = await probe.waitFor((m) => m.type === 'error');
    expect(err.msg.message).toBe('invalid_json');

    probe.send({ type: 'unbekannt' });
    const err2 = await probe.waitFor(
      (m) => m.type === 'error' && String(m.message).startsWith('unknown_message_type'),
      5_000,
      probe.messages.findIndex((m) => m.type === 'error') + 1,
    );
    expect(err2.msg.message).toContain('unknown_message_type');
    probe.close();
    await probe.waitForClose();
  });
});

/** Wartet, bis ein Element der Testseite einen Wert enthält. */
async function waitForValue(
  elementId: string,
  expected: string,
  timeoutMs: number,
): Promise<string> {
  const start = Date.now();
  let last = '';
  while (Date.now() - start < timeoutMs) {
    last = (await evalOnPage(
      `document.getElementById('${elementId}') ? document.getElementById('${elementId}').textContent : ''`,
    )) as string;
    if (String(last).includes(expected)) return String(last);
    await sleep(50);
  }
  return String(last);
}

/** Wartet, bis das Textfeld den erwarteten Wert enthält. */
async function waitForInputValue(expected: string, timeoutMs: number): Promise<string> {
  const start = Date.now();
  let last = '';
  while (Date.now() - start < timeoutMs) {
    last = (await evalOnPage(
      `document.getElementById('inp-text').value`,
    )) as string;
    if (last === expected) return last;
    await sleep(50);
  }
  return last;
}
