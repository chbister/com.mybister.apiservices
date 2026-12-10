import { describe, expect, it } from 'vitest';
import {
  InputDispatcher,
  isPrintableKey,
  mapCoordinates,
  virtualKeyCodeFor,
  wheelDeltaToPixels,
} from '../src/services/browser-input.js';

/** Mock-CDP-Ziel, das Methodenaufrufe protokolliert. */
function createMockTarget() {
  const calls: { method: string; params: Record<string, unknown> }[] = [];
  return {
    calls,
    target: {
      async sendCDP(method: string, params: Record<string, unknown>) {
        calls.push({ method, params });
      },
    },
  };
}

const VIEWPORT = { width: 1280, height: 900 };

describe('mapCoordinates', () => {
  it('rechnet identische Canvas- und Viewportgröße unverändert', () => {
    const result = mapCoordinates(100, 200, { width: 1280, height: 900 }, VIEWPORT);
    expect(result).toEqual({ x: 100, y: 200 });
  });

  it('skaliert eine halbe Canvas-Darstellung auf den echten Viewport', () => {
    // Canvas wird responsive auf 640x450 gerendert, Viewport bleibt 1280x900.
    const result = mapCoordinates(320, 225, { width: 640, height: 450 }, VIEWPORT);
    expect(result).toEqual({ x: 640, y: 450 });
  });

  it('skaliert eine doppelte Canvas-Darstellung herunter', () => {
    const result = mapCoordinates(2560, 1800, { width: 2560, height: 1800 }, VIEWPORT);
    expect(result).toEqual({ x: 1280, y: 900 });
  });

  it('clamppt Koordinaten in den Viewport', () => {
    expect(mapCoordinates(-50, -10, { width: 640, height: 450 }, VIEWPORT)).toEqual({
      x: 0,
      y: 0,
    });
    expect(mapCoordinates(9999, 9999, { width: 640, height: 450 }, VIEWPORT)).toEqual({
      x: 1280,
      y: 900,
    });
  });

  it('gibt (0,0) bei ungültiger Canvas-Größe zurück', () => {
    expect(mapCoordinates(10, 10, { width: 0, height: 0 }, VIEWPORT)).toEqual({
      x: 0,
      y: 0,
    });
  });
});

describe('wheelDeltaToPixels', () => {
  it('lässt Pixel-Delta unverändert (deltaMode 0)', () => {
    expect(wheelDeltaToPixels(120, 0, 900)).toBe(120);
  });

  it('rechnet Zeilen-Delta um (deltaMode 1)', () => {
    expect(wheelDeltaToPixels(3, 1, 900)).toBe(48);
  });

  it('rechnet Seiten-Delta um (deltaMode 2)', () => {
    expect(wheelDeltaToPixels(1, 2, 900)).toBe(900);
  });
});

describe('Tastatur-Hilfsfunktionen', () => {
  it('erkennt druckbare Zeichen', () => {
    expect(isPrintableKey('a', false)).toBe(true);
    expect(isPrintableKey('ä', false)).toBe(true);
    expect(isPrintableKey('7', false)).toBe(true);
    expect(isPrintableKey(' ', false)).toBe(true);
  });

  it('behandelt Ctrl/Meta-Kombinationen als nicht druckbar', () => {
    expect(isPrintableKey('c', true)).toBe(false);
  });

  it('liefert Virtual-Key-Codes für Sondertasten', () => {
    expect(virtualKeyCodeFor('Tab')).toBe(9);
    expect(virtualKeyCodeFor('Enter')).toBe(13);
    expect(virtualKeyCodeFor('Backspace')).toBe(8);
    expect(virtualKeyCodeFor('Escape')).toBe(27);
    expect(virtualKeyCodeFor('ArrowLeft')).toBe(37);
    expect(virtualKeyCodeFor('ArrowUp')).toBe(38);
    expect(virtualKeyCodeFor('ArrowRight')).toBe(39);
    expect(virtualKeyCodeFor('ArrowDown')).toBe(40);
    expect(virtualKeyCodeFor('a')).toBeUndefined();
  });
});

describe('InputDispatcher – Text vs. Key (keine Doppelverarbeitung)', () => {
  it('sendet Text-Nachrichten ausschließlich als insertText', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({ type: 'text', text: 'Häuser' });

    expect(calls).toHaveLength(1);
    expect(calls[0].method).toBe('Input.insertText');
    expect(calls[0].params).toEqual({ text: 'Häuser' });
  });

  it('sendet Paste-Nachrichten ausschließlich als insertText', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({ type: 'paste', text: 'Zwischenablage' });

    expect(calls).toHaveLength(1);
    expect(calls[0].method).toBe('Input.insertText');
  });

  it('sendet druckbare Zeichen als Key-Event mit text, ohne insertText', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({
      type: 'key',
      action: 'down',
      key: 'a',
      code: 'KeyA',
      modifiers: 0,
      text: 'a',
      windowsVirtualKeyCode: 65,
    });

    expect(calls).toHaveLength(1);
    expect(calls[0].method).toBe('Input.dispatchKeyEvent');
    expect(calls[0].params.type).toBe('keyDown');
    expect(calls[0].params.text).toBe('a');
    // Kein insertText – kein doppeltes Einfügen.
    expect(calls.some((c) => c.method === 'Input.insertText')).toBe(false);
  });

  it('sendet Sondertasten als rawKeyDown ohne text', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({
      type: 'key',
      action: 'down',
      key: 'Tab',
      code: 'Tab',
      modifiers: 0,
      windowsVirtualKeyCode: 9,
    });

    expect(calls).toHaveLength(1);
    expect(calls[0].params.type).toBe('rawKeyDown');
    expect(calls[0].params.text).toBe('');
    expect(calls[0].params.windowsVirtualKeyCode).toBe(9);
  });

  it('sendet Enter mit text \r, damit Formulare absenden', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({
      type: 'key',
      action: 'down',
      key: 'Enter',
      code: 'Enter',
      modifiers: 0,
      text: '\r',
      windowsVirtualKeyCode: 13,
    });

    expect(calls[0].params.type).toBe('keyDown');
    expect(calls[0].params.text).toBe('\r');
  });

  it('sendet keyUp ohne text', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({
      type: 'key',
      action: 'up',
      key: 'a',
      code: 'KeyA',
      modifiers: 0,
      windowsVirtualKeyCode: 65,
    });

    expect(calls).toHaveLength(1);
    expect(calls[0].params.type).toBe('keyUp');
    expect(calls[0].params.text).toBe('');
  });
});

describe('InputDispatcher – Maus', () => {
  it('rechnet Canvas-Koordinaten vor dem Dispatch um', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({
      type: 'mouse',
      event: 'mousePressed',
      x: 320,
      y: 225,
      canvasWidth: 640,
      canvasHeight: 450,
      button: 'left',
      buttons: 1,
      clickCount: 1,
      modifiers: 0,
    });

    expect(calls).toHaveLength(1);
    expect(calls[0].method).toBe('Input.dispatchMouseEvent');
    expect(calls[0].params.x).toBe(640);
    expect(calls[0].params.y).toBe(450);
    expect(calls[0].params.type).toBe('mousePressed');
    expect(calls[0].params.button).toBe('left');
    expect(calls[0].params.clickCount).toBe(1);
  });

  it('leitet Mausrad in Viewport-Koordinaten weiter', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({
      type: 'mouse',
      event: 'mouseWheel',
      x: 640,
      y: 450,
      canvasWidth: 1280,
      canvasHeight: 900,
      deltaX: 0,
      deltaY: 120,
      modifiers: 0,
    });

    expect(calls[0].params.type).toBe('mouseWheel');
    expect(calls[0].params.deltaY).toBe(120);
    expect(calls[0].params.x).toBe(640);
  });

  it('setzt clickCount für Doppelklicks', async () => {
    const { calls, target } = createMockTarget();
    const dispatcher = new InputDispatcher(target, VIEWPORT);

    await dispatcher.dispatch({
      type: 'mouse',
      event: 'mousePressed',
      x: 10,
      y: 10,
      canvasWidth: 1280,
      canvasHeight: 900,
      button: 'left',
      buttons: 1,
      clickCount: 2,
    });

    expect(calls[0].params.clickCount).toBe(2);
  });
});
