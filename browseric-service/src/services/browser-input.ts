import type { CDPSession } from 'playwright';

/**
 * Generische Eingabe-Verarbeitung für das CDP-Streaming.
 *
 * Enthält die Koordinaten-Umrechnung zwischen Canvas-Darstellung und
 * tatsächlichem Chromium-Viewport sowie den Aufbau der
 * `Input.dispatch*`-Nachrichten.
 *
 * Doppelte Tastaturverarbeitung wird dadurch vermieden, dass pro
 * Tastendruck exakt *eine* CDP-Aktion erzeugt wird:
 * - druckbare Zeichen  -> ausschließlich `Input.insertText`
 * - Sondertasten       -> ausschließlich `Input.dispatchKeyEvent`
 * Nie beides für denselben Tastendruck.
 */

export interface Viewport {
  width: number;
  height: number;
}

export interface CanvasRect {
  /** Breite/Höhe der gerenderten Canvas-Darstellung (CSS-Pixel). */
  width: number;
  height: number;
}

export type MouseEventType =
  | 'mouseMoved'
  | 'mousePressed'
  | 'mouseReleased'
  | 'mouseWheel';

export interface MouseMessage {
  type: 'mouse';
  event: MouseEventType;
  /** Koordinaten relativ zur Canvas-Darstellung (CSS-Pixel). */
  x: number;
  y: number;
  canvasWidth: number;
  canvasHeight: number;
  button?: 'none' | 'left' | 'middle' | 'right' | 'back' | 'forward';
  buttons?: number;
  clickCount?: number;
  deltaX?: number;
  deltaY?: number;
  modifiers?: number;
}

export interface KeyMessage {
  type: 'key';
  action: 'down' | 'up';
  key: string;
  code: string;
  /** Bitmaske: Alt=1, Ctrl=2, Meta=4, Shift=8 (CDP-Konvention). */
  modifiers: number;
  /** Nur bei Sondertasten mit Texteffekt (z. B. Enter → "\r"). */
  text?: string;
  windowsVirtualKeyCode?: number;
}

export interface TextMessage {
  type: 'text' | 'paste';
  text: string;
}

export type InputMessage = MouseMessage | KeyMessage | TextMessage;

/**
 * Rechnet Canvas-Koordinaten in Viewport-Koordinaten um.
 *
 * Das Canvas kann durch das responsive Layout auf eine beliebige
 * CSS-Größe skaliert sein; der entfernte Chromium-Viewport bleibt
 * bei der konfigurierten Auflösung.
 */
export function mapCoordinates(
  x: number,
  y: number,
  canvas: CanvasRect,
  viewport: Viewport,
): { x: number; y: number } {
  if (canvas.width <= 0 || canvas.height <= 0) {
    return { x: 0, y: 0 };
  }
  const scaleX = viewport.width / canvas.width;
  const scaleY = viewport.height / canvas.height;
  const mappedX = x * scaleX;
  const mappedY = y * scaleY;
  return {
    x: clamp(mappedX, 0, viewport.width),
    y: clamp(mappedY, 0, viewport.height),
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** DOM `deltaMode` (0=Pixel, 1=Zeilen, 2=Seiten) in Pixel umrechnen. */
export function wheelDeltaToPixels(delta: number, deltaMode: number, canvasHeight: number): number {
  if (deltaMode === 1) return delta * 16;
  if (deltaMode === 2) return delta * Math.max(1, canvasHeight);
  return delta;
}

/** Windows-Virtual-Key-Codes für Sondertasten. */
const VIRTUAL_KEY_CODES: Record<string, number> = {
  Backspace: 8,
  Tab: 9,
  Enter: 13,
  Shift: 16,
  Control: 17,
  Alt: 18,
  Escape: 27,
  ' ': 32,
  PageUp: 33,
  PageDown: 34,
  End: 35,
  Home: 36,
  ArrowLeft: 37,
  ArrowUp: 38,
  ArrowRight: 39,
  ArrowDown: 40,
  Insert: 45,
  Delete: 46,
};

export function virtualKeyCodeFor(key: string): number | undefined {
  return VIRTUAL_KEY_CODES[key];
}

/** Sondertasten, die als Key-Event (nicht als Text) versendet werden. */
export function isPrintableKey(key: string, ctrlOrMeta: boolean): boolean {
  if (ctrlOrMeta) return false;
  return key.length === 1;
}

export interface InputTarget {
  sendCDP(method: string, params: Record<string, unknown>): Promise<void>;
}

/**
 * Baut und versendet eine Eingabe-Nachricht über CDP.
 */
export class InputDispatcher {
  constructor(
    private readonly target: InputTarget,
    private readonly viewport: Viewport,
  ) {}

  async dispatch(msg: InputMessage): Promise<void> {
    switch (msg.type) {
      case 'mouse':
        return this.dispatchMouse(msg);
      case 'key':
        return this.dispatchKey(msg);
      case 'text':
      case 'paste':
        // Einzige Textquelle für druckbare Zeichen – kein zusätzliches Key-Event.
        return this.target.sendCDP('Input.insertText', { text: msg.text });
    }
  }

  private async dispatchMouse(msg: MouseMessage): Promise<void> {
    const canvas = { width: msg.canvasWidth, height: msg.canvasHeight };
    const { x, y } = mapCoordinates(msg.x, msg.y, canvas, this.viewport);

    if (msg.event === 'mouseWheel') {
      await this.target.sendCDP('Input.dispatchMouseEvent', {
        type: 'mouseWheel',
        x,
        y,
        deltaX: msg.deltaX ?? 0,
        deltaY: msg.deltaY ?? 0,
        modifiers: msg.modifiers ?? 0,
      });
      return;
    }

    await this.target.sendCDP('Input.dispatchMouseEvent', {
      type: msg.event,
      x,
      y,
      button: msg.button ?? 'none',
      buttons: msg.buttons ?? 0,
      clickCount: msg.clickCount ?? (msg.event === 'mouseMoved' ? 0 : 1),
      modifiers: msg.modifiers ?? 0,
    });
  }

  private async dispatchKey(msg: KeyMessage): Promise<void> {
    const base = {
      key: msg.key,
      code: msg.code,
      modifiers: msg.modifiers,
      windowsVirtualKeyCode: msg.windowsVirtualKeyCode,
      nativeVirtualKeyCode: msg.windowsVirtualKeyCode,
    };

    if (msg.action === 'up') {
      await this.target.sendCDP('Input.dispatchKeyEvent', {
        ...base,
        type: 'keyUp',
        text: '',
        unmodifiedText: '',
      });
      return;
    }

    const hasText = msg.text !== undefined && msg.text.length > 0;
    await this.target.sendCDP('Input.dispatchKeyEvent', {
      ...base,
      type: hasText ? 'keyDown' : 'rawKeyDown',
      text: hasText ? msg.text : '',
      unmodifiedText: hasText ? msg.text : '',
    });
  }
}
