/* browseric – Frontend-Logik (Vanilla JS)
 *
 * Zeichnet die CDP-Screencast-Frames auf ein Canvas und übersetzt
 * Maus/Tastatur-Eingaben in WebSocket-Nachrichten an das Backend.
 *
 * Koordinaten-Umrechnung: Die Canvas wird responsiv skaliert; die
 * übertragenen Mauskoordinaten beziehen sich auf die tatsächliche
 * CSS-Größe der Canvas-Darstellung. Das Backend rechnet sie gegen den
 * echten Chromium-Viewport um.
 *
 * Doppelte Tastaturverarbeitung: Es wird pro Tastendruck genau eine
 * Nachricht gesendet – Key-Event (mit text für druckbare Zeichen) ODER
 * Text-Event (nur für Paste). Keydown wird grundsätzlich preventDefault.
 */

(() => {
  'use strict';

  // --- DOM ---
  const canvas = document.getElementById('screen');
  const ctx = canvas.getContext('2d');
  const wrap = document.getElementById('canvas-wrap');
  const placeholder = document.getElementById('canvas-placeholder');
  const svcPill = document.getElementById('svc-status');
  const browserPill = document.getElementById('browser-status');
  const authPill = document.getElementById('auth-status');
  const wsPill = document.getElementById('ws-status');
  const urlEl = document.getElementById('browser-url');
  const profileEl = document.getElementById('profile-dir');
  const timeoutEl = document.getElementById('auth-timeout');
  const framesEl = document.getElementById('frame-stats');
  const errorLog = document.getElementById('error-log');

  const btnStart = document.getElementById('btn-start');
  const btnVerify = document.getElementById('btn-verify');
  const btnFinish = document.getElementById('btn-finish');
  const btnCancel = document.getElementById('btn-cancel');
  const btnDelete = document.getElementById('btn-delete');
  const btnPaste = document.getElementById('btn-paste');

  // --- Zustand ---
  let ws = null;
  let wsState = 'disconnected'; // connecting | connected | disconnected
  let reconnectTimer = null;
  let reconnectDelay = 500;
  let browserRunning = false;
  let viewport = { width: 1280, height: 900 };
  const errors = [];

  const KEY_MOD = { alt: 1, ctrl: 2, meta: 4, shift: 8 };

  /** Windows-Virtual-Key-Codes für Sondertasten. */
  const VIRTUAL_KEYS = {
    Backspace: 8, Tab: 9, Enter: 13, Shift: 16, Control: 17, Alt: 18,
    Escape: 27, PageUp: 33, PageDown: 34, End: 35, Home: 36,
    ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40,
    Insert: 45, Delete: 46,
  };

  // --- Hilfsfunktionen ---

  function setPill(el, text, state) {
    el.textContent = text;
    el.dataset.state = state;
  }

  function logError(message) {
    const time = new Date().toLocaleTimeString();
    errors.unshift(`[${time}] ${message}`);
    if (errors.length > 30) errors.pop();
    errorLog.textContent = errors.join('\n');
  }

  function showPlaceholder(show) {
    placeholder.classList.toggle('hidden', !show);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    });
    let body = null;
    try {
      body = await res.json();
    } catch {
      /* leere Antwort */
    }
    if (!res.ok && body && body.error) {
      logError(`${options.method || 'GET'} ${path}: ${res.status} ${body.error}`);
    }
    return { ok: res.ok, status: res.status, body };
  }

  // --- Status-Polling ---

  async function refreshStatus() {
    try {
      const [health, auth, browser] = await Promise.all([
        api('/health'),
        api('/auth/status'),
        api('/browser/status'),
      ]);

      setPill(
        svcPill,
        `Service: ${health.ok ? 'ok' : 'down'}`,
        health.ok ? 'ok' : 'err',
      );

      if (auth.body) {
        const st = auth.body.status;
        const stateMap = {
          not_authenticated: 'unknown',
          starting: 'busy',
          awaiting_login: 'busy',
          challenge_required: 'warn',
          authenticated: 'ok',
          session_expired: 'warn',
          error: 'err',
        };
        setPill(authPill, `Auth: ${st}`, stateMap[st] || 'unknown');
        timeoutEl.textContent = `${auth.body.timeoutSeconds}s`;
        if (auth.body.error) logError(`auth: ${auth.body.error}`);
      }

      if (browser.body) {
        const b = browser.body.browser;
        const s = browser.body.stream;
        browserRunning = b.state === 'running';
        const stateMap = { stopped: 'unknown', starting: 'busy', running: 'ok', error: 'err' };
        setPill(browserPill, `Browser: ${b.state}`, stateMap[b.state] || 'unknown');
        urlEl.textContent = b.url || '–';
        urlEl.title = b.url || '';
        profileEl.textContent = b.profileDirectory || '–';
        if (b.error) logError(`browser: ${b.error}`);
        if (s) {
          framesEl.textContent =
            `sent ${s.framesSent} · acked ${s.framesAckedByClient} · dropped ${s.framesDropped}`;
        }
        // Wenn der Browser läuft, WS (wieder) verbinden.
        if (browserRunning && wsState === 'disconnected') connect();
        if (!browserRunning) showPlaceholder(true);
      }
    } catch (err) {
      setPill(svcPill, 'Service: down', 'err');
      logError(`status poll: ${err.message}`);
    }
  }

  // --- WebSocket-Streaming ---

  function connect() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    if (!browserRunning) return;

    setPill(wsPill, 'WS: verbinden…', 'busy');
    wsState = 'connecting';
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${proto}//${location.host}/browser/stream`);
    ws = socket;

    socket.addEventListener('open', () => {
      wsState = 'connected';
      reconnectDelay = 500;
      setPill(wsPill, 'WS: verbunden', 'ok');
      // Fokus für Tastatureingaben vorbereiten.
      wrap.focus();
    });

    socket.addEventListener('message', (ev) => {
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        logError('WS: ungültiges JSON');
        return;
      }
      handleServerMessage(msg);
    });

    socket.addEventListener('close', (ev) => {
      if (ws === socket) ws = null;
      wsState = 'disconnected';
      showPlaceholder(true);
      if (ev.code === 4403) {
        setPill(wsPill, 'WS: Origin abgelehnt', 'err');
        logError('WS: Origin-Validierung fehlgeschlagen');
        return; // kein Reconnect
      }
      if (ev.code === 4409) {
        setPill(wsPill, 'WS: anderer Controller aktiv', 'err');
        logError('WS: nur eine steuernde Verbindung zugelassen');
        return; // kein Reconnect bis Statuswechsel
      }
      setPill(wsPill, 'WS: getrennt', 'warn');
      scheduleReconnect();
    });

    socket.addEventListener('error', () => {
      // close folgt automatisch
    });
  }

  function scheduleReconnect() {
    if (reconnectTimer) return;
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null;
      if (browserRunning) connect();
    }, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 8000);
  }

  function sendToBrowser(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  function handleServerMessage(msg) {
    switch (msg.type) {
      case 'info':
        if (msg.viewport) {
          viewport = msg.viewport;
          canvas.width = viewport.width;
          canvas.height = viewport.height;
          canvas.style.aspectRatio = `${viewport.width} / ${viewport.height}`;
          document.getElementById('viewport-label').textContent =
            `${viewport.width} × ${viewport.height}`;
        }
        break;
      case 'frame':
        drawFrame(msg);
        break;
      case 'error':
        logError(`WS: ${msg.message}`);
        break;
      case 'closed':
        setPill(wsPill, 'WS: Browser geschlossen', 'warn');
        showPlaceholder(true);
        browserRunning = false;
        break;
      default:
        break;
    }
  }

  // --- Frame-Verarbeitung (mit Ack für Backpressure) ---

  let frameInFlight = false;

  function drawFrame(msg) {
    // Ein Frame pro Mal: sofort zeichnen und acken.
    const binary = Uint8Array.from(atob(msg.data), (c) => c.charCodeAt(0));
    const blob = new Blob([binary], { type: 'image/jpeg' });
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      frameInFlight = false;
      showPlaceholder(false);
      sendToBrowser({ type: 'ack', frameId: msg.id });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      frameInFlight = false;
      // Auch bei Fehlern acken, damit die Pipeline nicht klemmt.
      sendToBrowser({ type: 'ack', frameId: msg.id });
      logError('WS: Frame dekodiert nicht');
    };
    frameInFlight = true;
    img.src = url;
  }

  // --- Maus ---

  let lastClickTime = 0;
  let lastClickX = 0;
  let lastClickY = 0;
  let lastClickCount = 0;

  function canvasPoint(ev) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ev.clientX - rect.left,
      y: ev.clientY - rect.top,
      width: rect.width,
      height: rect.height,
    };
  }

  function modifiersOf(ev) {
    let m = 0;
    if (ev.altKey) m |= KEY_MOD.alt;
    if (ev.ctrlKey) m |= KEY_MOD.ctrl;
    if (ev.metaKey) m |= KEY_MOD.meta;
    if (ev.shiftKey) m |= KEY_MOD.shift;
    return m;
  }

  function buttonName(ev) {
    if (ev.button === 0) return 'left';
    if (ev.button === 1) return 'middle';
    if (ev.button === 2) return 'right';
    return 'none';
  }

  function clickCountFor(ev) {
    const now = Date.now();
    const p = canvasPoint(ev);
    if (
      now - lastClickTime < 500 &&
      Math.abs(p.x - lastClickX) < 6 &&
      Math.abs(p.y - lastClickY) < 6
    ) {
      lastClickCount = Math.min(lastClickCount + 1, 3);
    } else {
      lastClickCount = 1;
    }
    lastClickTime = now;
    lastClickX = p.x;
    lastClickY = p.y;
    return lastClickCount;
  }

  canvas.addEventListener('mousemove', (ev) => {
    const p = canvasPoint(ev);
    sendToBrowser({
      type: 'mouse',
      event: 'mouseMoved',
      x: p.x,
      y: p.y,
      canvasWidth: p.width,
      canvasHeight: p.height,
      button: 'none',
      buttons: ev.buttons,
      modifiers: modifiersOf(ev),
    });
  });

  canvas.addEventListener('mousedown', (ev) => {
    ev.preventDefault();
    wrap.focus();
    const p = canvasPoint(ev);
    const clickCount = clickCountFor(ev);
    sendToBrowser({
      type: 'mouse',
      event: 'mousePressed',
      x: p.x,
      y: p.y,
      canvasWidth: p.width,
      canvasHeight: p.height,
      button: buttonName(ev),
      buttons: ev.buttons,
      clickCount,
      modifiers: modifiersOf(ev),
    });
  });

  canvas.addEventListener('mouseup', (ev) => {
    ev.preventDefault();
    const p = canvasPoint(ev);
    sendToBrowser({
      type: 'mouse',
      event: 'mouseReleased',
      x: p.x,
      y: p.y,
      canvasWidth: p.width,
      canvasHeight: p.height,
      button: buttonName(ev),
      buttons: ev.buttons,
      clickCount: lastClickCount,
      modifiers: modifiersOf(ev),
    });
  });

  canvas.addEventListener('dblclick', (ev) => ev.preventDefault());
  canvas.addEventListener('contextmenu', (ev) => ev.preventDefault());

  canvas.addEventListener(
    'wheel',
    (ev) => {
      ev.preventDefault();
      const p = canvasPoint(ev);
      // deltaMode: 0=Pixel, 1=Zeilen, 2=Seiten -> in Pixel umrechnen.
      let dx = ev.deltaX;
      let dy = ev.deltaY;
      if (ev.deltaMode === 1) {
        dx *= 16;
        dy *= 16;
      } else if (ev.deltaMode === 2) {
        dx *= p.width;
        dy *= p.height;
      }
      sendToBrowser({
        type: 'mouse',
        event: 'mouseWheel',
        x: p.x,
        y: p.y,
        canvasWidth: p.width,
        canvasHeight: p.height,
        button: 'none',
        buttons: ev.buttons,
        deltaX: dx,
        deltaY: dy,
        modifiers: modifiersOf(ev),
      });
    },
    { passive: false },
  );

  // --- Tastatur ---
  //
  // Doppelverarbeitung wird vermieden:
  //  - keydown wird immer preventDefault (lokal passiert nichts)
  //  - druckbare Zeichen: genau EIN Key-Event mit `text`
  //  - Sondertasten: genau EIN Key-Event ohne `text`
  //  - Paste: ausschließlich Text-Event (`insertText`), kein Key-Event

  let capturedKeys = new Set();

  function isPrintable(ev) {
    if (ev.ctrlKey || ev.metaKey) return false;
    if (ev.isComposing || ev.key === 'Dead' || ev.key === 'Process') return false;
    return ev.key.length === 1;
  }

  function shouldCapture(ev) {
    // Nur fangen, wenn die Canvas fokussiert ist (oder Body).
    const active = document.activeElement;
    return active === wrap || active === document.body || active === canvas;
  }

  document.addEventListener(
    'keydown',
    (ev) => {
      if (!shouldCapture(ev)) return;

      // ⌘V/Ctrl+V NICHT abfangen: preventDefault würde das native
      // paste-Event unterdrücken. Der paste-Handler unten liest dann die
      // lokale Zwischenablage und sendet genau EIN insertText-Event.
      // Weiterleitung an den fernen Browser entfällt ebenfalls (sonst
      // würde der Text doppelt eingefügt).
      if ((ev.metaKey || ev.ctrlKey) && !ev.altKey && ev.key.toLowerCase() === 'v') {
        return;
      }

      ev.preventDefault();
      ev.stopPropagation();

      const printable = isPrintable(ev);
      const keyDownPayload = {
        type: 'key',
        action: 'down',
        key: ev.key,
        code: ev.code || '',
        modifiers: modifiersOf(ev),
        windowsVirtualKeyCode: VIRTUAL_KEYS[ev.key] || ev.keyCode || 0,
      };
      if (printable) {
        keyDownPayload.text = ev.key;
      } else if (ev.key === 'Enter') {
        keyDownPayload.text = '\r';
      }

      if (sendToBrowser(keyDownPayload)) {
        capturedKeys.add(ev.code || ev.key);
      }
    },
    true,
  );

  document.addEventListener(
    'keyup',
    (ev) => {
      if (!shouldCapture(ev) && !capturedKeys.has(ev.code || ev.key)) return;
      ev.preventDefault();
      ev.stopPropagation();
      const code = ev.code || ev.key;
      if (!capturedKeys.has(code)) return;
      capturedKeys.delete(code);
      sendToBrowser({
        type: 'key',
        action: 'up',
        key: ev.key,
        code: ev.code || '',
        modifiers: modifiersOf(ev),
        windowsVirtualKeyCode: VIRTUAL_KEYS[ev.key] || ev.keyCode || 0,
      });
    },
    true,
  );

  // Paste aus der lokalen Zwischenablage (nur Text-Event).
  document.addEventListener('paste', (ev) => {
    if (!shouldCapture(ev)) return;
    ev.preventDefault();
    const text = ev.clipboardData ? ev.clipboardData.getData('text') : '';
    if (text) sendToBrowser({ type: 'paste', text });
  });

  btnPaste.addEventListener('click', async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (!text) {
        logError('Zwischenablage leer');
        return;
      }
      if (!sendToBrowser({ type: 'paste', text })) {
        logError('WS nicht verbunden – Paste nicht möglich');
      }
      wrap.focus();
    } catch (err) {
      logError(`Zwischenablage: ${err.message}`);
    }
  });

  // --- Aktionen ---

  btnStart.addEventListener('click', async () => {
    btnStart.disabled = true;
    try {
      const res = await api('/auth/start', { method: 'POST', body: '{}' });
      if (res.body && res.body.status === 'error') {
        logError(`start: ${res.body.error || 'unbekannter Fehler'}`);
      }
    } finally {
      btnStart.disabled = false;
      await refreshStatus();
      if (browserRunning) connect();
    }
  });

  btnVerify.addEventListener('click', async () => {
    btnVerify.disabled = true;
    try {
      const res = await api('/auth/verify', { method: 'POST' });
      if (res.body && res.body.status === 'error') {
        logError(`verify: ${res.body.error || 'unbekannter Fehler'}`);
      }
    } finally {
      btnVerify.disabled = false;
      await refreshStatus();
    }
  });

  btnFinish.addEventListener('click', async () => {
    btnFinish.disabled = true;
    try {
      await api('/auth/finish', { method: 'POST' });
    } finally {
      btnFinish.disabled = false;
      await refreshStatus();
      showPlaceholder(true);
    }
  });

  btnCancel.addEventListener('click', async () => {
    btnCancel.disabled = true;
    try {
      await api('/auth/cancel', { method: 'POST' });
    } finally {
      btnCancel.disabled = false;
      await refreshStatus();
      showPlaceholder(true);
    }
  });

  btnDelete.addEventListener('click', async () => {
    const confirmed = window.confirm(
      'Lokales Browser-Profil unwiderruflich löschen?\n\n' +
        'Cookies, Local Storage und IndexedDB der gespeicherten Session werden entfernt. ' +
        'Der nächste Start beginnt mit einer frischen, nicht authentifizierten Session.',
    );
    if (!confirmed) return;
    btnDelete.disabled = true;
    try {
      const res = await api('/auth/session', { method: 'DELETE' });
      if (res.status === 409) {
        logError('Session löschen: Browser läuft noch – zuerst abschließen/abbrechen');
      }
    } finally {
      btnDelete.disabled = false;
      await refreshStatus();
    }
  });

  // --- Init ---

  showPlaceholder(true);
  refreshStatus();
  setInterval(refreshStatus, 2000);
})();
