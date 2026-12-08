/**
 * Strukturierte JSON-Zeilen auf stdout/stderr (eine Zeile = ein JSON-Objekt),
 * analog zu den anderen Node.js-Services im Repo, aber maschinenlesbar.
 *
 * Nutzung: logger.info('msg', { task_id, ... }); // Felder landen als Top-Level-Keys.
 */
const LEVELS = { debug: 10, info: 20, warn: 30, error: 40 };

export function createLogger({
  service = 'crawler',
  level = process.env.LOG_LEVEL || 'info',
  sink = null,
} = {}) {
  const threshold = LEVELS[level] ?? LEVELS.info;

  function write(levelName, msg, fields = {}) {
    if ((LEVELS[levelName] ?? LEVELS.info) < threshold) {
      return;
    }
    const line = {
      ts: new Date().toISOString(),
      level: levelName,
      service,
      msg: String(msg),
      ...fields,
    };
    let serialized;
    try {
      serialized = JSON.stringify(line);
    } catch {
      serialized = JSON.stringify({ ts: line.ts, level: levelName, service, msg: String(msg) });
    }
    if (sink) {
      sink(serialized);
      return;
    }
    if (levelName === 'error' || levelName === 'warn') {
      console.error(serialized);
    } else {
      console.log(serialized);
    }
  }

  return {
    debug: (msg, fields) => write('debug', msg, fields),
    info: (msg, fields) => write('info', msg, fields),
    warn: (msg, fields) => write('warn', msg, fields),
    error: (msg, fields) => write('error', msg, fields),
  };
}

export const logger = createLogger();
