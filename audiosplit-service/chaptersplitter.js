import path from 'path';
import fs from 'fs';
import ffmpeg from 'fluent-ffmpeg';
import archiver from 'archiver';

// Chunk-Verzeichnis zu einer Datei-ID: <UPLOAD_DIR>/<id>_chunks
export function chunkDirFor(uploadDir, id) {
  return path.join(uploadDir, `${id}_chunks`);
}

export function getChunkFiles(uploadDir, id) {
  const chunkDir = chunkDirFor(uploadDir, id);
  if (!fs.existsSync(chunkDir)) {
    throw new Error('Chunks folder not found');
  }
  return fs.readdirSync(chunkDir).map((file) => path.basename(file));
}

// ZIP-Stream ueber einen Response-Stream (res) – der Alt-Service hat das
// genauso gemacht (archiver -> res).
export function createChunksZipStream(uploadDir, id, outputStream) {
  const chunkDir = chunkDirFor(uploadDir, id);

  return new Promise((resolve, reject) => {
    if (!fs.existsSync(chunkDir)) {
      return reject(new Error('Chunks folder not found'));
    }

    const archive = archiver('zip', { zlib: { level: 9 } });
    archive.on('error', reject);
    archive.on('end', resolve);
    archive.pipe(outputStream);
    archive.directory(chunkDir, false);
    archive.finalize();
  });
}

/**
 * Zerlegt eine Audiodatei in Kapitel-Stuecke (ffmpeg, pro Kapitel ein Cut).
 *
 * @param {string} filePath Pfad der hochgeladenen Audiodatei
 * @param {Array<{startTime: number, duration: number, filename: string}>} chapters
 * @param {string} uploadDir Basisverzeichnis fuer die Chunks
 * @param {string} fileId Ziel-ID, unter der die Chunks abgelegt werden
 * @returns {Promise<string[]>} Pfade der erzeugten Dateien
 */
export function splitAudioByChapters(filePath, chapters, uploadDir, fileId) {
  const outputDir = chunkDirFor(uploadDir, fileId);
  if (!fs.existsSync(outputDir)) {
    fs.mkdirSync(outputDir, { recursive: true });
  }

  const splitTasks = chapters.map((chapter) => {
    const outputFile = path.join(outputDir, chapter.filename);
    return new Promise((resolve, reject) => {
      ffmpeg(filePath)
        .setStartTime(chapter.startTime)
        .setDuration(chapter.duration)
        .output(outputFile)
        .on('end', () => resolve(outputFile))
        .on('error', reject)
        .run();
    });
  });

  return Promise.all(splitTasks);
}
