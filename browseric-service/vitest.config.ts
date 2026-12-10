import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    testTimeout: 60_000,
    hookTimeout: 60_000,
    // Chromium-Instanzen sind ressourcenhungrig – sequenziell ausführen.
    fileParallelism: false,
    reporters: ['default'],
  },
});
