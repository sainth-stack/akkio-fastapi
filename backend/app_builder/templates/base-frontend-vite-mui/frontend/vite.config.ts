import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  base: process.env.VITE_BASE_PATH || '/',
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    // Keep entry + vendor chunks smaller so slow networks don't truncate a single 5MB file.
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('@mui') || id.includes('@emotion')) return 'mui';
          if (id.includes('recharts') || id.includes('d3-')) return 'charts';
          if (
            id.includes('react-dom') ||
            id.includes('/react/') ||
            id.includes('\\react\\') ||
            id.includes('/scheduler/') ||
            id.includes('\\scheduler\\') ||
            id.includes('react-is')
          ) {
            return 'react';
          }
          if (id.includes('@tanstack') || id.includes('react-router')) return 'app-vendor';
          return 'vendor';
        },
      },
    },
  },
  server: {
    port: 5173,
    host: true,
  },
});
