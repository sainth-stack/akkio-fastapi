import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import esbuild from 'esbuild';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');

  return {
    plugins: [
      {
        name: 'treat-js-files-as-jsx',
        async transform(code, id) {
          if (!id.includes('/src/') || !id.endsWith('.js')) {
            return null;
          }
          const result = await esbuild.transform(code, {
            loader: 'jsx',
            jsx: 'automatic',
            sourcefile: id,
            sourcemap: true,
          });
          return { code: result.code, map: result.map };
        },
      },
      react({
        include: '**/*.{jsx,js}',
      }),
    ],
    optimizeDeps: {
      include: ['plotly.js/dist/plotly', 'react-plotly.js'],
      esbuildOptions: {
        loader: {
          '.js': 'jsx',
        },
      },
    },
    server: {
      port: Number(env.VITE_DEV_PORT) || 3002,
      host: '127.0.0.1', // never expose the dev server: it can run code on this machine
      open: false,
    },
    preview: {
      port: Number(env.VITE_DEV_PORT) || 3002,
      host: '127.0.0.1', // never expose the dev server: it can run code on this machine
    },
    build: {
      outDir: 'build',
      emptyOutDir: true,
      sourcemap: false, // source maps exposed the source and ran the server out of memory
    },
  };
});
