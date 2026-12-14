import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath, URL } from 'node:url'

// The site is a pure static bundle. No backend, no server-side rendering and
// no runtime API calls: every value is either bundled as JSON or fetched as a
// static asset from `public/`.
export default defineConfig({
  plugins: [react()],
  base: './',
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks: {
          // Cytoscape is large and only the Knowledge Graph page needs it, so
          // it is split out to keep the other pages' initial payload small.
          cytoscape: ['cytoscape'],
          charts: ['recharts'],
        },
      },
    },
  },
  server: {
    port: 5173,
    strictPort: false,
  },
})
