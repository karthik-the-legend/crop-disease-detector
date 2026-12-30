import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { VitePWA } from 'vite-plugin-pwa'
import pkg from './package.json' with { type: 'json' }

export default defineConfig({
  base: './',
  define: { __APP__: JSON.stringify(pkg.version) },
  plugins: [
    react(),
    VitePWA({
      registerType: 'autoUpdate',
      injectRegister: null,
      includeAssets: ['icons/*', 'botany/*', 'ref/*', 'model/*'],
      manifest: {
        name: 'Crop Disease Detector', short_name: 'Crop Doctor',
        description: 'Check a crop leaf for disease, offline, in five languages.',
        start_url: './', display: 'standalone',
        background_color: '#f5f8f1', theme_color: '#f5f8f1',
        icons: [
          { src: 'icons/192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icons/512.png', sizes: '512x512', type: 'image/png' },
          { src: 'icons/maskable.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
        ],
      },
      workbox: {
        // The model and the runtime are precached: the whole point is working in a field with no signal.
        globPatterns: ['**/*.{js,css,html,woff2,wasm,mjs,onnx,json,webp,png,svg}'],
        maximumFileSizeToCacheInBytes: 40 * 1024 * 1024,
      },
    }),
  ],
  worker: { format: 'es' },
  build: { target: 'es2022', chunkSizeWarningLimit: 900 },
  preview: { proxy: {} },
  server: { port: 5188, strictPort: true, proxy: { '/advice': 'http://localhost:8001', '/health': 'http://localhost:8001' } },
  test: { include: ['src/**/*.test.ts'] },
} as never)
