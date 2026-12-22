import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// В dev-режиме Vite проксирует /api и /ws на backend (localhost:8000).
// В production nginx выполняет тот же прокси — браузер всегда ходит
// на свой origin, а адрес backend внутри Docker-сети не попадает в браузер.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
      },
    },
  },
})
