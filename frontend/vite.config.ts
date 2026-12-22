import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Прокси на свой origin: в dev — Vite, в production — nginx, чтобы адрес backend в Docker-сети не попадал в браузер.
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
