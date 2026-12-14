import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// The browser uses relative /api URLs. Vite proxies them locally, while a
// deployment needs its own proxy or same-origin API routing.
const proxy = { '/api': process.env.GLASSBOX_API_TARGET || 'http://127.0.0.1:8000' }

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy },
  preview: { proxy },
})
