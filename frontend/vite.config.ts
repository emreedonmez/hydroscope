import { readFileSync } from 'node:fs'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const notices = {
  'LICENSE': '../LICENSE',
  'DATA_LICENSE.md': '../DATA_LICENSE.md',
  'THIRD_PARTY_NOTICES.md': '../THIRD_PARTY_NOTICES.md',
  'react.txt': 'react/LICENSE',
  'react-dom.txt': 'react-dom/LICENSE',
  'scheduler.txt': 'scheduler/LICENSE',
  'echarts.txt': 'echarts/LICENSE',
  'echarts-NOTICE.txt': 'echarts/NOTICE',
  'zrender.txt': 'zrender/LICENSE',
  'tslib.txt': 'tslib/LICENSE.txt',
  'tslib-CopyrightNotice.txt': 'tslib/CopyrightNotice.txt',
  'lucide.txt': 'lucide-react/LICENSE',
  'barlow.txt': '@fontsource/barlow/LICENSE',
  'ibm-plex-mono.txt': '@fontsource/ibm-plex-mono/LICENSE',
}

export default defineConfig(({ mode }) => ({
  plugins: [react(), {
    name: 'licenses',
    apply: 'build',
    generateBundle() {
      for (const [name, path] of Object.entries(notices)) {
        const source = path.startsWith('../') ? path : './node_modules/' + path
        this.emitFile({ type: 'asset', fileName: 'licenses/' + name, source: readFileSync(new URL(source, import.meta.url)) })
      }
    },
  }],
  base: './',
  define: { __REPLAY__: JSON.stringify(mode === 'replay') },
  publicDir: mode === 'replay' ? 'public' : false,
  server: { proxy: { '/api': { target: 'http://127.0.0.1:8765', ws: true } } },
  preview: { proxy: { '/api': { target: 'http://127.0.0.1:8765', ws: true } } },
  build: { rolldownOptions: { output: { codeSplitting: {
    groups: [{ name: 'chart-renderer', test: /node_modules[\\/]zrender[\\/]/ }],
  } } } },
}))
