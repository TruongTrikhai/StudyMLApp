import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import mdx from '@mdx-js/rollup'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'

export default defineConfig({
  plugins: [mdx({ remarkPlugins: [remarkMath], rehypePlugins: [rehypeKatex] }), react()],
  optimizeDeps: {
    include: ['@xyflow/react', 'd3-delaunay', 'three', 'three/examples/jsm/controls/OrbitControls.js', 'three/examples/jsm/lines/Line2.js',
      'three/examples/jsm/lines/LineGeometry.js', 'three/examples/jsm/lines/LineMaterial.js'],
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
})
