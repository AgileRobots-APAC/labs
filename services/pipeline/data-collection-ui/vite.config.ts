import { reactRouter } from '@react-router/dev/vite'
import tailwindcss from '@tailwindcss/vite'
import path from 'path'
import { defineConfig } from 'vite'
import svgr from 'vite-plugin-svgr'
import tsconfigPaths from 'vite-tsconfig-paths'

export default defineConfig(({ isSsrBuild }) => ({
  resolve: {
    alias: {
      '@': path.resolve(__dirname, 'app'),
    },
    // A single React instance, otherwise hooks fail with "Cannot read properties of null (reading 'useContext')"
    dedupe: ['react', 'react-dom'],
  },
  // Pre-bundle at startup: discovered on the first load click, Vite re-optimizes and reloads the page mid-request.
  // React and the router are listed so a cold cache (fresh container) optimizes them together, not in separate passes
  optimizeDeps: {
    include: [
      'clsx',
      'js-yaml',
      'lucide-react',
      'react',
      'react/jsx-runtime',
      'react/jsx-dev-runtime',
      'react-dom',
      'react-dom/client',
      'react-router',
      'react-router/dom',
    ],
  },
  build: {
    rollupOptions: isSsrBuild
      ? {
          input: './server/app.ts',
        }
      : undefined,
  },
  plugins: [tailwindcss(), reactRouter(), svgr(), tsconfigPaths()],
}))
