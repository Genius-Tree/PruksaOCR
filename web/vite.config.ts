import { defineConfig } from 'vite';
import { copyFileSync, mkdirSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';

const ORT_RUNTIME_FILES = [
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
];

/**
 * Copies only the required ONNX Runtime Web WASM/JSEP runtime binaries into public/ort (dev)
 * and dist/ort (build) so GitHub Pages serves them directly with zero external JS CDN risk.
 */
function copyOrtAssets() {
  const copyTo = (destDir: string) => {
    const srcDir = resolve(__dirname, 'node_modules/onnxruntime-web/dist');
    if (!existsSync(srcDir)) return;
    mkdirSync(destDir, { recursive: true });
    for (const file of ORT_RUNTIME_FILES) {
      const src = resolve(srcDir, file);
      if (existsSync(src)) {
        copyFileSync(src, resolve(destDir, file));
      }
    }
  };
  return {
    name: 'copy-ort-wasm',
    buildStart() {
      copyTo(resolve(__dirname, 'public/ort'));
    },
    closeBundle() {
      copyTo(resolve(__dirname, 'dist/ort'));
    },
  };
}

export default defineConfig(({ mode }) => ({
  base: mode === 'production' ? '/PruksaOCR/' : '/',
  plugins: [copyOrtAssets()],
  build: {
    target: 'es2022',
    sourcemap: false,
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
}));
