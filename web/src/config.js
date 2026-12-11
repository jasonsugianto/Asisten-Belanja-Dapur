// URL berkas model WebAssembly (.data) di Hugging Face. Pengguna tidak bisa menggantinya dari aplikasi.
// Variabel lingkungan Vercel VITE_MODEL_DATA_URL (opsional) menimpa URL bawaan saat build.
export const URL_MODEL_BAWAAN = import.meta.env?.VITE_MODEL_DATA_URL
  || 'https://huggingface.co/kalvaa/trolleytalk-m1/resolve/main/wasm/sherpa-onnx-wasm-main-asr.data';
export const UKURAN_MODEL_MB = 127;
