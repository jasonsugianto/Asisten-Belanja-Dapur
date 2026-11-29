// URL berkas model WebAssembly (.data) di Hugging Face. Atur lewat variabel lingkungan Vercel
// VITE_MODEL_DATA_URL, atau isi langsung di Pengaturan aplikasi (disimpan di browser).
// Contoh: https://huggingface.co/<user>/trolleytalk-m1/resolve/main/wasm/sherpa-onnx-wasm-main-asr.data
export const URL_MODEL_BAWAAN = import.meta.env?.VITE_MODEL_DATA_URL || '';
export const UKURAN_MODEL_MB = 127;
