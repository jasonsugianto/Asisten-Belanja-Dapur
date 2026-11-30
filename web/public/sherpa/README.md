# Berkas sherpa-onnx WebAssembly

Salin tiga berkas hasil build Colab (lihat `PANDUAN_WEB.md`, langkah 2) ke folder ini:

- `sherpa-onnx-asr.js`
- `sherpa-onnx-wasm-main-asr.js`
- `sherpa-onnx-wasm-main-asr.wasm`

Berkas keempat, `sherpa-onnx-wasm-main-asr.data` (berisi model, ±127 MB), **tidak** disimpan di sini.
Berkas itu diunggah ke Hugging Face dan diunduh oleh browser dari URL `VITE_MODEL_DATA_URL`.
Keempat berkas harus berasal dari build yang sama.
