# Berkas sherpa-onnx WebAssembly

Folder ini diisi tiga berkas hasil build di Colab (caranya ada di `DOKUMENTASI_WEB.md`, langkah 2):

- `sherpa-onnx-asr.js`
- `sherpa-onnx-wasm-main-asr.js`
- `sherpa-onnx-wasm-main-asr.wasm`

Berkas keempat, `sherpa-onnx-wasm-main-asr.data`, berisi model dan ukurannya sekitar 127 MB, jadi tidak
disimpan di sini. Berkas itu ditaruh di Hugging Face, lalu browser mengunduhnya dari URL bawaan di
`web/src/config.js` (bisa ditimpa `VITE_MODEL_DATA_URL` saat build). Keempat berkas tersebut harus berasal dari satu build yang sama.
