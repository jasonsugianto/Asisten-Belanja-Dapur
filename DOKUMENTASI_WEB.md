# Dokumentasi Web TrolleyTalk (Vite + sherpa-onnx WebAssembly + Vercel)

Versi web TrolleyTalk menjalankan M1 Zipformer streaming hasil fine-tune (int8) di browser pengguna.
Vercel hanya melayani berkas statis, dan tidak ada server ASR di belakangnya.

```
LAPTOP                         HUGGING FACE                         COLAB                     VERCEL
unggah_model_hf.py ──onnx/──>  <user>/trolleytalk-m1  ──onnx──>  build sherpa-onnx WASM
                               wasm/...asr.data  <──── .data ──  (emscripten)
web/public/sherpa/  <──────────────── 3 berkas kecil (.js, .js, .wasm) ───┘
git push  ─────────────────────────────────────────────────────────────────────────>  build Vite, deploy
browser pengguna: HTML/JS/WASM dari Vercel + model .data (±127 MB, sekali) dari Hugging Face
```

| Berkas | Isi | Lokasi |
|---|---|---|
| `sherpa-onnx-asr.js` | API JavaScript sherpa-onnx | `web/public/sherpa/` (Git, Vercel) |
| `sherpa-onnx-wasm-main-asr.js` | Loader emscripten, termasuk daftar isi `.data` | `web/public/sherpa/` |
| `sherpa-onnx-wasm-main-asr.wasm` | sherpa-onnx + onnxruntime | `web/public/sherpa/` |
| `sherpa-onnx-wasm-main-asr.data` | encoder/decoder/joiner int8 + tokens (±127 MB) | Hugging Face, karena melewati batas 100 MB per berkas di GitHub |

Keempat berkas ini berasal dari satu build yang sama. Loader `.js` menyimpan daftar isi `.data`, jadi
kalau modelnya diganti, keempat berkas juga ikut dibuat ulang.

Model yang dipakai adalah M1 fine-tune putaran 2 (fold2), karena loss val-nya paling rendah (0,144).

---

## 1. Model disimpan di Hugging Face

Model fold2 diunggah dari laptop ke repo Hugging Face dengan `unggah_model_hf.py`, memakai token bertipe
Write.

| Hal | Nilai |
|---|---|
| Repo Hugging Face | `kalvaa/trolleytalk-m1` |
| Visibilitas | Publik, agar browser bisa mengunduh model tanpa login |
| Isi folder `onnx/` | `encoder-epoch-16-avg-1.int8.onnx`, `decoder-...int8.onnx`, `joiner-...int8.onnx`, `tokens.txt`, `info.json` |
| Isi folder `wasm/` | `sherpa-onnx-wasm-main-asr.data` (diunggah setelah build, lihat bagian 2) |

## 2. Build sherpa-onnx WebAssembly di Colab

Build dikerjakan dengan notebook [`colab/sherpa_onnxWebAssembly.ipynb`](colab/sherpa_onnxWebAssembly.ipynb) di runtime Colab biasa (CPU), karena GPU tidak dibutuhkan.

| Hal | Nilai |
|---|---|
| Sumber sherpa-onnx | `k2-fsa/sherpa-onnx`, commit `da127d8` ("Validate VAD configs against the HarmonyOS resource manager before loading", #4477) |
| Versi emscripten | 4.0.23, diambil dari workflow WASM di repo sherpa-onnx (pemasangan 1 menit) |
| Skrip build | `build-wasm-simd-asr.sh` |
| Lama build | 25 menit 59 detik |

Encoder, decoder, dan joiner int8 dari Hugging Face disalin ke `wasm/asr/assets` dengan nama
`encoder.onnx`, `decoder.onnx`, `joiner.onnx`, dan `tokens.txt`. Nama ini dipakai karena konfigurasi
bawaan sherpa-onnx WASM mencarinya.

Hasil build lalu diperiksa. `sherpa-onnx-asr.js` memuat `createOnlineRecognizer`, `./encoder.onnx`,
`./tokens.txt`, `getResult`, dan `inputFinished`. Loader-nya memakai `getPreloadedPackage` dan tidak memakai
`SharedArrayBuffer`. Kode web di `src/asr.js` disesuaikan dengan API versi ini.

Berkas `.data` diunggah ke folder `wasm/` di repo Hugging Face. Alamat unduhnya ditulis sebagai URL bawaan
di `web/src/config.js`:

```
https://huggingface.co/kalvaa/trolleytalk-m1/resolve/main/wasm/sherpa-onnx-wasm-main-asr.data
```

Pengguna tidak bisa mengganti URL ini dari aplikasi. Variabel lingkungan `VITE_MODEL_DATA_URL` bersifat
opsional; kalau diisi, nilainya menimpa URL bawaan saat build.

Tiga berkas kecil lainnya (`.js`, `.js`, `.wasm`) diunduh dan dimasukkan ke `web/public/sherpa/`.

## 3. Uji di laptop

Web dijalankan di laptop dengan Node.js v24.18.0 dan Vite 7.

- `ekspor_nlu_web.py` membuat `web/public/nlu_patterns.json`, berisi fonem setiap barang dan kata perintah
  dari g2p_id: 93 pola (67 di antaranya untuk barang dan nama lainnya) dan 7 pasangan fonem berbiaya murah.
- `npm run cek-nlu` membandingkan NLU JavaScript dengan NLU Python pada 400 rekaman. Hasilnya 400 sama dan
  0 beda, jadi akurasi dari evaluasi berlaku juga untuk aplikasi.
- Di dev server lokal, web berjalan dan model berhasil dimuat di Chrome.
- Build produksi (`npm run build`) selesai tanpa error: ya.

Berkas `web/public/sherpa/`, `web/public/nlu_patterns.json`, dan `web/package-lock.json` di-commit ke repo.
`.env.local` (bila dipakai untuk mengisi `VITE_MODEL_DATA_URL`) tidak ikut karena ada di `.gitignore`.

## 4. Deploy ke Vercel

Proyek Vercel dibuat dari repo GitHub `Asisten-Belanja-Dapur`.

| Pengaturan | Nilai |
|---|---|
| Root Directory | `web` |
| Framework Preset | Vite |
| Build command | `npm run build` |
| Output | `dist` |
| Environment variable | `VITE_MODEL_DATA_URL` (opsional) berisi alamat `.data` di bagian 2; tanpa variabel ini dipakai URL bawaan di `src/config.js` |
| Branch produksi | `main` |
| URL produksi | https://asisten-belanja-dapur.vercel.app |

## 5. Uji di situs produksi

Setelah deploy, situs produksi dicoba di laptop yang sama (Intel Core i7-13620H, RAM 16 GB, Windows 11) dengan
Chrome 158.0.8127.108. Sebelum mencoba, model lama di penyimpanan browser dihapus lewat Pengaturan, riwayat
dikosongkan, dan pengaturan dibiarkan bawaan (jeda diam 700 ms, sensitivitas sedang).

| No | Ucapan | Hasil | Latensi |
|---|---|---|---|
| 1 | "Tolong catat susu dan telur" | Tambah susu, telur (benar) | 76 ms |
| 2 | "Telur sudah diambil" | Centang telur (benar) | 79 ms |
| 3 | "Batal beli susu" | Hapus susu (benar) | 76 ms |
| 4 | "Beli bawang merah, cabai, dan tomat" | Tambah cabai, tomat. Bawang merah terlewat (`b ə l i \| b a w a ŋ \| b ə r a \| ...`) | 47 ms |
| 5 | "Tambahin tepung terigu sama mentega" | Tambah tepung terigu, mentega (benar) | 80 ms |
| 6 | "Perlu sabun cuci piring dan tisu" | Tambah sabun cuci piring, tisu, dan telur. "Perlu" terdengar `t e l u`, sehingga telur ikut masuk | 40 ms |
| 7 | "Bawang merah udah dapat" | Centang bawang merah (benar) | 86 ms |
| 8 | "Tomat sudah diambil" | Centang tomat (benar) | 81 ms |
| 9 | "Nggak jadi beli tisu" | Hapus tisu (benar) | 77 ms |
| 10 | "Catat kangkung sama tahu" | Tambah kangkung, tahu (benar) | 42 ms |

Delapan dari sepuluh perintah dikenali benar seluruhnya, termasuk ketiga kalimat utama. Riwayat juga mencatat
satu entri "Tidak dikenali" (fonem `m e | l a i`, 40 ms) yang bukan perintah dari daftar di atas, kemungkinan
potongan suara di antara dua perintah. Latensi 11 entri di Riwayat berkisar 40–86 ms dengan median 76 ms.

Setiap push ke `main` memicu deployment baru. URL model (bawaan di `src/config.js` atau dari
`VITE_MODEL_DATA_URL`) dimasukkan ke kode saat build, jadi perubahannya baru berlaku setelah deploy ulang.

---

## Cara kerjanya di browser

1. Saat mikrofon pertama kali diketuk, `.data` diunduh dari Hugging Face dan disimpan di Cache Storage
   browser, lalu sherpa-onnx WASM dimuat. Kunjungan berikutnya mengambil model dari cache.
2. Audio dari mikrofon diturunkan ke 16 kHz dan dipotong per 100 ms. Ucapan dianggap mulai kalau ada
   200 ms suara di atas derau latar. Selama orang bicara, audio langsung diteruskan ke model (streaming).
3. Setelah diam selama jeda diam (bawaan 700 ms, bisa diubah di Pengaturan), ucapan ditutup dengan cara
   yang sama seperti `run_m1_zipformer.py`: padding 0,4 detik, `inputFinished()`, lalu dekode terakhir.
4. Fonem hasilnya diolah `web/src/nlu.js` (port dari `nlu_phoneme.parse_phonemes`), kemudian perintah
   tambah, centang, atau hapus diterapkan ke daftar.
5. Daftar, riwayat, dan pengaturan disimpan di `localStorage`.

Latensi yang ditampilkan di tab Riwayat dihitung dari datangnya potongan audio terakhir sampai daftar
selesai diperbarui (dekode akhir ditambah NLU), tanpa jeda diam. Di browser angkanya lebih besar dari
56 ms di laptop (evaluasi dengan onnxruntime native), karena WASM jalan di satu thread dan ditambah waktu NLU.

| Perangkat dan browser | Median latensi di tab Riwayat |
|---|---|
| Laptop i7-13620H, Windows 11, Chrome 158.0.8127.108 | 76 ms (11 entri, 40–86 ms) |

## Batasan

- Unduhan pertama sekitar 127 MB. Mode privat/incognito tidak menyimpan cache, jadi model diunduh lagi
  setiap kali.
- Browser harus mendukung WebAssembly SIMD dan AudioWorklet (Chrome, Edge, Firefox, atau Safari versi
  baru). Di iPhone dengan memori kecil, model sebesar ini bisa gagal dimuat.
- Awal dan akhir ucapan dideteksi dari energi suara, sehingga mudah terganggu di tempat ramai. Jeda diam
  dan sensitivitas bisa diatur di Pengaturan.
- Yang dikenali hanya 50 barang di `nlu.py`. Aplikasi hanya mencatat nama barang; jumlah atau satuan
  ("dua liter") tidak dibaca dari suara dan tidak bisa diisi manual.
- URL model tetap (bawaan) dan tidak bisa diganti pengguna dari Pengaturan.

## Isi folder `web/`

| Berkas | Isi |
|---|---|
| `index.html`, `src/style.css` | Halaman dan gaya (palet warna TrolleyTalk) |
| `src/main.js` | Tampilan: Beranda, Daftar, Riwayat, Pengaturan, detail barang, notifikasi |
| `src/config.js` | URL model bawaan (bisa ditimpa `VITE_MODEL_DATA_URL` saat build) dan ukuran model |
| `src/asr.js` | Unduh dan cache model, memuat sherpa-onnx WASM |
| `src/voice.js` | Mikrofon, konversi ke 16 kHz, deteksi awal/akhir ucapan, streaming ke model |
| `src/nlu.js` | NLU fonem (port dari Python) |
| `src/store.js` | Daftar belanja, riwayat, pengaturan (`localStorage`) |
| `src/catalog.js` | 50 barang beserta kategori dan ikonnya |
| `public/pcm-worklet.js` | AudioWorklet untuk mengambil audio |
| `public/nlu_patterns.json` | Dibuat oleh `ekspor_nlu_web.py` |
| `public/sherpa/` | 3 berkas hasil build di Colab |
| `scripts/cek_nlu.mjs` | Membandingkan NLU JavaScript dengan hasil Python |
