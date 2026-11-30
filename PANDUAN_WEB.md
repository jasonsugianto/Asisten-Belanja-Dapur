# Panduan Web TrolleyTalk (Vite + sherpa-onnx WebAssembly + Vercel)

Web TrolleyTalk menjalankan **M1 Zipformer streaming fine-tune (int8)** langsung di browser pengguna.
Vercel hanya menyajikan berkas statis; tidak ada server ASR.

```
LAPTOP                         HUGGING FACE                         COLAB                     VERCEL
unggah_model_hf.py ──onnx/──>  <user>/trolleytalk-m1  ──onnx──>  build sherpa-onnx WASM
                               wasm/...asr.data  <──── .data ──  (emscripten)
web/public/sherpa/  <──────────────── 3 berkas kecil (.js, .js, .wasm) ───┘
git push  ─────────────────────────────────────────────────────────────────────────>  build Vite, deploy
browser pengguna: HTML/JS/WASM dari Vercel + model .data (±127 MB, sekali) dari Hugging Face
```

| Berkas | Isi | Disimpan di |
|---|---|---|
| `sherpa-onnx-asr.js` | API JavaScript sherpa-onnx | `web/public/sherpa/` (Git, Vercel) |
| `sherpa-onnx-wasm-main-asr.js` | Loader emscripten (berisi daftar isi `.data`) | `web/public/sherpa/` |
| `sherpa-onnx-wasm-main-asr.wasm` | sherpa-onnx + onnxruntime | `web/public/sherpa/` |
| `sherpa-onnx-wasm-main-asr.data` | encoder/decoder/joiner int8 + tokens (±127 MB) | Hugging Face (lebih dari batas 100 MB GitHub) |

Keempat berkas **harus dari satu build yang sama**. Kalau model diganti, ulangi langkah 2 dan ganti keempatnya.

Model yang dipakai: **fold2** (loss val terendah, 0,146). Folder `models/m1_ft/fold2/` ada di laptop dari hasil fine-tune sebelumnya.

---

## Langkah 1. Laptop: simpan model di Hugging Face

1. Buat akun di https://huggingface.co (kalau belum).
2. Buat token: https://huggingface.co/settings/tokens → **Create new token** → tipe **Write** → salin tokennya.
3. Login dan unggah:
```powershell
cd E:\speech\belanja_asr
git pull origin feat/m2-wav2vec2-bilstm-ctc
pip install -U huggingface_hub
hf auth login
python unggah_model_hf.py --repo <user>/trolleytalk-m1
```
Ganti `<user>` dengan username Hugging Face Anda. Kalau perintah `hf` tidak ada, pakai `huggingface-cli login`.
Saat diminta token, tempel token Write tadi (tidak terlihat saat diketik, itu normal). Jawab `n` untuk "Add token as git credential".

Hasil yang diharapkan: daftar berkas berisi `README.md`, `onnx/encoder-epoch-16-avg-1.int8.onnx`, `onnx/decoder-...`, `onnx/joiner-...`, `onnx/tokens.txt`, `onnx/info.json`.
Repo dibuat **publik**, karena browser pengguna harus bisa mengunduh model tanpa login.

## Langkah 2. Colab: build sherpa-onnx WebAssembly dengan model M1

Runtime biasa (CPU) sudah cukup; GPU tidak dipakai. Jalankan setiap sel berurutan.

**Sel 1. sherpa-onnx dan versi emscripten**
```python
REPO = "<user>/trolleytalk-m1"        # sama dengan langkah 1
!git clone --depth 1 https://github.com/k2-fsa/sherpa-onnx /content/sherpa-onnx
!cd /content/sherpa-onnx && git log --oneline -1 && ls build-wasm-simd-*.sh
import re, glob, pathlib, shutil
alur = "\n".join(pathlib.Path(p).read_text() for p in glob.glob("/content/sherpa-onnx/.github/workflows/*wasm*asr*.y*ml"))
v = re.findall(r"setup-emsdk[\s\S]{0,300}?version:\s*['\"]?([0-9]+\.[0-9]+\.[0-9]+)", alur)
EMSDK = v[0] if v else "4.0.23"
print("versi emsdk:", EMSDK, "(dari workflow sherpa-onnx)" if v else "(cadangan)")
```
Harus muncul `build-wasm-simd-asr.sh` di daftar skrip.

**Sel 2. Pasang emscripten**
```python
!git clone --depth 1 https://github.com/emscripten-core/emsdk /content/emsdk
!cd /content/emsdk && ./emsdk install {EMSDK} && ./emsdk activate {EMSDK}
```

**Sel 3. Salin model M1 ke folder assets**
```python
from huggingface_hub import snapshot_download
src = pathlib.Path(snapshot_download(REPO, allow_patterns=["onnx/*"])) / "onnx"
A = pathlib.Path("/content/sherpa-onnx/wasm/asr/assets")
for bagian in ("encoder", "decoder", "joiner"):
    f = next(src.glob(f"{bagian}-*.int8.onnx")); shutil.copy(f, A / f"{bagian}.onnx"); print(f.name, "->", f"{bagian}.onnx")
shutil.copy(src / "tokens.txt", A / "tokens.txt")
!ls -la {A}
```
Nama `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `tokens.txt` wajib persis begitu: konfigurasi bawaan sherpa-onnx WASM mencari nama ini.

**Sel 4. Build (beberapa menit sampai ±30 menit)**
```python
!bash -c "source /content/emsdk/emsdk_env.sh && cd /content/sherpa-onnx && ./build-wasm-simd-asr.sh" > /content/build.log 2>&1; echo "exit $?"
!tail -25 /content/build.log
```
Harus `exit 0`. Kalau gagal, kirim 25 baris terakhir `build.log`.

**Sel 5. Periksa hasil build**
```python
OUT = sorted(pathlib.Path("/content/sherpa-onnx").glob("build-wasm-simd-asr/**/sherpa-onnx-wasm-main-asr.data"))[0].parent
print(OUT); !ls -la {OUT}
api = (OUT / "sherpa-onnx-asr.js").read_text(); main = (OUT / "sherpa-onnx-wasm-main-asr.js").read_text()
for k in ["createOnlineRecognizer", "./encoder.onnx", "./tokens.txt", "getResult", "inputFinished"]:
    print(f"{k:24s}", k in api)
print("getPreloadedPackage     ", "getPreloadedPackage" in main)
print("SharedArrayBuffer       ", "SharedArrayBuffer" in main, "(harus False)")
```
Semua harus `True`, kecuali `SharedArrayBuffer` yang harus `False`. Kalau ada yang berbeda, **hentikan** dan kirim keluarannya: web perlu disesuaikan dengan versi sherpa-onnx itu.

**Sel 6. Unggah `.data` ke Hugging Face**
```python
from huggingface_hub import login, HfApi
login()                                # tempel token Write
HfApi().upload_file(path_or_fileobj=str(OUT / "sherpa-onnx-wasm-main-asr.data"),
                    path_in_repo="wasm/sherpa-onnx-wasm-main-asr.data", repo_id=REPO,
                    commit_message="sherpa-onnx WASM data (M1 fold2)")
URL_DATA = f"https://huggingface.co/{REPO}/resolve/main/wasm/sherpa-onnx-wasm-main-asr.data"
print(URL_DATA)
```
Catat `URL_DATA`. Ini nilai `VITE_MODEL_DATA_URL` di langkah 3 dan 4.

**Sel 7. Unduh 3 berkas kecil**
```python
!cd {OUT} && zip -j /content/sherpa_web.zip sherpa-onnx-asr.js sherpa-onnx-wasm-main-asr.js sherpa-onnx-wasm-main-asr.wasm && ls -la /content/sherpa_web.zip
from google.colab import files; files.download("/content/sherpa_web.zip")
```

## Langkah 3. Laptop: siapkan dan coba web

Butuh Node.js 20.19 atau lebih baru (https://nodejs.org, versi LTS).
```powershell
cd E:\speech\belanja_asr
tar -xf $HOME\Downloads\sherpa_web.zip -C web\public\sherpa
python ekspor_nlu_web.py
cd web
npm install
npm run cek-nlu
Set-Content .env.local "VITE_MODEL_DATA_URL=<URL_DATA dari Sel 6>"
npm run dev
```
- `ekspor_nlu_web.py` membuat `web/public/nlu_patterns.json` (fonem setiap barang dan kata perintah dari g2p_id).
- `npm run cek-nlu` harus diakhiri `400 rekaman, 400 sama, 0 beda`: NLU JavaScript sama persis dengan NLU Python yang dipakai di evaluasi.
- Buka http://localhost:5173 di Chrome. Ketuk mikrofon: model diunduh sekali (±127 MB), lalu izinkan mikrofon.
  Coba "Tolong catat susu dan telur", "Telur sudah diambil", "Batal beli susu".
- Buka tab **Riwayat** untuk melihat fonem yang terdengar dan latensi setiap perintah.

Kalau sudah benar, hentikan dengan Ctrl+C, lalu cek build produksi:
```powershell
npm run build
```

Commit hasilnya (`.env.local` tidak ikut karena ada di `.gitignore`):
```powershell
cd E:\speech\belanja_asr
git add web/public/sherpa web/public/nlu_patterns.json web/package-lock.json
git commit -m "Web: berkas sherpa-onnx WASM dan pola NLU"
git pull origin feat/m2-wav2vec2-bilstm-ctc
git push origin feat/m2-wav2vec2-bilstm-ctc
```

## Langkah 4. Vercel: deploy

1. Masuk ke https://vercel.com dengan akun GitHub → **Add New… → Project** → pilih repo `Asisten-Belanja-Dapur` → **Import**.
2. **Root Directory**: klik Edit → pilih `web`. **Framework Preset**: Vite (biasanya terdeteksi otomatis). Build `npm run build`, output `dist` (bawaan).
3. **Environment Variables**: `VITE_MODEL_DATA_URL` = URL_DATA dari Sel 6.
4. Klik **Deploy**.

Vercel membuat deployment **Production** dari branch `main`. Selama kode masih di `feat/m2-wav2vec2-bilstm-ctc`, setiap push ke branch itu menghasilkan URL **Preview** (lihat tab Deployments). Setelah PR #1 di-merge ke `main`, URL produksi ikut diperbarui.
Kalau `VITE_MODEL_DATA_URL` diubah, deploy ulang (Deployments → ⋯ → Redeploy), karena nilainya dimasukkan saat build.

---

## Cara kerja di browser

1. Ketuk mikrofon pertama kali: `.data` diunduh dari Hugging Face, disimpan di Cache Storage browser, lalu sherpa-onnx WASM dimuat. Kunjungan berikutnya memuat model dari cache tanpa unduh ulang.
2. Audio mikrofon diturunkan ke 16 kHz dan dibagi per 100 ms. Ucapan dimulai setelah 200 ms suara di atas derau latar, dan diumpankan ke model selama orang bicara (streaming).
3. Setelah diam selama **jeda diam** (bawaan 700 ms, bisa diubah di Pengaturan), ucapan diakhiri seperti `run_m1_zipformer.py`: padding 0,4 detik, `inputFinished()`, dekode terakhir.
4. Fonem diproses oleh `web/src/nlu.js` (port `nlu_phoneme.parse_phonemes`), lalu perintah tambah/centang/hapus diterapkan ke daftar.
5. Daftar, riwayat, dan pengaturan disimpan di `localStorage`.

**Latensi** yang ditampilkan dihitung sejak potongan audio terakhir tiba sampai daftar diperbarui (dekode akhir + NLU), sama dengan cara ukur M1 di laptop ditambah NLU. Jeda diam tidak termasuk. Angka di browser biasanya lebih besar daripada 31 ms di laptop, karena WASM berjalan satu thread dan lebih lambat dari onnxruntime native. Ukur di perangkat target dan catat median dari tab Riwayat.

## Batasan

- Unduhan pertama ±127 MB. Mode privat/incognito tidak menyimpan cache, jadi model diunduh ulang setiap kali.
- Butuh browser dengan WebAssembly SIMD dan AudioWorklet (Chrome/Edge/Firefox/Safari versi baru). Di iPhone dengan memori kecil, model sebesar ini bisa gagal dimuat; uji dulu.
- Deteksi awal/akhir ucapan memakai energi suara. Di tempat bising, naikkan jeda diam atau turunkan sensitivitas di Pengaturan.
- Hanya 50 barang di `nlu.py` yang dikenali; jumlah barang ("dua liter") tidak dibaca dari suara, tetapi bisa diisi manual di detail barang.

## Struktur `web/`

| Berkas | Isi |
|---|---|
| `index.html`, `src/style.css` | Halaman dan gaya (palet TrolleyTalk) |
| `src/main.js` | Tampilan: Beranda, Daftar, Riwayat, Pengaturan, detail barang, notifikasi |
| `src/asr.js` | Unduh + cache model, muat sherpa-onnx WASM |
| `src/voice.js` | Mikrofon, 16 kHz, deteksi awal/akhir ucapan, streaming ke model |
| `src/nlu.js` | NLU fonem (port dari Python) |
| `src/store.js` | Daftar belanja, riwayat, pengaturan (`localStorage`) |
| `src/catalog.js` | 50 barang, kategori, ikon |
| `public/pcm-worklet.js` | AudioWorklet pengambil audio |
| `public/nlu_patterns.json` | Dibuat `ekspor_nlu_web.py` |
| `public/sherpa/` | 3 berkas hasil build Colab |
| `scripts/cek_nlu.mjs` | Bandingkan NLU JavaScript dengan hasil Python |
