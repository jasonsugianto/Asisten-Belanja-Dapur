# Dokumentasi Web TrolleyTalk (Vite + sherpa-onnx WebAssembly + Vercel)

Versi web TrolleyTalk menjalankan M1 Zipformer streaming hasil fine-tune (int8) di browser pengguna.
Vercel hanya melayani berkas statis. Tidak ada server ASR di belakangnya.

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

Keempat berkas ini harus berasal dari build yang sama. Jadi kalau modelnya diganti, ulangi langkah 2 dan
ganti keempat berkas sekaligus.

Model yang dipakai adalah fold2, karena loss val-nya paling rendah (0,146). Folder `models/m1_ft/fold2/`
sudah ada di laptop dari proses fine-tune sebelumnya.

---

## Langkah 1. Laptop: simpan model di Hugging Face

1. Buat akun di https://huggingface.co kalau belum punya.
2. Buat token di https://huggingface.co/settings/tokens → Create new token → pilih tipe Write → salin tokennya.
3. Login, lalu unggah:
```powershell
cd E:\speech\belanja_asr
git pull origin main
pip install -U huggingface_hub
hf auth login
python unggah_model_hf.py --repo <user>/trolleytalk-m1
```
Ganti `<user>` dengan username Hugging Face. Kalau perintah `hf` tidak dikenal, pakai
`huggingface-cli login`. Waktu diminta token, tempel token Write tadi. Token memang tidak kelihatan saat
diketik. Untuk pertanyaan "Add token as git credential", jawab `n`.

Setelah selesai, daftar berkas di repo Hugging Face seharusnya berisi `README.md`,
`onnx/encoder-epoch-16-avg-1.int8.onnx`, `onnx/decoder-...`, `onnx/joiner-...`, `onnx/tokens.txt`, dan
`onnx/info.json`. Repo itu dibuat publik supaya browser pengguna bisa mengunduh model tanpa login.

## Langkah 2. Colab: build sherpa-onnx WebAssembly berisi model M1

Runtime CPU biasa sudah cukup karena GPU tidak dipakai. Jalankan sel sesuai urutan.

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
Di daftar skrip harus ada `build-wasm-simd-asr.sh`.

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
Nama berkasnya harus persis `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, dan `tokens.txt`, sebab
konfigurasi bawaan sherpa-onnx WASM mencari nama-nama itu.

**Sel 4. Build (bisa beberapa menit, paling lama sekitar 30 menit)**
```python
!bash -c "source /content/emsdk/emsdk_env.sh && cd /content/sherpa-onnx && ./build-wasm-simd-asr.sh" > /content/build.log 2>&1; echo "exit $?"
!tail -25 /content/build.log
```
Hasil yang diharapkan `exit 0`. Kalau gagal, 25 baris terakhir `build.log` biasanya sudah cukup untuk
mencari penyebabnya.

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
Semua baris harus `True`, kecuali `SharedArrayBuffer` yang harus `False`. Kalau ada yang tidak sesuai,
jangan lanjut dulu. Kode web perlu disesuaikan dengan versi sherpa-onnx tersebut.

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
Simpan `URL_DATA`. Nilai ini dipakai sebagai `VITE_MODEL_DATA_URL` di langkah 3 dan 4.

**Sel 7. Unduh 3 berkas kecil**
```python
!cd {OUT} && zip -j /content/sherpa_web.zip sherpa-onnx-asr.js sherpa-onnx-wasm-main-asr.js sherpa-onnx-wasm-main-asr.wasm && ls -la /content/sherpa_web.zip
from google.colab import files; files.download("/content/sherpa_web.zip")
```

## Langkah 3. Laptop: siapkan dan coba web

Perlu Node.js 20.19 atau yang lebih baru (versi LTS dari https://nodejs.org).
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
- `ekspor_nlu_web.py` membuat `web/public/nlu_patterns.json`, isinya fonem untuk setiap barang dan kata
  perintah, diambil dari g2p_id.
- `npm run cek-nlu` harus berakhir dengan `400 rekaman, 400 sama, 0 beda`. Artinya NLU versi JavaScript
  memberi hasil yang sama persis dengan NLU Python yang dipakai saat evaluasi.
- Buka http://localhost:5173 di Chrome, lalu ketuk tombol mikrofon. Model akan diunduh sekali (±127 MB),
  setelah itu izinkan akses mikrofon. Coba ucapkan "Tolong catat susu dan telur", "Telur sudah diambil",
  atau "Batal beli susu".
- Tab Riwayat menampilkan fonem yang tertangkap dan latensi tiap perintah.

Kalau semuanya sudah jalan, hentikan dengan Ctrl+C dan coba build produksinya:
```powershell
npm run build
```

Lalu commit. `.env.local` tidak ikut ter-commit karena sudah masuk `.gitignore`.
```powershell
cd E:\speech\belanja_asr
git add web/public/sherpa web/public/nlu_patterns.json web/package-lock.json
git commit -m "Web: berkas sherpa-onnx WASM dan pola NLU"
git pull origin main
git push origin main
```

## Langkah 4. Vercel: deploy

1. Login ke https://vercel.com memakai akun GitHub → Add New… → Project → pilih repo `Asisten-Belanja-Dapur` → Import.
2. Di Root Directory, klik Edit lalu pilih `web`. Framework Preset diisi Vite (biasanya terdeteksi
   sendiri). Build command `npm run build`, output `dist` (bawaan).
3. Di Environment Variables, isi `VITE_MODEL_DATA_URL` dengan URL_DATA dari Sel 6.
4. Klik Deploy.

Vercel membuat deployment Production dari branch `main`, jadi setiap push ke `main` langsung memperbarui
situsnya. Kalau `VITE_MODEL_DATA_URL` diganti, lakukan deploy ulang (Deployments → ⋯ → Redeploy), karena
nilai itu baru dimasukkan ke kode saat build.

---

## Cara kerjanya di browser

1. Saat mikrofon pertama kali diketuk, `.data` diunduh dari Hugging Face dan disimpan di Cache Storage
   browser, lalu sherpa-onnx WASM dimuat. Kunjungan berikutnya mengambil model dari cache, tanpa unduh lagi.
2. Audio dari mikrofon diturunkan ke 16 kHz dan dipotong per 100 ms. Ucapan dianggap mulai kalau ada
   200 ms suara di atas derau latar. Selama orang bicara, audio langsung diteruskan ke model (streaming).
3. Kalau sudah diam selama jeda diam (bawaannya 700 ms, bisa diubah di Pengaturan), ucapan ditutup dengan
   cara yang sama seperti `run_m1_zipformer.py`: tambah padding 0,4 detik, panggil `inputFinished()`, lalu
   dekode terakhir.
4. Fonem hasilnya diolah `web/src/nlu.js` (port dari `nlu_phoneme.parse_phonemes`). Setelah itu perintah
   tambah, centang, atau hapus diterapkan ke daftar.
5. Daftar, riwayat, dan pengaturan disimpan di `localStorage`.

Latensi yang ditampilkan dihitung dari datangnya potongan audio terakhir sampai daftar selesai diperbarui
(dekode akhir ditambah NLU). Cara ukurnya sama dengan M1 di laptop, hanya ditambah NLU, dan jeda diam
tidak dihitung. Angka di browser biasanya lebih besar dari 31 ms di laptop karena WASM jalan di satu
thread dan memang lebih lambat dari onnxruntime native. Sebaiknya ukur di perangkat yang benar-benar
dipakai, lalu ambil mediannya dari tab Riwayat.

## Batasan

- Unduhan pertama sekitar 127 MB. Mode privat/incognito tidak menyimpan cache, jadi modelnya diunduh lagi
  setiap kali.
- Browser harus mendukung WebAssembly SIMD dan AudioWorklet (Chrome, Edge, Firefox, atau Safari versi
  baru). Di iPhone yang memorinya kecil, model sebesar ini bisa gagal dimuat, jadi coba dulu.
- Awal dan akhir ucapan dideteksi dari energi suara. Di tempat yang ramai, naikkan jeda diam atau turunkan
  sensitivitas di Pengaturan.
- Yang dikenali hanya 50 barang di `nlu.py`. Jumlah barang ("dua liter") tidak dibaca dari suara, tetapi
  bisa diisi manual di detail barang.

## Isi folder `web/`

| Berkas | Isi |
|---|---|
| `index.html`, `src/style.css` | Halaman dan gaya (palet warna TrolleyTalk) |
| `src/main.js` | Tampilan: Beranda, Daftar, Riwayat, Pengaturan, detail barang, notifikasi |
| `src/asr.js` | Unduh dan cache model, memuat sherpa-onnx WASM |
| `src/voice.js` | Mikrofon, konversi ke 16 kHz, deteksi awal/akhir ucapan, streaming ke model |
| `src/nlu.js` | NLU fonem (port dari Python) |
| `src/store.js` | Daftar belanja, riwayat, pengaturan (`localStorage`) |
| `src/catalog.js` | 50 barang beserta kategori dan ikonnya |
| `public/pcm-worklet.js` | AudioWorklet untuk mengambil audio |
| `public/nlu_patterns.json` | Dibuat oleh `ekspor_nlu_web.py` |
| `public/sherpa/` | 3 berkas hasil build di Colab |
| `scripts/cek_nlu.mjs` | Membandingkan NLU JavaScript dengan hasil Python |
