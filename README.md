# Asisten Belanja Dapur (TrolleyTalk)

Asisten daftar belanja dengan suara berbahasa Indonesia. Pengguna mengucapkan kalimat seperti
"Beli telur sama ikan" atau "Hapus santan", lalu sistem mengubahnya menjadi **intent**
(`tambah` / `centang` / `hapus`) dan **daftar barang** (50 barang dapur).

Repo ini berisi tiga bagian:

1. **Dataset**: 80 kalimat naskah × 5 pembicara = 400 rekaman.
2. **Eksperimen**: empat model pengenal suara (M0–M3) yang dibandingkan pada 80 rekaman uji yang sama.
3. **Aplikasi web** (`web/`): M1 berjalan langsung di browser (sherpa-onnx WebAssembly), di-deploy ke Vercel.

Hasil akhir (80 rekaman uji, detail di [`dokumentasi_hasil.md`](dokumentasi_hasil.md)):

| Model | Item F1 | Kalimat benar | Latensi p50 |
|---|---|---|---|
| M0 Whisper tiny (+prompt) | 0,855 | 45,0% | 356 ms |
| M1 Zipformer streaming fine-tune (int8), **dipakai di web** | 0,966 | 86,2% | 31 ms |
| M2 wav2vec2 XLS-R Indonesia (fine-tune) | 0,986 | 93,8% | 1761 ms |
| M3 BC-ResNet (kosakata tertutup) | 0,241 | 0,0% | 9 ms |

---

## Mulai dari mana?

| Tujuan | Baca / jalankan |
|---|---|
| Melihat hasil perbandingan model | [`dokumentasi_hasil.md`](dokumentasi_hasil.md) |
| Laporan teknis lengkap | [`laporan_teknis.md`](laporan_teknis.md) |
| Menjalankan web di laptop / deploy | [`PANDUAN_WEB.md`](PANDUAN_WEB.md) |
| Melatih ulang M1 (Colab) | [`PANDUAN_FINETUNE_M1.md`](PANDUAN_FINETUNE_M1.md) |
| Melatih ulang M2 (Colab) | [`PANDUAN_LATIH_M2.md`](PANDUAN_LATIH_M2.md) |
| Mengulang evaluasi dari hasil yang sudah ada | Bagian [Evaluasi](#6-evaluasi-dan-dokumentasi) di bawah |
| Memahami alur lengkap dari nol | Bagian [Alur kerja](#alur-kerja-dari-awal) di bawah |

---

## Struktur folder

Semua skrip Python sengaja diletakkan di **folder akar** dan dijalankan dari sana
(`python nama_skrip.py`). Skrip saling `import` (mis. `from nlu import parse`) dan memakai path relatif
seperti `processed/` dan `hasil/`; panduan Colab juga memanggilnya dari akar repo. Karena itu
pengelompokan di bawah ini bersifat logis, bukan folder fisik.

```
Asisten-Belanja-Dapur/
├── README.md                  ← berkas ini
├── PANDUAN_FINETUNE_M1.md     ← langkah Colab untuk fine-tune M1
├── PANDUAN_LATIH_M2.md        ← langkah Colab untuk fine-tune M2
├── PANDUAN_WEB.md             ← langkah build WASM, Hugging Face, Vercel
├── dokumentasi_hasil.md       ← laporan hasil (dibuat buat_dokumentasi.py)
├── laporan_teknis.md          ← laporan teknis (struktur 8 bab)
│
├── naskah_asli.csv            ← naskah 80 kalimat (ekspor Google Sheet)
├── script.csv                 ← naskah bersih: id, jenis, transcript, items
├── metadata.csv               ← daftar rekaman + durasi (dibuat validasi.py)
├── splits.json                ← pembagian latih/val/uji 5 putaran (dibuat splits.py)
├── segmen.json                ← batas waktu tiap kata, untuk M3 (potong_kata.py + perbaiki_segmen.py)
├── segmen_asli.json           ← cadangan segmen.json sebelum diperbaiki
├── perbandingan_80.csv        ← tabel perbandingan per rekaman (dibuat buat_dokumentasi.py)
│
├── raw/spk01..spk05/          ← rekaman asli (001.wav … 080.wav)
├── raw_backup_format/         ← cadangan file .wav berformat palsu (perbaiki_format.py)
├── processed/spk01..spk05/    ← rekaman 16 kHz mono, dipakai semua model
├── cek_klip/                  ← klip kata untuk didengar manual (periksa_segmen.py)
│
├── models/
│   ├── zipformer_id/          ← M1 ONNX asli bookbot (unduh_model.py)
│   ├── m2/vocab.json          ← kosakata M2 (bobot .pt tidak di-commit)
│   ├── m3_bcresnet_f*.pt      ← bobot M3 per putaran
│   ├── m1_pytorch/            ← (tidak di-commit) checkpoint PyTorch untuk fine-tune
│   └── m1_ft/fold*/           ← (tidak di-commit) M1 fine-tune hasil ekspor_m1.py
│
├── hasil/                     ← keluaran tiap model (CSV per rekaman), dipakai evaluasi
├── hasil_uji/                 ← keluaran mode --uji-cepat (jangan dipakai untuk laporan)
│
├── *.py                       ← skrip, lihat pengelompokan di bawah
└── web/                       ← aplikasi TrolleyTalk (Vite + JavaScript)
```

---

## Peta skrip Python

### Pustaka bersama (di-`import` skrip lain, tidak dijalankan langsung)

| Berkas | Isi |
|---|---|
| `data.py` | Memuat `script.csv` dan daftar rekaman (`load_dataset`) |
| `splits.py` | Pembagian 5 putaran: uji = pembicara baru **dan** kalimat baru. Dijalankan sekali untuk membuat `splits.json` |
| `nlu.py` | Teks → (intent, barang). Berisi `LEXICON` 50 barang + alias |
| `nlu_phoneme.py` | NLU untuk keluaran fonem M1 (butuh `g2p_id_py`) |
| `metrics.py` | Edit distance, F1 barang, statistik latensi |
| `hasil_io.py` | Format CSV di `hasil/` (baca/tulis) |
| `augment.py` | Augmentasi noise dan kecepatan untuk pelatihan |
| `m3_utils.py` | Fungsi M3: penjajaran CTC, fitur mel, dekode |
| `bcresnet.py` | Arsitektur BC-ResNet (M3) |
| `m2_ringan.py` | Pemangkasan lapisan + int8 untuk M2 |

### 1. Persiapan dataset

| Urutan | Berkas | Fungsi |
|---|---|---|
| 1 | `prepare_script.py` | `naskah_asli.csv` → `script.csv` |
| 2 | `perbaiki_format.py` | Perbaiki `.wav` berformat palsu di `raw/` (cadangan ke `raw_backup_format/`) |
| 3 | `validasi.py` | Cocokkan `raw/` dengan naskah → `metadata.csv` |
| 4 | `diagnosa_clipping.py` | Cek clipping satu pembicara (opsional) |
| 5 | `konversi.py` | `raw/` → `processed/` (16 kHz mono, butuh `ffmpeg`) |
| 6 | `cek_processed.py` | Pastikan semua berkas di `processed/` 16 kHz mono |
| 7 | `splits.py` | Buat `splits.json` |

### 2. M0 – Whisper (tanpa pelatihan)

| Berkas | Fungsi |
|---|---|
| `run_m0_whisper.py` | faster-whisper (CPU) + `nlu.py` → `hasil/m0_*.csv` |

### 3. M1 – Zipformer streaming fonem (model yang dipakai di web)

| Berkas | Fungsi | Dijalankan di |
|---|---|---|
| `unduh_model.py` | Unduh ONNX asli → `models/zipformer_id/` | Laptop |
| `cek_fonem.py` | Cek fonem g2p cocok dengan `tokens.txt` | Laptop / Colab |
| `run_m1_zipformer.py` | Inferensi streaming + NLU fonem → `hasil/m1*.csv` | Laptop |
| `tune_kw.py` | Pilih toleransi kata perintah tanpa mengintip pembicara uji | Laptop |
| `unduh_m1_pytorch.py` | Unduh checkpoint PyTorch → `models/m1_pytorch/` | Colab |
| `latih_m1.py` | Fine-tune 5 putaran → `exp_m1/` | Colab (GPU) |
| `ekspor_m1.py` | `exp_m1/` → ONNX `models/m1_ft/fold*/` | Colab |
| `unggah_model_hf.py` | Unggah M1 fine-tune ke Hugging Face untuk web | Laptop |
| `ekspor_nlu_web.py` | Pola NLU fonem → `web/public/nlu_patterns.json` | Laptop |

### 4. M2 – wav2vec2 XLS-R Indonesia

| Berkas | Fungsi |
|---|---|
| `ukur_kecepatan_m2.py` | Ukur latensi varian M2 (tanpa unduh bobot) |
| `latih_m2.py` | Fine-tune 5 putaran (GPU) → `hasil/m2_zeroshot.csv`, `hasil/m2_finetune.csv` |

### 5. M3 – BC-ResNet (kosakata tertutup)

| Urutan | Berkas | Fungsi |
|---|---|---|
| 1 | `potong_kata.py` | Forced alignment → `segmen.json` |
| 2 | `perbaiki_segmen.py` | Perpanjang batas kata (cadangan ke `segmen_asli.json`) |
| 3 | `periksa_segmen.py` | Potong klip ke `cek_klip/` untuk didengar |
| 4 | `latih_m3.py` | Latih dari nol → `hasil/m3_bcresnet.csv`, `models/m3_bcresnet_f*.pt` |

### 6. Evaluasi dan analisis (memakai berkas di `hasil/`, tanpa menjalankan model)

| Berkas | Fungsi |
|---|---|
| `evaluasi.py` | Ringkasan metrik satu/banyak hasil (`--uji80`, `--spk`) |
| `diagnosa_hasil.py` | Bedah kesalahan satu berkas hasil |
| `reparse.py` | Hitung ulang NLU dari keluaran ASR tersimpan (`--kw-rate`, `--tag`) |
| `gabung_hasil.py` | Gabung beberapa CSV hasil (mis. per putaran) |
| `gabung_model.py` | Analisis kaskade model cepat → model akurat |
| `evaluate_nlu.py` | Uji NLU teks dengan salah dengar buatan |
| `evaluate_phoneme.py` | Uji NLU fonem dengan kesalahan fonem buatan |
| `buat_dokumentasi.py` | Buat `dokumentasi_hasil.md` + `perbandingan_80.csv` |

---

## Alur kerja dari awal

```
naskah_asli.csv ─prepare_script─> script.csv
raw/ ─perbaiki_format─> validasi ─> konversi ─> processed/ ─splits─> splits.json
                                                   │
       ┌───────────────┬───────────────────────────┼─────────────────────────┐
       M0              M1                          M2                        M3
  run_m0_whisper  run_m1_zipformer (tanpa FT)   latih_m2 (Colab)     potong_kata → perbaiki_segmen
                  latih_m1 → ekspor_m1 (Colab)                       → latih_m3
                  run_m1_zipformer ×5 (laptop)
       └───────────────┴──────────── hasil/*.csv ──┴─────────────────────────┘
                                         │
                     evaluasi / reparse / gabung_hasil / buat_dokumentasi
                                         │
                                 dokumentasi_hasil.md
M1 fine-tune ─unggah_model_hf + ekspor_nlu_web─> web/ ─> Vercel
```

### 0. Lingkungan

Python 3.10+ dan `ffmpeg`. Belum ada `requirements.txt`; pasang paket sesuai bagian yang dijalankan:

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy soundfile                      # dataset, evaluasi
pip install faster-whisper                       # M0
pip install sherpa-onnx g2p_id_py huggingface_hub  # M1 (inferensi, NLU fonem, unduh)
pip install torch transformers                   # M2, M3, potong_kata
```

Pelatihan M1 butuh k2 dan icefall di Colab; ikuti [`PANDUAN_FINETUNE_M1.md`](PANDUAN_FINETUNE_M1.md).

### 1. Dataset

Rekaman, `script.csv`, dan `splits.json` sudah ada di repo. Langkah ini hanya perlu diulang jika rekaman berubah.

```bash
python prepare_script.py
python perbaiki_format.py
python validasi.py
python konversi.py
python cek_processed.py
python splits.py
```

### 2. M0 Whisper

```bash
python run_m0_whisper.py --limit 5 --speakers spk01          # uji cepat
python run_m0_whisper.py --prompt --out hasil/m0_tiny_prompt.csv
python reparse.py hasil/m0_tiny_prompt.csv                   # -> hasil/m0_tiny_prompt_nlu2.csv
```

### 3. M1 Zipformer

Tanpa fine-tune (pembanding):

```bash
python unduh_model.py
python run_m1_zipformer.py --int8 --out hasil/m1_int8.csv
```

Fine-tune di Colab, lalu evaluasi di laptop: ikuti [`PANDUAN_FINETUNE_M1.md`](PANDUAN_FINETUNE_M1.md).
Hasil akhirnya `hasil/m1_finetune_full.csv`.

### 4. M2 wav2vec2 (Colab GPU)

```bash
python latih_m2.py --uji-cepat     # wajib dulu, keluaran ke hasil_uji/
python latih_m2.py                 # 5 putaran
```

Jika putaran dijalankan terpisah (`--folds 0 1 2`, lalu `--folds 3 4`), gabungkan dengan `gabung_hasil.py`
menjadi `hasil/m2_finetune_full.csv` dan `hasil/m2_zeroshot_full.csv`.
Langkah lengkap: [`PANDUAN_LATIH_M2.md`](PANDUAN_LATIH_M2.md).

### 5. M3 BC-ResNet

```bash
python potong_kata.py
python perbaiki_segmen.py
python periksa_segmen.py           # dengarkan cek_klip/
python latih_m3.py --uji-cepat
python latih_m3.py
```

### 6. Evaluasi dan dokumentasi

```bash
python evaluasi.py --uji80                                  # semua hasil/*.csv
python diagnosa_hasil.py hasil/m1_finetune_full.csv
python gabung_model.py hasil/m1_int8_kw30.csv hasil/m2_finetune_full.csv --uji80
python buat_dokumentasi.py                                  # -> dokumentasi_hasil.md
```

### 7. Web

```bash
python ekspor_nlu_web.py
cd web
npm install
npm run cek-nlu      # harus: 400 rekaman, 400 sama, 0 beda
npm run dev
```

Build WebAssembly, unggah model, dan deploy Vercel: [`PANDUAN_WEB.md`](PANDUAN_WEB.md).

---

## Arti nama berkas di `hasil/`

| Pola | Arti |
|---|---|
| `m0_tiny`, `m0_tiny_prompt` | Whisper tiny, tanpa / dengan daftar barang sebagai prompt |
| `m1`, `m1_int8` | M1 tanpa fine-tune, fp32 / int8 |
| `m1_ft_f0` … `m1_ft_f4` | M1 fine-tune per putaran; digabung jadi `m1_finetune_full` |
| `m2_zeroshot*`, `m2_finetune*` | M2 sebelum / sesudah fine-tune; `_f0_1_2`, `_f3_4`, `_f4` = sebagian putaran; `_full` = gabungan |
| `m3_bcresnet*` | M3; `_f0`, `_f1_2`, `_f3_4` = sebagian putaran |
| akhiran `_nlu2` | NLU dihitung ulang dengan `reparse.py` |
| akhiran `_kw30` | `reparse.py --kw-rate 0.30 --tag kw30` (disetel dengan sebagian rekaman uji, jangan dipakai sebagai pembanding utama) |

Berkas yang dipakai `buat_dokumentasi.py` secara bawaan: `m0_tiny_prompt_nlu2`, `m1_int8`,
`m1_finetune_full`, `m2_finetune_full`, `m3_bcresnet`.
