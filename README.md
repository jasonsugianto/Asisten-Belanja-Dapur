# Asisten Belanja Dapur (TrolleyTalk)

TrolleyTalk adalah daftar belanja yang diisi lewat suara, dalam bahasa Indonesia. Cukup bilang
"Beli telur sama ikan" atau "Hapus santan", nanti sistem menentukan perintahnya (`tambah`, `centang`,
atau `hapus`) dan barang apa saja yang disebut. Ada 50 barang dapur yang dikenali.

Isi repo ini:

1. Dataset: 80 kalimat naskah yang dibaca 5 orang, jadi totalnya 400 rekaman.
2. Eksperimen: empat model pengenal suara (M0 sampai M3), semuanya diuji pada 80 rekaman uji yang sama.
3. Aplikasi web di folder `web/`. Model M1 jalan langsung di browser memakai sherpa-onnx WebAssembly,
   dan situsnya di-deploy ke Vercel.

Hasil akhirnya (80 rekaman uji, rinciannya ada di [`dokumentasi_hasil.md`](dokumentasi_hasil.md)):

| Model | Item F1 | Kalimat benar | Latensi p50 |
|---|---|---|---|
| M0 Whisper tiny (+prompt) | 0,855 | 45,0% | 356 ms |
| M1 Zipformer streaming fine-tune (int8), yang dipakai di web | 0,966 | 86,2% | 31 ms |
| M2 wav2vec2 XLS-R Indonesia (fine-tune) | 0,986 | 93,8% | 1761 ms |
| M3 BC-ResNet (kosakata tertutup) | 0,241 | 0,0% | 9 ms |

---

## Baca yang mana dulu?

| Kalau ingin... | Buka |
|---|---|
| Lihat perbandingan model | [`dokumentasi_hasil.md`](dokumentasi_hasil.md) |
| Baca laporan teknis lengkap | [`laporan_teknis.md`](laporan_teknis.md) |
| Jalankan web di laptop atau deploy | [`DOKUMENTASI_WEB.md`](DOKUMENTASI_WEB.md) |
| Latih ulang M1 di Colab | [`DOKUMENTASI_FINETUNE_M1.md`](DOKUMENTASI_FINETUNE_M1.md) |
| Latih ulang M2 di Colab | [`DOKUMENTASI_LATIH_M2.md`](DOKUMENTASI_LATIH_M2.md) |
| Hitung ulang evaluasi dari hasil yang sudah ada | Bagian [Evaluasi](#6-evaluasi-dan-dokumentasi) di bawah |
| Ikuti prosesnya dari nol | Bagian [Alur kerja](#alur-kerja-dari-awal) di bawah |

---

## Struktur folder

Semua skrip Python ada di folder akar dan dijalankan dari situ (`python nama_skrip.py`). Ini disengaja.
Skrip-skripnya saling `import` (contohnya `from nlu import parse`) dan memakai path relatif seperti
`processed/` dan `hasil/`. Langkah-langkah di Colab juga menjalankannya dari akar repo. Jadi
pengelompokan di bawah hanya pengelompokan menurut fungsi, bukan folder sungguhan.

```
Asisten-Belanja-Dapur/
├── README.md                     ← berkas ini
├── DOKUMENTASI_FINETUNE_M1.md    ← langkah fine-tune M1 di Colab
├── DOKUMENTASI_LATIH_M2.md       ← langkah fine-tune M2 di Colab
├── DOKUMENTASI_WEB.md            ← build WASM, Hugging Face, Vercel
├── dokumentasi_hasil.md          ← laporan hasil (dibuat buat_dokumentasi.py)
├── laporan_teknis.md             ← laporan teknis, 8 bab
│
├── naskah_asli.csv               ← naskah 80 kalimat (ekspor dari Google Sheet)
├── script.csv                    ← naskah yang sudah dirapikan: id, jenis, transcript, items
├── metadata.csv                  ← daftar rekaman dan durasinya (dibuat validasi.py)
├── splits.json                   ← pembagian latih/val/uji untuk 5 putaran (dibuat splits.py)
├── segmen.json                   ← batas waktu tiap kata untuk M3 (potong_kata.py + perbaiki_segmen.py)
├── segmen_asli.json              ← salinan segmen.json sebelum diperbaiki
├── perbandingan_80.csv           ← perbandingan per rekaman (dibuat buat_dokumentasi.py)
│
├── raw/spk01..spk05/             ← rekaman asli (001.wav … 080.wav)
├── raw_backup_format/            ← salinan .wav yang formatnya palsu (perbaiki_format.py)
├── processed/spk01..spk05/       ← rekaman 16 kHz mono, dipakai semua model
├── cek_klip/                     ← potongan kata untuk didengar manual (periksa_segmen.py)
│
├── models/
│   ├── zipformer_id/             ← ONNX asli M1 dari bookbot (unduh_model.py)
│   ├── m2/vocab.json             ← kosakata M2 (bobot .pt tidak masuk Git)
│   ├── m3_bcresnet_f*.pt         ← bobot M3 tiap putaran
│   ├── m1_pytorch/               ← (tidak masuk Git) checkpoint PyTorch untuk fine-tune
│   └── m1_ft/fold*/              ← (tidak masuk Git) M1 fine-tune dari ekspor_m1.py
│
├── hasil/                        ← keluaran tiap model (CSV per rekaman) untuk evaluasi
├── hasil_uji/                    ← keluaran mode --uji-cepat, bukan untuk laporan
│
├── *.py                          ← skrip, pengelompokannya ada di bawah
└── web/                          ← aplikasi TrolleyTalk (Vite + JavaScript)
```

---

## Daftar skrip Python

### Modul bersama

Modul ini di-`import` oleh skrip lain dan tidak dijalankan sendiri.

| Berkas | Isi |
|---|---|
| `data.py` | Membaca `script.csv` dan daftar rekaman (`load_dataset`) |
| `splits.py` | Membagi data jadi 5 putaran. Data uji selalu berisi pembicara baru sekaligus kalimat baru. Cukup dijalankan sekali untuk membuat `splits.json` |
| `nlu.py` | Mengubah teks jadi (intent, barang). `LEXICON` berisi 50 barang beserta nama lainnya |
| `nlu_phoneme.py` | NLU untuk keluaran fonem M1 (perlu `g2p_id_py`) |
| `metrics.py` | Edit distance, F1 barang, statistik latensi |
| `hasil_io.py` | Baca/tulis format CSV di `hasil/` |
| `augment.py` | Augmentasi derau dan kecepatan saat pelatihan |
| `m3_utils.py` | Fungsi untuk M3: penjajaran CTC, fitur mel, dekode |
| `bcresnet.py` | Arsitektur BC-ResNet (M3) |
| `m2_ringan.py` | Memangkas lapisan dan mengubah M2 ke int8 |

### 1. Menyiapkan dataset

| Urutan | Berkas | Kegunaan |
|---|---|---|
| 1 | `prepare_script.py` | `naskah_asli.csv` → `script.csv` |
| 2 | `perbaiki_format.py` | Membetulkan `.wav` di `raw/` yang formatnya palsu (salinannya ke `raw_backup_format/`) |
| 3 | `validasi.py` | Mencocokkan isi `raw/` dengan naskah → `metadata.csv` |
| 4 | `diagnosa_clipping.py` | Mengecek clipping pada satu pembicara (opsional) |
| 5 | `konversi.py` | `raw/` → `processed/` (16 kHz mono, perlu `ffmpeg`) |
| 6 | `cek_processed.py` | Memastikan semua berkas di `processed/` sudah 16 kHz mono |
| 7 | `splits.py` | Membuat `splits.json` |

### 2. M0, Whisper tanpa pelatihan

| Berkas | Kegunaan |
|---|---|
| `run_m0_whisper.py` | faster-whisper (CPU) + `nlu.py` → `hasil/m0_*.csv` |

### 3. M1, Zipformer streaming berbasis fonem (dipakai di web)

| Berkas | Kegunaan | Tempat menjalankan |
|---|---|---|
| `unduh_model.py` | Mengunduh ONNX asli ke `models/zipformer_id/` | Laptop |
| `cek_fonem.py` | Mengecek apakah fonem g2p cocok dengan `tokens.txt` | Laptop / Colab |
| `run_m1_zipformer.py` | Inferensi streaming + NLU fonem → `hasil/m1*.csv` | Laptop |
| `tune_kw.py` | Memilih toleransi kata perintah tanpa melihat pembicara uji | Laptop |
| `unduh_m1_pytorch.py` | Mengunduh checkpoint PyTorch ke `models/m1_pytorch/` | Colab |
| `latih_m1.py` | Fine-tune 5 putaran → `exp_m1/` | Colab (GPU) |
| `ekspor_m1.py` | `exp_m1/` → ONNX di `models/m1_ft/fold*/` | Colab |
| `unggah_model_hf.py` | Mengunggah M1 fine-tune ke Hugging Face untuk web | Laptop |
| `ekspor_nlu_web.py` | Pola NLU fonem → `web/public/nlu_patterns.json` | Laptop |

### 4. M2, wav2vec2 XLS-R Indonesia

| Berkas | Kegunaan |
|---|---|
| `ukur_kecepatan_m2.py` | Mengukur latensi beberapa varian M2 (bobot tidak diunduh) |
| `latih_m2.py` | Fine-tune 5 putaran di GPU → `hasil/m2_zeroshot.csv`, `hasil/m2_finetune.csv` |

### 5. M3, BC-ResNet dengan kosakata tertutup

| Urutan | Berkas | Kegunaan |
|---|---|---|
| 1 | `potong_kata.py` | Forced alignment → `segmen.json` |
| 2 | `perbaiki_segmen.py` | Melebarkan batas kata (salinan lama ke `segmen_asli.json`) |
| 3 | `periksa_segmen.py` | Memotong klip ke `cek_klip/` supaya bisa didengar |
| 4 | `latih_m3.py` | Melatih dari nol → `hasil/m3_bcresnet.csv`, `models/m3_bcresnet_f*.pt` |

### 6. Evaluasi dan analisis

Skrip di bagian ini hanya membaca berkas di `hasil/`, tidak menjalankan model.

| Berkas | Kegunaan |
|---|---|
| `evaluasi.py` | Ringkasan metrik untuk satu atau beberapa hasil (`--uji80`, `--spk`) |
| `diagnosa_hasil.py` | Membedah kesalahan di satu berkas hasil |
| `reparse.py` | Menghitung ulang NLU dari keluaran ASR yang tersimpan (`--kw-rate`, `--tag`) |
| `gabung_hasil.py` | Menggabungkan beberapa CSV hasil, misalnya per putaran |
| `gabung_model.py` | Analisis kaskade: model cepat dulu, lalu model akurat |
| `evaluate_nlu.py` | Menguji NLU teks dengan salah dengar buatan |
| `evaluate_phoneme.py` | Menguji NLU fonem dengan kesalahan fonem buatan |
| `buat_dokumentasi.py` | Membuat `dokumentasi_hasil.md` dan `perbandingan_80.csv` |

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

Perlu Python 3.10 ke atas dan `ffmpeg`. Belum ada `requirements.txt`, jadi pasang paket sesuai bagian
yang mau dijalankan:

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy soundfile                      # dataset, evaluasi
pip install faster-whisper                       # M0
pip install sherpa-onnx g2p_id_py huggingface_hub  # M1 (inferensi, NLU fonem, unduh)
pip install torch transformers                   # M2, M3, potong_kata
```

Untuk melatih M1 dibutuhkan k2 dan icefall di Colab. Caranya ada di
[`DOKUMENTASI_FINETUNE_M1.md`](DOKUMENTASI_FINETUNE_M1.md).

### 1. Dataset

Rekaman, `script.csv`, dan `splits.json` sudah tersedia di repo. Langkah ini baru perlu diulang kalau
rekamannya berubah.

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
python run_m0_whisper.py --limit 5 --speakers spk01          # coba sebentar
python run_m0_whisper.py --prompt --out hasil/m0_tiny_prompt.csv
python reparse.py hasil/m0_tiny_prompt.csv                   # -> hasil/m0_tiny_prompt_nlu2.csv
```

### 3. M1 Zipformer

Versi tanpa fine-tune, sebagai pembanding:

```bash
python unduh_model.py
python run_m1_zipformer.py --int8 --out hasil/m1_int8.csv
```

Fine-tune dilakukan di Colab, evaluasinya di laptop. Langkahnya ada di
[`DOKUMENTASI_FINETUNE_M1.md`](DOKUMENTASI_FINETUNE_M1.md). Hasil akhirnya `hasil/m1_finetune_full.csv`.

### 4. M2 wav2vec2 (Colab GPU)

```bash
python latih_m2.py --uji-cepat     # jalankan ini dulu, keluarannya ke hasil_uji/
python latih_m2.py                 # 5 putaran
```

Kalau putarannya dijalankan terpisah (`--folds 0 1 2`, lalu `--folds 3 4`), gabungkan hasilnya dengan
`gabung_hasil.py` menjadi `hasil/m2_finetune_full.csv` dan `hasil/m2_zeroshot_full.csv`.
Langkah lengkapnya di [`DOKUMENTASI_LATIH_M2.md`](DOKUMENTASI_LATIH_M2.md).

### 5. M3 BC-ResNet

```bash
python potong_kata.py
python perbaiki_segmen.py
python periksa_segmen.py           # dengarkan isi cek_klip/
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
npm run cek-nlu      # hasilnya harus: 400 rekaman, 400 sama, 0 beda
npm run dev
```

Build WebAssembly, unggah model, dan deploy ke Vercel dijelaskan di [`DOKUMENTASI_WEB.md`](DOKUMENTASI_WEB.md).

---

## Nama berkas di `hasil/`

| Pola | Maksudnya |
|---|---|
| `m0_tiny`, `m0_tiny_prompt` | Whisper tiny, tanpa atau dengan daftar barang sebagai prompt |
| `m1`, `m1_int8` | M1 tanpa fine-tune, fp32 atau int8 |
| `m1_ft_f0` … `m1_ft_f4` | M1 fine-tune per putaran, lalu digabung jadi `m1_finetune_full` |
| `m2_zeroshot*`, `m2_finetune*` | M2 sebelum dan sesudah fine-tune. `_f0_1_2`, `_f3_4`, `_f4` berisi sebagian putaran, `_full` gabungannya |
| `m3_bcresnet*` | M3. `_f0`, `_f1_2`, `_f3_4` berisi sebagian putaran |
| akhiran `_nlu2` | NLU-nya dihitung ulang dengan `reparse.py` |
| akhiran `_kw30` | Dibuat dengan `reparse.py --kw-rate 0.30 --tag kw30`. Pengaturannya dicari memakai sebagian rekaman uji, jadi jangan dijadikan pembanding utama |

Secara bawaan `buat_dokumentasi.py` memakai `m0_tiny_prompt_nlu2`, `m1_int8`, `m1_finetune_full`,
`m2_finetune_full`, dan `m3_bcresnet`.
