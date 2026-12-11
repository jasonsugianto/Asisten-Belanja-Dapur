# Dokumentasi Latih M2 (wav2vec2 XLS-R Indonesia + CTC)

M2 adalah `indonesian-nlp/wav2vec2-large-xlsr-indonesian` yang di-fine-tune dengan rekaman proyek. Model
ini dievaluasi pada 80 rekaman uji yang sama dengan M1 dan M3 (`splits.json`, dengan data uji berisi
pembicara baru dan kalimat baru).

```
COLAB (GPU)                                                     LAPTOP
git clone repo  ->  latih_m2.py --uji-cepat                ┌──>  evaluasi.py --uji80
                    latih_m2.py --folds 0 1 2              │     diagnosa_hasil.py
                    latih_m2.py --folds 3 4                │     buat_dokumentasi.py
                    gabung_hasil.py  ->  unduh hasil/ ─────┘
```

`latih_m2.py` melatih dan mengevaluasi dalam satu kali jalan. Di setiap putaran, skrip ini:
1. menguji model asli (belum dilatih) pada 16 rekaman uji, hasilnya `m2_zeroshot*.csv`,
2. melakukan fine-tune dengan data latih putaran itu dan memilih epoch dengan CER validasi paling rendah,
3. menguji model terbaik pada 16 rekaman uji yang sama, hasilnya `m2_finetune*.csv`.

Bobot model tidak disimpan. Yang dihasilkan hanya CSV di `hasil/`, dan CSV itulah yang dipakai untuk
evaluasi dan dokumentasi.

---

## Lingkungan

Pelatihan berjalan di Colab dengan notebook [`colab/latih_m2.ipynb`](colab/latih_m2.ipynb) dan GPU T4 (Python 3.13, torch 2.14.1, transformers 5.24.1). Repo di-clone dari branch `main`, termasuk `processed/` dan
`splits.json`, sehingga tidak ada data yang diunggah terpisah. Paket tambahan yang dipasang hanya
`transformers` dan `soundfile`, karena PyTorch sudah tersedia di Colab. `cek_processed.py` memastikan
setiap pembicara punya 80 berkas 16 kHz mono.

## Uji cepat

Pelatihan penuh didahului `latih_m2.py --uji-cepat`, yang hanya memakai putaran 0 dengan 8 rekaman latih,
4 val, 4 uji, dan 2 epoch. Uji ini mengecek seluruh tahap, mulai dari unduh model, pelatihan, evaluasi,
sampai penulisan CSV. Uji cepat selesai tanpa error. Keluarannya ditulis ke `hasil_uji/` dan tidak dipakai
untuk laporan.

## Pelatihan 5 putaran

Lima putaran dijalankan dalam dua bagian supaya hasilnya bisa diunduh sebelum jatah sesi Colab habis:

| Bagian | Putaran | Berkas hasil | Rekaman uji |
|---|---|---|---|
| 1 | 0, 1, 2 | `hasil/m2_zeroshot_f0_1_2.csv`, `hasil/m2_finetune_f0_1_2.csv` | 48 |
| 2 | 3, 4 | `hasil/m2_zeroshot_f3_4.csv`, `hasil/m2_finetune_f3_4.csv` | 32 |

Kedua bagian digabung dengan `gabung_hasil.py` menjadi `hasil/m2_zeroshot_full.csv` dan
`hasil/m2_finetune_full.csv`. Masing-masing berisi 80 baris, yaitu 16 rekaman uji untuk tiap pembicara.
Semua CSV M2 lalu dikemas menjadi `m2_hasil.zip`, diunduh, dan diekstrak ke `hasil/` di laptop.

Pengaturan yang dipakai:

| Pengaturan | Nilai |
|---|---|
| Model dasar | `indonesian-nlp/wav2vec2-large-xlsr-indonesian` |
| Epoch | 20 |
| Batch | 8 |
| Learning rate | 3e-5, AdamW tanpa weight decay, warm-up 10% lalu turun linear |
| Presisi | fp16 di GPU, clip gradien 1,0 |
| Bagian yang dibekukan | Feature encoder (CNN) |
| `mask_time_prob` | 0,05 |
| Augmentasi | Peluang 50% kecepatan 0,9–1,1×, peluang 50% derau Gaussian SNR 15–35 dB |
| Seed | `seed 0`, dan `Random(fi)` untuk tiap putaran |
| Perangkat evaluasi | CPU Colab (`--eval-device cpu`), batch 1 |

Seed acaknya tetap, tetapi hasil di GPU masih bisa sedikit berbeda dari satu run ke run lain.

| Putaran | Epoch terbaik | CER val terbaik |
|---|---|---|
| 0 | 13 | 0,029 |
| 1 | 11 | 0,011 |
| 2 | 11 | 0,020 |
| 3 | 12 | 0,032 |
| 4 | 8 | 0,027 |

Lama pelatihan: 15 menit 40 detik untuk putaran 0–2 dan 10 menit 35 detik untuk putaran 3–4, jadi sekitar
26 menit untuk kelima putaran. Uji cepat butuh sekitar 1 menit.

## Evaluasi di laptop

Berkas `_full` dievaluasi dengan `evaluasi.py --uji80`, kesalahannya dibedah dengan `diagnosa_hasil.py`,
dan hasilnya dimasukkan ke `dokumentasi_hasil.md` lewat `buat_dokumentasi.py`. Analisis kaskade
(M1 yang cepat dulu, lalu M2 yang akurat) dibuat dengan `gabung_model.py`.

## Hasil

| Model | Item F1 | Intent | Kalimat benar | WER | CER | Latensi p50/p95 |
|---|---|---|---|---|---|---|
| M2 zero-shot | 0,915 | 93,8% | 73,8% | 25,8% | 5,8% | 1714/2746 ms |
| M2 fine-tune | 0,986 | 98,8% | 93,8% | 12,1% | 2,5% | 1745/3078 ms |

Latensi diukur di CPU Colab dengan batch 1, sehingga tidak bisa dibandingkan langsung dengan M0, M1, dan
M3 yang diukur di laptop. Walaupun M2 paling akurat, latensi 1,7–3,1 detik dan ukuran modelnya membuat M2
tidak dipilih untuk aplikasi web.

Untuk melihat apakah M2 bisa dipercepat di CPU (dengan memangkas lapisan atau int8), dibuat skrip
`ukur_kecepatan_m2.py`. Skrip ini hanya mengukur kecepatan tanpa mengunduh bobot, jadi tidak menghasilkan
angka akurasi.

## Catatan

- `latih_m2.py` dijalankan dari akar repo karena memerlukan `data.py`, `splits.py`, `nlu.py`, dan folder
  `processed/`.
- `hasil/m2_finetune.csv` dan `hasil/m2_finetune_f4.csv` berasal dari percobaan awal dan tidak dipakai di
  dokumentasi. Hasil M2 yang dilaporkan adalah `m2_finetune_full.csv` dan `m2_zeroshot_full.csv`.
