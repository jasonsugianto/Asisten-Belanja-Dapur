# Panduan Latih M2 (wav2vec2 XLS-R Indonesia + CTC)

Tujuan: fine-tune `indonesian-nlp/wav2vec2-large-xlsr-indonesian` dengan data Anda, lalu mengevaluasinya
pada 80 rekaman uji yang sama dengan M1/M3 (`splits.json`: uji = pembicara baru dan kalimat baru).

```
COLAB (GPU)                                                     LAPTOP
git clone repo  ->  latih_m2.py --uji-cepat                ┌──>  evaluasi.py --uji80
                    latih_m2.py --folds 0 1 2              │     diagnosa_hasil.py
                    latih_m2.py --folds 3 4                │     buat_dokumentasi.py
                    gabung_hasil.py  ->  unduh hasil/ ─────┘
```

`latih_m2.py` melatih **dan** mengevaluasi sekaligus. Untuk setiap putaran, skrip:
1. menguji model asli tanpa pelatihan pada 16 rekaman uji → `m2_zeroshot*.csv`,
2. fine-tune dengan data latih putaran itu dan memilih epoch dengan CER validasi terendah,
3. menguji model terbaik pada 16 rekaman uji yang sama → `m2_finetune*.csv`.

Bobot model **tidak disimpan**. Yang dihasilkan hanya berkas CSV di `hasil/`; berkas itulah yang dipakai
evaluasi dan dokumentasi. Latensi diukur di CPU Colab (`--eval-device cpu`, batch 1), jadi tidak sebanding
langsung dengan latensi M0/M1/M3 yang diukur di laptop.

Semua berkas Colab disimpan di `/content`. Kalau sesi terputus, isi `/content` hilang, jadi unduh berkas
CSV setiap selesai satu tahap.

Hasil yang sudah dicapai dengan panduan ini (80 rekaman uji): item F1 0,986, intent 98,8%, kalimat benar
93,8%, WER 11,7%, CER 2,5%, latensi p50/p95 1761/3113 ms (CPU Colab). Tanpa fine-tune: item F1 0,915,
kalimat benar 73,8%, WER 25,8%.

---

## Colab

Runtime → Change runtime type → **T4 GPU**. Jalankan setiap sel berurutan.

### Sel 1. Cek GPU

```python
!nvidia-smi
```

Harus menampilkan GPU. Tanpa GPU, `latih_m2.py` berhenti dengan pesan "GPU tidak terdeteksi".

### Sel 2. Repo dan paket

```python
!git clone https://github.com/jasonsugianto/Asisten-Belanja-Dapur.git /content/belanja
%cd /content/belanja
!pip install transformers soundfile
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
!python cek_processed.py
```

PyTorch sudah terpasang di Colab. Data rekaman (`processed/`) dan `splits.json` ikut ter-clone, jadi tidak
perlu diunggah. `cek_processed.py` harus melaporkan 80 berkas per pembicara, semuanya 16 kHz mono.

### Sel 3. Uji cepat (wajib, beberapa menit)

```python
!python latih_m2.py --uji-cepat
```

Mode ini memakai putaran 0 saja, 8 rekaman latih, 4 val, 4 uji, dan 2 epoch. Tujuannya memeriksa
seluruh jalur kode: unduh model, pelatihan, evaluasi, dan penulisan CSV. Keluarannya masuk ke
`hasil_uji/`, bukan `hasil/`. Jangan dipakai untuk laporan. Lanjutkan hanya bila diakhiri
`UJI CEPAT SELESAI tanpa error`.

### Sel 4. Latih putaran 0–2

```python
!python latih_m2.py --folds 0 1 2
```

Keluaran: `hasil/m2_zeroshot_f0_1_2.csv` dan `hasil/m2_finetune_f0_1_2.csv` (48 rekaman uji).
Setiap epoch mencetak loss dan CER validasi; tanda `<- terbaik` menunjukkan epoch yang akan dipakai.

Putaran dibagi dua sel supaya hasil sempat diunduh sebelum sesi Colab habis. Kalau sesi Anda cukup
panjang, `!python latih_m2.py` (tanpa `--folds`) menjalankan kelima putaran sekaligus dan langsung
menulis `hasil/m2_zeroshot.csv` dan `hasil/m2_finetune.csv`; lewati Sel 5 dan bagian gabung di Sel 6.

Unduh kedua CSV sebelum lanjut:

```python
from google.colab import files
files.download("hasil/m2_zeroshot_f0_1_2.csv"); files.download("hasil/m2_finetune_f0_1_2.csv")
```

### Sel 5. Latih putaran 3–4

```python
!python latih_m2.py --folds 3 4
```

Keluaran: `hasil/m2_zeroshot_f3_4.csv` dan `hasil/m2_finetune_f3_4.csv` (32 rekaman uji).
Kalau sesi sempat terputus, ulangi Sel 1–2, unggah lagi dua CSV dari Sel 4 ke `hasil/`, lalu jalankan sel ini.

### Sel 6. Gabung dan unduh

```python
!python gabung_hasil.py hasil/m2_zeroshot_f0_1_2.csv hasil/m2_zeroshot_f3_4.csv -o hasil/m2_zeroshot_full.csv
!python gabung_hasil.py hasil/m2_finetune_f0_1_2.csv hasil/m2_finetune_f3_4.csv -o hasil/m2_finetune_full.csv
!zip -j m2_hasil.zip hasil/m2_*.csv
from google.colab import files
files.download("m2_hasil.zip")
```

Kedua berkas `_full` harus berisi 80 baris (80 rekaman uji, 16 per pembicara).

---

## Laptop

Ekstrak `m2_hasil.zip` ke folder `hasil/` di repo, lalu:

```bash
python evaluasi.py hasil/m2_zeroshot_full.csv hasil/m2_finetune_full.csv --uji80
python diagnosa_hasil.py hasil/m2_finetune_full.csv
python buat_dokumentasi.py                 # memakai hasil/m2_finetune_full.csv secara bawaan
```

`evaluasi.py` menampilkan item F1, intent, kalimat benar, WER, dan latensi. Bandingkan baris zero-shot
dengan fine-tune untuk melihat manfaat data Anda.

Opsional, untuk analisis kaskade M1 cepat → M2 akurat:

```bash
python gabung_model.py hasil/m1_finetune_full.csv hasil/m2_finetune_full.csv --uji80
```

---

## Pengaturan yang bisa diubah

| Opsi | Bawaan | Kapan diubah |
|---|---|---|
| `--epochs` | 20 | CER val masih turun di epoch terakhir: naikkan |
| `--batch` | 8 | Kehabisan memori GPU (`CUDA out of memory`): 4 |
| `--lr` | 3e-5 | Loss naik turun liar atau CER memburuk: 1e-5 |
| `--folds` | semua | Menjalankan sebagian putaran, mis. `--folds 0 1 2`. Nama berkas diberi akhiran `_f0_1_2` |
| `--eval-device` | cpu | `cuda` bila hanya butuh akurasi; latensinya tidak lagi mewakili CPU |
| `--model` | `indonesian-nlp/wav2vec2-large-xlsr-indonesian` | Mencoba checkpoint wav2vec2 CTC lain |
| `--tag` | `xlsr_id` | Mengganti isi kolom `model` di CSV |
| `--izinkan-cpu` | mati | Memaksa pelatihan di CPU (sangat lambat) |

Pengaturan tetap di dalam skrip: AdamW tanpa weight decay, warm-up 10% langkah lalu turun linear,
fp16 di GPU, clip gradien 1,0, feature encoder (CNN) dibekukan, `mask_time_prob` 0,05. Augmentasi:
peluang 50% perubahan kecepatan 0,9–1,1× dan 50% derau Gaussian SNR 15–35 dB.

Untuk mempercepat M2 di CPU (memangkas lapisan, int8), ukur dulu dengan `python ukur_kecepatan_m2.py`.
Skrip ini tidak mengunduh bobot dan hanya mengukur kecepatan, bukan akurasi.

## Catatan

- `latih_m2.py` dijalankan dari akar repo karena memakai `data.py`, `splits.py`, `nlu.py`, dan folder `processed/`.
- Berkas `hasil/m2_finetune.csv` dan `hasil/m2_finetune_f4.csv` di repo berasal dari percobaan lebih awal
  dan tidak dipakai di dokumentasi. Hasil resmi M2 adalah `m2_finetune_full.csv` dan `m2_zeroshot_full.csv`.
- Fine-tune memakai acak tetap (`seed 0`, per putaran `Random(fi)`), tetapi hasil di GPU tetap bisa
  sedikit berbeda antar-run.
