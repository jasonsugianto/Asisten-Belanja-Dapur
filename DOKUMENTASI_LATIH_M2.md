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

`latih_m2.py` sekaligus melatih dan mengevaluasi. Di setiap putaran, skrip ini:
1. menguji model asli (belum dilatih) pada 16 rekaman uji, hasilnya `m2_zeroshot*.csv`,
2. melakukan fine-tune dengan data latih putaran itu, lalu memilih epoch dengan CER validasi paling rendah,
3. menguji model terbaik tadi pada 16 rekaman uji yang sama, hasilnya `m2_finetune*.csv`.

Bobot model tidak disimpan. Keluarannya hanya CSV di `hasil/`, dan CSV itulah yang dipakai untuk evaluasi
dan dokumentasi. Latensi diukur di CPU Colab (`--eval-device cpu`, batch 1), sehingga angkanya tidak bisa
dibandingkan langsung dengan M0, M1, dan M3 yang diukur di laptop.

Berkas di Colab disimpan di `/content` dan akan hilang kalau sesi putus. Karena itu, unduh CSV setiap kali
satu tahap selesai.

Hasil yang saya dapat dengan langkah ini (80 rekaman uji): item F1 0,986, intent 98,8%, kalimat benar
93,8%, WER 11,7%, CER 2,5%, latensi p50/p95 1761/3113 ms di CPU Colab. Sebelum fine-tune: item F1 0,915,
kalimat benar 73,8%, WER 25,8%.

---

## Colab

Pilih Runtime → Change runtime type → T4 GPU, lalu jalankan sel sesuai urutan.

### Sel 1. Cek GPU

```python
!nvidia-smi
```

GPU harus terlihat di sini. Kalau tidak ada GPU, `latih_m2.py` akan berhenti dengan pesan
"GPU tidak terdeteksi".

### Sel 2. Repo dan paket

```python
!git clone https://github.com/jasonsugianto/Asisten-Belanja-Dapur.git /content/belanja
%cd /content/belanja
!pip install transformers soundfile
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
!python cek_processed.py
```

PyTorch sudah bawaan Colab. Folder `processed/` dan `splits.json` ikut ter-clone, jadi tidak ada yang
perlu diunggah. `cek_processed.py` seharusnya menemukan 80 berkas untuk setiap pembicara, semuanya 16 kHz
mono.

### Sel 3. Uji cepat (jangan dilewati, beberapa menit)

```python
!python latih_m2.py --uji-cepat
```

Mode ini hanya memakai putaran 0 dengan 8 rekaman latih, 4 val, 4 uji, dan 2 epoch. Gunanya untuk
memastikan semua tahap berjalan: unduh model, latih, evaluasi, lalu tulis CSV. Keluarannya ditulis ke
`hasil_uji/`, bukan `hasil/`, dan tidak dipakai untuk laporan. Lanjut ke sel berikutnya kalau baris
terakhirnya `UJI CEPAT SELESAI tanpa error`.

### Sel 4. Latih putaran 0–2

```python
!python latih_m2.py --folds 0 1 2
```

Sel ini menghasilkan `hasil/m2_zeroshot_f0_1_2.csv` dan `hasil/m2_finetune_f0_1_2.csv` (48 rekaman uji).
Loss dan CER validasi dicetak setiap epoch. Epoch yang diberi tanda `<- terbaik` adalah yang nanti dipakai.

Saya memecah putaran jadi dua sel supaya hasilnya bisa diunduh dulu sebelum jatah sesi Colab habis. Kalau
sesinya cukup panjang, `!python latih_m2.py` tanpa `--folds` akan menjalankan lima putaran sekaligus dan
langsung menulis `hasil/m2_zeroshot.csv` serta `hasil/m2_finetune.csv`. Dalam kasus itu, Sel 5 dan bagian
penggabungan di Sel 6 bisa dilewati.

Unduh dua CSV ini sebelum lanjut:

```python
from google.colab import files
files.download("hasil/m2_zeroshot_f0_1_2.csv"); files.download("hasil/m2_finetune_f0_1_2.csv")
```

### Sel 5. Latih putaran 3–4

```python
!python latih_m2.py --folds 3 4
```

Hasilnya `hasil/m2_zeroshot_f3_4.csv` dan `hasil/m2_finetune_f3_4.csv` (32 rekaman uji). Kalau sesi
sempat putus, jalankan lagi Sel 1–2, unggah dua CSV dari Sel 4 ke `hasil/`, baru jalankan sel ini.

### Sel 6. Gabung dan unduh

```python
!python gabung_hasil.py hasil/m2_zeroshot_f0_1_2.csv hasil/m2_zeroshot_f3_4.csv -o hasil/m2_zeroshot_full.csv
!python gabung_hasil.py hasil/m2_finetune_f0_1_2.csv hasil/m2_finetune_f3_4.csv -o hasil/m2_finetune_full.csv
!zip -j m2_hasil.zip hasil/m2_*.csv
from google.colab import files
files.download("m2_hasil.zip")
```

Kedua berkas `_full` harus berisi 80 baris, yaitu 16 rekaman uji untuk tiap pembicara.

---

## Laptop

Ekstrak `m2_hasil.zip` ke folder `hasil/` di repo, lalu jalankan:

```bash
python evaluasi.py hasil/m2_zeroshot_full.csv hasil/m2_finetune_full.csv --uji80
python diagnosa_hasil.py hasil/m2_finetune_full.csv
python buat_dokumentasi.py                 # secara bawaan memakai hasil/m2_finetune_full.csv
```

`evaluasi.py` menampilkan item F1, intent, kalimat benar, WER, dan latensi. Selisih antara baris zero-shot
dan fine-tune menunjukkan seberapa besar pengaruh data proyek.

Kalau ingin melihat analisis kaskade (M1 yang cepat dulu, lalu M2 yang akurat):

```bash
python gabung_model.py hasil/m1_finetune_full.csv hasil/m2_finetune_full.csv --uji80
```

---

## Opsi yang bisa diubah

| Opsi | Bawaan | Kapan perlu diubah |
|---|---|---|
| `--epochs` | 20 | CER val masih turun di epoch terakhir: tambah |
| `--batch` | 8 | Muncul `CUDA out of memory`: turunkan ke 4 |
| `--lr` | 3e-5 | Loss naik-turun tidak karuan atau CER makin buruk: coba 1e-5 |
| `--folds` | semua | Menjalankan sebagian putaran, misalnya `--folds 0 1 2`. Nama berkasnya diberi akhiran `_f0_1_2` |
| `--eval-device` | cpu | Pakai `cuda` kalau hanya perlu akurasi. Latensinya jadi tidak mewakili CPU |
| `--model` | `indonesian-nlp/wav2vec2-large-xlsr-indonesian` | Mencoba checkpoint wav2vec2 CTC lain |
| `--tag` | `xlsr_id` | Mengganti isi kolom `model` di CSV |
| `--izinkan-cpu` | mati | Memaksa pelatihan jalan di CPU (lambat sekali) |

Beberapa pengaturan ditulis langsung di skrip: AdamW tanpa weight decay, warm-up 10% dari jumlah langkah
lalu turun linear, fp16 di GPU, clip gradien 1,0, feature encoder (CNN) dibekukan, dan `mask_time_prob`
0,05. Augmentasinya: peluang 50% kecepatan diubah 0,9–1,1×, dan peluang 50% ditambah derau Gaussian dengan
SNR 15–35 dB.

Kalau ingin M2 lebih cepat di CPU (dengan memangkas lapisan atau int8), ukur dulu dengan
`python ukur_kecepatan_m2.py`. Skrip ini tidak mengunduh bobot, jadi yang diukur hanya kecepatan, bukan
akurasi.

## Catatan

- `latih_m2.py` harus dijalankan dari akar repo karena memerlukan `data.py`, `splits.py`, `nlu.py`, dan
  folder `processed/`.
- `hasil/m2_finetune.csv` dan `hasil/m2_finetune_f4.csv` di repo berasal dari percobaan awal dan tidak
  dipakai di dokumentasi. Hasil M2 yang dilaporkan adalah `m2_finetune_full.csv` dan `m2_zeroshot_full.csv`.
- Seed acaknya tetap (`seed 0`, dan `Random(fi)` untuk tiap putaran), tetapi hasil di GPU masih bisa sedikit
  berbeda dari satu run ke run lain.
