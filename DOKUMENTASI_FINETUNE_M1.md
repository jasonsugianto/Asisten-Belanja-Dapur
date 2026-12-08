# Dokumentasi Fine-tune M1 (Zipformer streaming fonem)

Fine-tune ini bertujuan menaikkan akurasi M1 memakai rekaman proyek, tanpa mengorbankan latensinya yang
sekitar 30 ms. Pembagian datanya memakai `splits.json` yang sama dengan M2 dan M3. Data uji berisi
pembicara baru dan kalimat baru, jadi hasilnya bisa langsung dibandingkan dengan model lain.

```
COLAB (GPU, tanpa Google Drive)                                  LAPTOP
git clone repo  ->  unduh_m1_pytorch.py                    ┌──>  run_m1_zipformer.py ×5
                    latih_m1.py --cek                      │     gabung_hasil.py
                    latih_m1.py --uji-cepat                │     evaluasi.py --uji80
                    latih_m1.py            (5 putaran)     │     buat_dokumentasi.py
                    ekspor_m1.py  ->  m1_ft.zip  (unduh) ──┘
```

Pelatihan dilakukan di Colab, sedangkan evaluasi dan pengukuran latensi di laptop. Dengan begitu angka
latensinya setara dengan M1 versi lama, yang juga diukur di laptop dengan 2 thread.

Semua berkas di Colab disimpan di `/content`, tidak di Google Drive. Kalau sesi Colab putus, isi `/content`
ikut hilang dan pelatihan harus diulang. Jadi biarkan tabnya tetap terbuka. Lima putaran makan waktu
kira-kira 1 sampai 1,5 jam di T4.

Dengan langkah-langkah di bawah, saya mendapat hasil berikut (80 rekaman uji, diukur di laptop): item F1
0,966, intent 98,8%, kalimat benar 86,2%, latensi p50/p95 31/38 ms.

---

## Colab

Pilih Runtime → Change runtime type → T4 GPU, lalu jalankan sel satu per satu sesuai urutan.

### Sel 1. Cek versi
```python
!nvidia-smi
!python --version
import torch; print("torch", torch.__version__, "| CUDA", torch.version.cuda)
```
Sel 2 dan 3 disusun untuk Python 3.13 dengan CUDA 13.0, kondisi Colab waktu dokumentasi ini ditulis.
Kalau versinya sudah lain, sesuaikan versi torch dan wheel k2.

### Sel 2. torch 2.14.0 tanpa torchaudio
Wheel k2 selalu dikompilasi untuk satu versi torch. Wheel k2 terbaru dibuat untuk torch 2.14.0, bukan
2.14.1. torchaudio dicopot karena versi 2.14-nya tidak dirilis, dan proyek ini juga tidak memakainya.
```python
!pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
!pip uninstall -y torchaudio
```
Setelah itu pilih Runtime → Restart session. Jangan pilih "Disconnect and delete runtime".

### Sel 3. k2
Cari wheel di https://k2-fsa.github.io/k2/cuda.html yang namanya sesuai dengan versi CUDA, torch, dan
Python (`cuda13.0.torch2.14.0-cp313`).
```python
!pip install "k2==1.24.4.dev20261125+cuda13.0.torch2.14.0" -f https://k2-fsa.github.io/k2/cuda.html
import sys, torch, k2
print(sys.version.split()[0], torch.__version__, torch.version.cuda, torch.cuda.is_available())
```
Keluaran yang benar: `3.13.x 2.14.0+cu130 13.0 True`. Kalau ternyata pip ikut mengganti torch, berhenti
dulu dan cek versinya.

### Sel 4. icefall, paket lain, dan repo
```python
!git clone https://github.com/k2-fsa/icefall /content/icefall
!pip install -r /content/icefall/requirements.txt
!pip install lhotse g2p_id_py onnx onnxruntime huggingface_hub soundfile
!pip show torch | grep Version
!git clone https://github.com/jasonsugianto/Asisten-Belanja-Dapur.git /content/belanja
import os
os.environ["PYTHONPATH"] = "/content/icefall:" + os.environ.get("PYTHONPATH", "")
RESEP = "/content/icefall/egs/librispeech/ASR/pruned_transducer_stateless7_streaming"
EXP = "/content/belanja/exp_m1"
%cd /content/belanja
!python cek_processed.py
!python cek_fonem.py
```
Yang perlu dicek: torch masih `2.14.0+cu130`, ada baris `total 400 file ... 0 format salah`, dan
`tidak ada (cocok)`. Rekaman di `processed/` sudah ikut ter-clone, jadi tidak perlu diunggah lagi.
Setiap kali session di-restart, jalankan lagi baris `import os` sampai `%cd` supaya `RESEP` dan `EXP`
terisi.

### Sel 5. Unduh bobot PyTorch M1
ONNX di `models/zipformer_id` cuma bisa dipakai untuk inferensi. Fine-tune memerlukan checkpoint PyTorch
dari `bookbot/pruned-transducer-stateless7-streaming-id`.
```python
!python unduh_m1_pytorch.py
```
Salin path yang muncul di baris `Pakai di latih_m1.py: --pretrained <PATH>`:
```python
PRE = "<PATH_YANG_DICETAK>"
```

### Sel 6. Cek arsitektur (jangan dilewati, kira-kira 1 menit)
```python
!python latih_m1.py --resep $RESEP --pretrained $PRE --cek
```
Keluarannya harus memuat `Arsitektur cocok ... vocab 33`, dan loss val model pretrained di bawah 1
(waktu saya jalankan, nilainya sekitar 0,27). Kalau muncul "Ukuran bobot tidak cocok", berarti checkpoint
itu dibuat dengan argumen arsitektur yang berbeda. Ukuran tensor di pesan error bisa dipakai untuk
mengisi `--model-args`.

### Sel 7. Uji cepat (kira-kira 1 menit)
```python
!python latih_m1.py --resep $RESEP --pretrained $PRE --exp-dir $EXP --uji-cepat
```
Sel ini harus berakhir dengan `UJI CEPAT SELESAI tanpa error`, dan nilai val loss harus berubah.
Hasilnya masuk ke `exp_m1_uji/` dan tidak dipakai untuk laporan.

### Sel 8. Latih 5 putaran
```python
!python latih_m1.py --resep $RESEP --pretrained $PRE --exp-dir $EXP
```
- Tiap putaran memakai 144 rekaman latih dan 16 rekaman val. Rekaman uji sama sekali tidak dipakai.
- Epoch terbaik dipilih berdasarkan loss val, lalu disimpan sebagai `exp_m1/fold{i}/epoch-{n}.pt`.
- Pada baris `val X -> Y`, nilai Y seharusnya lebih kecil dari X. Di percobaan saya, loss val turun 51–64%
  dengan epoch terbaik antara 14 dan 24.
- Pesan `[N langkah dilewati]` muncul kalau GradScaler melewati langkah karena overflow fp16. Kalau hanya
  sesekali di awal, itu normal.
- Kalau muncul `PERINGATAN: fine-tune tidak menurunkan loss val`, ulangi putaran itu dengan
  `--lr 0.002 --folds <i>`.

### Sel 9. Ekspor, zip, unduh
```python
!python ekspor_m1.py --resep $RESEP --exp-dir $EXP
!cd models && zip -r /content/m1_ft.zip m1_ft -i "*.int8.onnx" "*tokens.txt" "*info.json"
!unzip -tq /content/m1_ft.zip && ls -la /content/m1_ft.zip
from google.colab import files
files.download("/content/m1_ft.zip")
```
- Untuk tiap putaran harus tercetak `-> .../models/m1_ft/foldN (int8 total ... MB)`.
- Ukuran zip sekitar 560 MB. Catat angka dari `ls -la` untuk dicocokkan nanti.
- Kalau unduhan tidak mulai juga, buka panel Files di sisi kiri Colab, klik kanan `m1_ft.zip`, lalu pilih
  Download.
- Tutup Colab hanya setelah zip di laptop dipastikan utuh (langkah pertama di bagian laptop).

---

## Laptop

### Ekstrak dan periksa
```powershell
cd E:\speech\belanja_asr
(Get-Item $HOME\Downloads\m1_ft.zip).Length
tar -tf $HOME\Downloads\m1_ft.zip
tar -xf $HOME\Downloads\m1_ft.zip -C models
Get-ChildItem -Recurse models\m1_ft -Filter *.onnx | Select-Object FullName
```
Ukuran berkas harus sama dengan hasil `ls -la` di Colab. Zip berisi 25 berkas, dan setelah diekstrak ada
15 berkas `.onnx` di `models\m1_ft\fold0..fold4`. Folder `models/m1_ft/` sudah masuk `.gitignore`.

### Evaluasi dan latensi
Model dari tiap putaran hanya diuji pada pembicara uji putaran itu (sesuai `splits.json`):

| Putaran | Pembicara uji |
|---|---|
| fold0 | spk01 |
| fold1 | spk02 |
| fold2 | spk03 |
| fold3 | spk04 |
| fold4 | spk05 |

```powershell
python run_m1_zipformer.py --model-dir models/m1_ft/fold0 --int8 --speakers spk01 --nama M1_finetune_int8 --out hasil/m1_ft_f0.csv
python run_m1_zipformer.py --model-dir models/m1_ft/fold1 --int8 --speakers spk02 --nama M1_finetune_int8 --out hasil/m1_ft_f1.csv
python run_m1_zipformer.py --model-dir models/m1_ft/fold2 --int8 --speakers spk03 --nama M1_finetune_int8 --out hasil/m1_ft_f2.csv
python run_m1_zipformer.py --model-dir models/m1_ft/fold3 --int8 --speakers spk04 --nama M1_finetune_int8 --out hasil/m1_ft_f3.csv
python run_m1_zipformer.py --model-dir models/m1_ft/fold4 --int8 --speakers spk05 --nama M1_finetune_int8 --out hasil/m1_ft_f4.csv
python gabung_hasil.py hasil/m1_ft_f0.csv hasil/m1_ft_f1.csv hasil/m1_ft_f2.csv hasil/m1_ft_f3.csv hasil/m1_ft_f4.csv -o hasil/m1_finetune_full.csv
```
Setiap kali `run_m1_zipformer.py` jalan, pastikan tercetak `encoder: encoder-epoch-N-avg-1.int8.onnx`.
Itu tandanya yang dipakai memang model hasil fine-tune. Satu perintah memproses 80 kalimat milik pembicara
tersebut, tetapi yang masuk laporan hanya 16 kalimat uji. Penyaringan ke 80 rekaman uji dilakukan oleh
`--uji80` dan `buat_dokumentasi.py`.

### Bandingkan dan buat dokumentasi
```powershell
python evaluasi.py hasil/m1_int8.csv hasil/m1_finetune_full.csv --uji80
python diagnosa_hasil.py hasil/m1_finetune_full.csv
python buat_dokumentasi.py --m1 hasil/m1_finetune_full.csv
```
Sebagai pembanding, pakai `hasil/m1_int8.csv`, jangan `m1_int8_kw30.csv`. Pengaturan `kw30` dicari dengan
melihat 48 dari 80 rekaman uji, sementara M1 fine-tune memakai pengaturan NLU bawaan.

---

## Opsi yang bisa diubah

| Argumen | Bawaan | Kapan perlu diubah |
|---|---|---|
| `--lr` | 0.004 | Loss val naik atau diam di tempat: coba 0.002. Turunnya lambat sekali: coba 0.008. |
| `--epochs` | 30 | Epoch terbaik selalu di akhir: tambah. Selalu di awal: kurangi. |
| `--batch` | 8 | Memori GPU tidak cukup: turunkan ke 4. |
| `--folds` | semua | Untuk melanjutkan putaran tertentu, misalnya `--folds 3 4`. |
| `--model-args` | kosong | Hanya dipakai kalau Sel 6 gagal karena ukuran bobot. |

## Masalah yang pernah saya temui

| Gejala | Penyebab | Solusi |
|---|---|---|
| `No such attribute 'context_size'` | `latih_m1.py` versi lama | `git pull` (sudah diperbaiki) |
| Val loss tidak berubah sama sekali sebelum dan sesudah uji cepat | GradScaler bawaan melewati semua langkah | `git pull` (sudah diperbaiki dengan `init_scale=1.0`) |
| `KeyError: '<unk>'` saat ekspor | `tokens.txt` dari bookbot memakai `<UNK>` dan `<eps>` | `git pull` (sudah diperbaiki di `ekspor_m1.py`) |
| Zip tidak pernah muncul di Google Drive | Kuota Drive penuh, dan unggahan gagal tanpa pesan error | Simpan di disk Colab lalu unduh dengan `files.download`, seperti di Sel 9 |
| `torchaudio==2.14.0` tidak ditemukan | torchaudio tidak lagi dirilis untuk setiap versi torch | Copot torchaudio (Sel 2) |
