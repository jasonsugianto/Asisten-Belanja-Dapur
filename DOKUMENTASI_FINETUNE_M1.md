# Dokumentasi Fine-tune M1 (Zipformer streaming fonem)

M1 di-fine-tune memakai rekaman proyek supaya akurasinya naik, sementara latensinya tetap di kisaran 30 ms.
Pembagian datanya mengikuti `splits.json`, sama dengan M2 dan M3. Data uji berisi pembicara baru dan
kalimat baru, sehingga hasil M1 bisa dibandingkan langsung dengan model lain.

```
COLAB (GPU, tanpa Google Drive)                                  LAPTOP
git clone repo  ->  unduh_m1_pytorch.py                    ┌──>  run_m1_zipformer.py ×5
                    latih_m1.py --cek                      │     gabung_hasil.py
                    latih_m1.py --uji-cepat                │     evaluasi.py --uji80
                    latih_m1.py            (5 putaran)     │     buat_dokumentasi.py
                    ekspor_m1.py  ->  m1_ft.zip  (unduh) ──┘
```

Pelatihan dikerjakan di Colab dengan notebook [`colab/finetune_m1.ipynb`](colab/finetune_m1.ipynb). Evaluasi dan pengukuran latensi dikerjakan di laptop, supaya angkanya setara
dengan M1 versi lama yang juga diukur di laptop dengan 2 thread.

Hasil akhirnya pada 80 rekaman uji (diukur di laptop): item F1 0,966, intent 98,8%, kalimat benar 86,2%,
latensi p50/p95 56/73 ms.

---

## Lingkungan di Colab

Pelatihan berjalan di Colab dengan GPU T4, Python 3.13.18, dan CUDA 13.0. Semua berkas disimpan di disk Colab
(`/content`), tidak di Google Drive. Keputusan ini diambil setelah unggahan ke Drive gagal tanpa pesan
error karena kuotanya penuh. Konsekuensinya, isi `/content` hilang kalau sesi terputus, jadi tab Colab
dibiarkan terbuka sampai semua hasil terunduh. Lima putaran pelatihan memakan waktu 21 menit 33 detik
(sekitar 4 menit per putaran), dan ekspor ONNX 8 menit.

Versi pustaka yang dipakai:

| Pustaka | Versi / sumber | Alasan |
|---|---|---|
| torch | 2.14.0 (cu130) | Wheel k2 terbaru hanya tersedia untuk torch 2.14.0, bukan 2.14.1 |
| torchaudio | dicopot | Versi 2.14 tidak dirilis, dan proyek ini tidak memakainya |
| k2 | `1.24.4.dev20261125+cuda13.0.torch2.14.0` | Wheel yang cocok dengan CUDA 13.0, torch 2.14.0, dan Python 3.13 |
| icefall | clone dari `k2-fsa/icefall` | Resep `pruned_transducer_stateless7_streaming` |
| lainnya | lhotse, g2p_id_py, onnx, onnxruntime, huggingface_hub, soundfile | Data, fonem, ekspor ONNX, unduh model |

Repo proyek di-clone dari branch `main`, termasuk rekaman di `processed/`, jadi tidak ada data yang perlu
diunggah terpisah. Sebelum pelatihan, dua pengecekan dijalankan. `cek_processed.py` menemukan 400 berkas
dengan 0 format salah, dan `cek_fonem.py` memastikan semua fonem hasil g2p ada di `tokens.txt`.

## Bobot awal

Berkas ONNX di `models/zipformer_id` hanya bisa dipakai untuk inferensi. Untuk fine-tune, checkpoint
PyTorch `bookbot/pruned-transducer-stateless7-streaming-id` diunduh dengan `unduh_m1_pytorch.py`.

Checkpoint itu lalu dicek dengan `latih_m1.py --cek`. Arsitekturnya cocok dengan resep icefall (vocab 33),
dan loss validasi model pretrained 0,336 (diukur pada 8 rekaman).

## Uji cepat

Sebelum pelatihan penuh, `latih_m1.py --uji-cepat` dijalankan selama kira-kira satu menit untuk memastikan
semua tahap berjalan. Uji ini selesai tanpa error dan val loss-nya berubah. Hasilnya tersimpan di
`exp_m1_uji/` dan tidak dipakai untuk laporan.

## Pelatihan 5 putaran

| Pengaturan | Nilai |
|---|---|
| Data per putaran | 144 rekaman latih, 16 rekaman val. Rekaman uji tidak dipakai sama sekali |
| Epoch | 30 |
| Batch | 8 |
| Optimizer | ScaledAdam, lr 0,004 |
| Presisi | fp16, GradScaler dengan `init_scale=1.0` |
| Pemilihan model | Epoch dengan loss val terendah, disimpan sebagai `exp_m1/fold{i}/epoch-{n}.pt` |

Di semua putaran, loss val turun 51–65% dibanding model pretrained, dengan epoch terbaik antara 14 dan 24.
Putaran 2 punya loss val terendah (0,144), sehingga model dari putaran ini yang dipakai di web.

| Putaran | Epoch terbaik | Loss val awal → terbaik |
|---|---|---|
| 0 | 18 | 0,449 → 0,171 |
| 1 | 24 | 0,385 → 0,164 |
| 2 | 16 | 0,410 → 0,144 |
| 3 | 14 | 0,539 → 0,265 |
| 4 | 17 | 0,449 → 0,198 |

GradScaler sesekali melewati langkah di awal pelatihan karena overflow fp16, dan ini tidak mengganggu
hasil.

## Ekspor

`ekspor_m1.py` mengubah checkpoint terbaik tiap putaran menjadi ONNX int8 di `models/m1_ft/fold0..fold4`.
Berkas `.int8.onnx`, `tokens.txt`, dan `info.json` dikemas menjadi `m1_ft.zip` berukuran sekitar 560 MB
(25 berkas), lalu diunduh dengan `files.download`. Setelah diekstrak di laptop, ukuran zip dicocokkan
dengan ukuran di Colab, dan ke-15 berkas `.onnx` ada lengkap. Folder `models/m1_ft/` tidak masuk Git
(`.gitignore`).

---

## Evaluasi di laptop

Model dari tiap putaran hanya diuji pada pembicara uji putaran itu, sesuai `splits.json`:

| Putaran | Pembicara uji | Berkas hasil |
|---|---|---|
| fold0 | spk01 | `hasil/m1_ft_f0.csv` |
| fold1 | spk02 | `hasil/m1_ft_f1.csv` |
| fold2 | spk03 | `hasil/m1_ft_f2.csv` |
| fold3 | spk04 | `hasil/m1_ft_f3.csv` |
| fold4 | spk05 | `hasil/m1_ft_f4.csv` |

Inferensi memakai `run_m1_zipformer.py` dengan model int8 dan nama `M1_finetune_int8`. Di setiap run,
encoder yang termuat adalah `encoder-epoch-N-avg-1.int8.onnx`, yang menandakan model hasil fine-tune.
Kelima berkas digabung dengan `gabung_hasil.py` menjadi `hasil/m1_finetune_full.csv`.

Setiap run memproses 80 kalimat milik pembicara tersebut, tetapi yang dilaporkan hanya 16 kalimat ujinya.
Penyaringan ke 80 rekaman uji dilakukan oleh `evaluasi.py --uji80` dan `buat_dokumentasi.py`.

Sebagai pembanding dipakai `hasil/m1_int8.csv` (M1 tanpa fine-tune), bukan `m1_int8_kw30.csv`. Pengaturan
`kw30` dicari dengan melihat 48 dari 80 rekaman uji, sedangkan M1 fine-tune memakai pengaturan NLU bawaan,
jadi membandingkan keduanya tidak adil.

## Hasil

| Model | Item F1 | Intent | Kalimat benar | PER | Latensi p50/p95 |
|---|---|---|---|---|---|
| M1 tanpa fine-tune (int8) | 0,872 | 85,0% | 47,5% | 14,0% | 56/149 ms |
| M1 fine-tune (int8) | 0,966 | 98,8% | 86,2% | 4,4% | 56/73 ms |

Fine-tune menaikkan akurasi dengan jelas tanpa menambah latensi.

## Masalah yang muncul selama pengerjaan

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| `No such attribute 'context_size'` | `latih_m1.py` belum membaca argumen dari parser resep | `latih_m1.py` diubah agar memakai `get_parser()` dari resep |
| Val loss sama persis sebelum dan sesudah uji cepat | GradScaler bawaan melewati semua langkah | `init_scale=1.0` seperti di icefall, ditambah hitungan langkah yang dilewati |
| `KeyError: '<unk>'` saat ekspor | `tokens.txt` dari bookbot memakai `<UNK>` dan `<eps>` | `ekspor_m1.py` memetakan `<eps>`/`<UNK>` ke `<blk>`/`<unk>` |
| Zip tidak muncul di Google Drive | Kuota Drive penuh dan unggahan gagal tanpa pesan | Berkas disimpan di disk Colab lalu diunduh langsung |
| `torchaudio==2.14.0` tidak ditemukan | torchaudio tidak lagi dirilis untuk setiap versi torch | torchaudio dicopot |
