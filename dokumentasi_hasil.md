# Dokumentasi Hasil Uji Empat Model

Berkas ini dibuat oleh `buat_dokumentasi.py` pada 2026-12-11 16:31. Keempat model diuji pada **80 rekaman uji yang sama**, yaitu pasangan pembicara dan kalimat yang tidak pernah dipakai saat pelatihan.

## 1. Ringkasan metrik

| Model | Item F1 | Presisi | Recall | Intent | Kalimat benar | Latensi p50 / p95 (ms) |
|---|---|---|---|---|---|---|
| M0 Whisper tiny (+prompt) | 0.855 | 0.934 | 0.789 | 73.8% | 45.0% | 351 / 376 |
| M1 Zipformer streaming tanpa fine-tune (int8) | 0.872 | 0.966 | 0.794 | 85.0% | 47.5% | 56 / 149 |
| M1 Zipformer streaming fine-tune (int8) | 0.966 | 0.994 | 0.939 | 98.8% | 86.2% | 56 / 73 |
| M2 wav2vec2 XLS-R Indonesia (fine-tune) | 0.986 | 0.994 | 0.978 | 98.8% | 93.8% | 1745 / 3078 |
| M3 BC-ResNet (kosakata tertutup) | 0.259 | 0.210 | 0.339 | 45.0% | 2.5% | 10 / 12 |

Tentang latensi: angkanya diambil langsung dari berkas hasil. M2 diukur di CPU Colab, model lainnya di laptop. Untuk M1 dan M3 (streaming), latensi dihitung sejak potongan audio terakhir masuk. Untuk M0 dan M2, latensi adalah waktu memproses satu kalimat utuh. Penjelasan lebih lanjut ada di bagian keterbatasan.

Tentang M1: kedua baris M1 berasal dari model Zipformer fonem yang sama dengan NLU fonem bawaan. Versi fine-tune dilatih mengikuti pembagian `splits.json` (5 putaran, sama seperti M2 dan M3), jadi pembicara dan kalimat uji tidak ikut terlihat waktu pelatihan.

### Tingkat kesalahan transkripsi

| Model | WER | CER | PER |
|---|---|---|---|
| M0 Whisper tiny (+prompt) | 36.0% | 22.0% | – |
| M1 Zipformer streaming tanpa fine-tune (int8) | – | – | 14.0% |
| M1 Zipformer streaming fine-tune (int8) | – | – | 4.4% |
| M2 wav2vec2 XLS-R Indonesia (fine-tune) | 12.1% | 2.5% | – |
| M3 BC-ResNet (kosakata tertutup) | – | – | – |

WER, CER, dan PER memakai `error_rate()` di `metrics.py`: jumlah edit distance dibagi jumlah token di naskah, dengan token berupa kata, karakter (tanpa spasi), atau fonem. Teks dinormalisasi dulu dengan `normalize()` dari `nlu.py`. PER dihitung terhadap fonem hasil g2p, jadi hanya perkiraan. M3 tidak menghasilkan transkripsi, sehingga tidak punya angka ini.

## 2. Akurasi per jenis perintah (kalimat benar)

| Model | tambah | centang | hapus |
|---|---|---|---|
| M0 Whisper tiny (+prompt) | 22/40 | 13/30 | 1/10 |
| M1 Zipformer streaming tanpa fine-tune (int8) | 18/40 | 16/30 | 4/10 |
| M1 Zipformer streaming fine-tune (int8) | 35/40 | 26/30 | 8/10 |
| M2 wav2vec2 XLS-R Indonesia (fine-tune) | 37/40 | 29/30 | 9/10 |
| M3 BC-ResNet (kosakata tertutup) | 1/40 | 1/30 | 0/10 |

## 3. Barang yang paling sering terlewat

- **M0 Whisper tiny (+prompt)**: telur (5), tisu (3), wortel (3), sawi (2), sirup (2), tepung terigu (2)
- **M1 Zipformer streaming tanpa fine-tune (int8)**: wortel (4), apel (3), bawang merah (2), sawi (2), jus jeruk (2), cabai (2)
- **M1 Zipformer streaming fine-tune (int8)**: tahu (1), jahe (1), cabai (1), apel (1), air mineral (1), mie instan (1)
- **M2 wav2vec2 XLS-R Indonesia (fine-tune)**: tepung beras (1), mie instan (1), teh celup (1), brokoli (1)
- **M3 BC-ResNet (kosakata tertutup)**: susu (5), telur (5), cabai (4), minyak goreng (4), wortel (4), ikan (3)

## 4. Contoh keluaran per model

Tiap contoh memperlihatkan **keluaran mentah model** dan **hasil setelah pencocokan** (intent dan barang). Tanda ✓ artinya intent dan semua barangnya benar.

### spk01 kalimat 2 (tambah)

- **Naskah:** Beli telur sama ikan.
- **Jawaban benar:** intent `tambah`, barang: ikan, telur

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `belitelur sama ikan` | tambah | ikan | ✗ |
| M1z | `l i \| t ə l u r \| s a m a \| i k a n` | tambah | ikan, telur | ✓ |
| M1 | `b ə l i \| t ə l u r \| s a m a \| i k a n` | tambah | ikan, telur | ✓ |
| M2 | `beli telur sama ikan` | tambah | ikan, telur | ✓ |
| M3 | `jahe(0.67) santan(0.54) telur(0.53) telur puyuh(0.37)` | tambah | jahe, santan, telur, telur puyuh | ✗ |

### spk04 kalimat 23 (tambah)

- **Naskah:** Apa ya, tambahin tepung terigu sama mentega.
- **Jawaban benar:** intent `tambah`, barang: mentega, tepung terigu

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `apaya tambahin, tepung, teregu, sama, mentega,` | tambah | mentega, tepung terigu | ✓ |
| M1z | `a p a \| j a \| t a m b a h i n \| t ə p u ŋ \| t ə r i ɡ u \| s a m a \| m ə n t e ɡ a` | tambah | mentega, tepung terigu | ✓ |
| M1 | `a p a \| i j a \| t a m b a h i n \| t ə p u ŋ \| t ə r i ɡ u \| s a m a \| m ə n t e ɡ a` | tambah | mentega, tepung terigu | ✓ |
| M2 | `apa ya tambahin tepung terigu sama mentega` | tambah | mentega, tepung terigu | ✓ |
| M3 | `ayam(0.56) garam(0.72) tahu(0.61)` | tambah | ayam, garam, tahu | ✗ |

### spk02 kalimat 22 (tambah)

- **Naskah:** Oh iya, beli sabun cuci piring sama saus sambal.
- **Jawaban benar:** intent `tambah`, barang: sabun cuci piring, saus sambal

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `oh ya, beli sabun cuci piring, sama saus sambal` | tambah | sabun cuci piring, saus sambal | ✓ |
| M1z | `o h \| i j a \| b ə l i \| s a b u n \| tʃ u tʃ i \| p i r i ŋ \| s a m a \| s a u s \| s a m b a l` | tambah | sabun cuci piring, saus sambal | ✓ |
| M1 | `o h \| i j a \| b ə l i \| s a b u n \| tʃ u tʃ i \| p i r i ŋ \| s a m a \| s a ʔ u s \| s a m b a l` | tambah | sabun cuci piring, saus sambal | ✓ |
| M2 | `oyabeli sabun cuci piring sama saus sambal` | tambah | sabun cuci piring, saus sambal | ✓ |
| M3 | `saus sambal(0.55) hapus(0.40) centang(0.39)` | hapus | saus sambal | ✗ |

### spk03 kalimat 25 (tambah)

- **Naskah:** Stok habis, perlu tisu, air mineral, dan kopi.
- **Jawaban benar:** intent `tambah`, barang: air mineral, kopi, tisu

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `stock habits, perluti su, air mineral dan kopi` | tambah | air mineral, kopi | ✗ |
| M1z | `s t o tʃ ʔ \| h a b i s \| p ə r l u t i s u \| a i r \| m ə n ə r a l \| d a n \| k o p i` | tambah | kopi, tisu | ✗ |
| M1 | `s t o k \| h a b i s \| b ə l u \| t i s u \| a ʔ i r \| m ə r a l \| d a n \| k o p i` | tambah | kopi, tisu | ✗ |
| M2 | `stok habis perlu tisu air meneral dan kopi` | tambah | air mineral, kopi, tisu | ✓ |
| M3 | `buncis(0.69) jus jeruk(0.91) sirup(0.68) susu(0.96) hapus(0.45)` | hapus | buncis, jus jeruk, sirup, susu | ✗ |

### spk05 kalimat 66 (centang)

- **Naskah:** Kangkung dua ikat udah dapat.
- **Jawaban benar:** intent `centang`, barang: kangkung

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `kangkung, dua ikan, udandapat,` | tambah | ikan, kangkung | ✗ |
| M1z | `k a m p u ŋ \| d u a \| i k a t \| m u d a h \| d a p a t` | centang | - | ✗ |
| M1 | `k a ŋ k u ŋ \| d u ʔ a \| i k a t \| u d a h \| d a p a t` | centang | kangkung | ✓ |
| M2 | `kangkung dua ikat udah dapat` | centang | kangkung | ✓ |
| M3 | `semangka(0.54)` | tambah | semangka | ✗ |

### spk04 kalimat 60 (centang)

- **Naskah:** Kecap manis sudah diambil.
- **Jawaban benar:** intent `centang`, barang: kecap manis

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `kecap manis, sudah diambil` | centang | kecap manis | ✓ |
| M1z | `tʃ a p \| m a n i \| s u d a h \| d i a m b i l` | centang | kecap manis | ✓ |
| M1 | `e h \| tʃ a p \| m a n i s \| s u d a h \| d i ʔ a m b i l` | centang | kecap manis | ✓ |
| M2 | `kecap manis sudah diambil` | centang | kecap manis | ✓ |
| M3 | `jahe(0.43) tahu(0.50)` | tambah | jahe, tahu | ✗ |

### spk01 kalimat 67 (centang)

- **Naskah:** Sudah ambil bawang bombay, jahe, dan tepung terigu.
- **Jawaban benar:** intent `centang`, barang: bawang bombay, jahe, tepung terigu

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `sedang belakang bomb bay, jahe, dan tepung kriku` | tambah | bawang bombay, jahe | ✗ |
| M1z | `s u d a h \| h i l \| b o m b o b a j \| dʒ a h e \| d a n \| t ə p u ŋ \| k ə r i ɡ u` | centang | bawang bombay, jahe, tepung terigu | ✓ |
| M1 | `s u d a h \| a m b i l \| b a w a ŋ \| p o b a j a h e \| d a n \| t ə p u ŋ \| t ə r i ɡ u` | centang | bawang bombay, tepung terigu | ✗ |
| M2 | `sudah ambil bawang bobai jahe dan tepung teriku` | centang | bawang bombay, jahe, tepung terigu | ✓ |
| M3 | `ayam(0.34) bayam(0.73) kangkung(0.54) kol(0.70) mie instan(0.71) sawi(0.72) tahu(0.61) timun(0.91)` | tambah | ayam, bayam, kangkung, kol, mie instan, sawi, tahu, timun | ✗ |

### spk02 kalimat 77 (hapus)

- **Naskah:** Batal air mineral sama jus jeruk.
- **Jawaban benar:** intent `hapus`, barang: air mineral, jus jeruk

| Model | Keluaran mentah | Intent | Barang terbaca | |
|---|---|---|---|---|
| M0 | `batal air mineral sama jujjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj` | hapus | air mineral | ✗ |
| M1z | `b a t a l \| a i r \| m i n ə r a l \| s a m a \| dʒ u s \| dʒ ə r u ʔ` | hapus | air mineral, jus jeruk | ✓ |
| M1 | `b a t a l \| a ʔ i r \| m i n e r a l \| s a m a \| dʒ u s \| dʒ ə r u k` | hapus | air mineral, jus jeruk | ✓ |
| M2 | `batal air mineral sama jus jeruk` | hapus | air mineral, jus jeruk | ✓ |
| M3 | `air mineral(0.67)` | tambah | air mineral | ✗ |

Arti keluaran mentah: M0 = teks Whisper; M1z = urutan fonem; M1 = urutan fonem; M2 = teks CTC; M3 = kata kunci terdeteksi (probabilitas).

## 5. Rangkuman kasus

- Kalimat yang benar di **semua** model: 2 dari 80
- Kalimat yang salah di **semua** model: 3 dari 80
- Kalimat yang hanya dikenali benar oleh M2: 6

## 6. Keterbatasan

- Data uji cuma 80 rekaman, jadi selisih kecil antarmodel belum bisa dipastikan.
- Naskahnya (pola kalimat dan 50 barang) sama di data latih dan data uji, sehingga hasil ini hanya berlaku untuk domain tertutup ini.
- Latensi tidak diukur di mesin yang sama untuk semua model. M2 diukur di Colab dan angkanya jauh di atas laptop.
- Latensi belum mencakup waktu NLU (kecuali M3) dan deteksi akhir ucapan (VAD/endpoint) yang tetap diperlukan di aplikasi sungguhan.
- Aturan pencocokan teks/fonem ke barang disusun setelah melihat kesalahan di data yang sama, jadi hasil M0 dan M1 agak optimistis.
- Yang belum diuji: kondisi bising, perangkat target (HP), dan barang di luar 50 item.
