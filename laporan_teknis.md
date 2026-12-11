# Laporan Teknis: TrolleyTalk, Asisten Daftar Belanja Dapur Berbasis Suara

> (bab 4) dan hasil user testing (bab 6). Angka-angka lainnya diambil dari berkas di `hasil/`, dari
> `dokumentasi_hasil.md`, dan dari kode sumber.

---

## 1. Introduction

### Background
Kebanyakan orang mencatat daftar belanja di kertas atau aplikasi catatan. Masalahnya, waktu sedang memasak
atau berbelanja, tangan sering basah, kotor, atau sibuk memegang troli, jadi mengetik di ponsel cukup
merepotkan. Suara bisa jadi pengganti ketikan. Hanya saja, layanan pengenal suara umum yang berbasis cloud
perlu internet, mengirim audio ke server pihak lain, dan sering keliru menangkap nama barang lokal seperti
"santan", "kangkung", atau "kecap manis".

### Real-world problem
Pengguna ingin bisa menambah, mencentang, dan menghapus barang di daftar belanja tanpa menyentuh layar,
dengan bahasa sehari-hari yang bercampur antara baku dan santai ("tambahin", "udah dapat", "nggak jadi").

### Target user
Siapa pun yang mengurus belanja rumah tangga dalam bahasa Indonesia, misalnya ibu atau bapak rumah tangga
dan anak kos. Biasanya mereka menyusun daftar sambil memasak atau mengecek kulkas, lalu membawanya ke pasar
atau supermarket.

### User problem
- Tangan tidak bebas waktu memasak atau mendorong troli.
- Mengetik nama barang satu-satu memakan waktu.
- Asisten suara umum tidak mengerti perintah daftar belanja (tambah, centang, hapus) dan butuh internet.

### Problem statement
Bagaimana caranya membuat pengenal perintah suara berbahasa Indonesia untuk daftar belanja yang
(1) tepat mengenali intent dan nama barang, (2) cukup cepat sehingga terasa *real-time*, dan (3) berjalan
di perangkat pengguna sendiri tanpa server ASR?

### Project objectives
1. Membuat dataset perintah belanja berisi 80 kalimat yang dibaca 5 pembicara.
2. Membandingkan empat pendekatan ASR (M0–M3) pada data uji yang sama, dengan pembicara **dan** kalimat
   yang tidak pernah muncul saat pelatihan.
3. Memilih model yang paling seimbang antara akurasi dan latensi untuk dijalankan secara lokal.
4. Membuat aplikasi web yang menjalankan model pilihan itu langsung di browser.

### Project scope
- Bahasa Indonesia dengan domain tertutup: **50 barang dapur** dan **3 intent** (`tambah`, `centang`, `hapus`).
- Satu ucapan boleh berisi lebih dari satu barang. Rata-ratanya 2,25 barang per kalimat.
- Aplikasi hanya mencatat nama barang. Jumlah dan satuan ("dua liter") tidak diambil dari suara dan tidak
  bisa diisi manual.
- Di luar cakupan: barang selain 50 item tadi, percakapan bebas, dan pengujian formal di tempat bising.

---

## 2. Speech Recognition Fundamentals

### Speech Recognition concepts
*Automatic Speech Recognition* (ASR) mengubah sinyal audio menjadi deretan simbol, bisa berupa kata,
karakter, atau fonem. Di proyek ini ada tiga macam keluaran:
- **Teks kata/karakter**, dari M0 Whisper dan M2 wav2vec2.
- **Fonem IPA**, dari M1 Zipformer. Contohnya "telur" menjadi `t ə l u r`.
- **Kata kunci tertutup**, dari M3 BC-ResNet, berupa probabilitas untuk 52 kelas (50 barang ditambah
  hapus dan centang).

Karena yang dicari adalah perintah, keluaran ASR masih perlu diolah oleh tahap **NLU** (*Natural Language
Understanding*) supaya menjadi intent dan daftar barang.

### Speech processing
- **Resampling** ke 16 kHz mono. Rekaman aslinya 48 kHz (320 berkas) dan 44,1 kHz (80 berkas).
- **Fitur akustik**: fbank/log-mel 80 dimensi untuk M1, dan log-mel 40 dimensi dengan STFT 512 serta hop
  10 ms untuk M3. M0 dan M2 memakai ekstraktor fiturnya masing-masing (log-mel di Whisper, CNN atas
  gelombang mentah di wav2vec2).
- **Normalisasi** amplitudo dilakukan per rekaman (M2) atau per jendela (M3).
- **Augmentasi** saat pelatihan berupa perubahan kecepatan 0,9–1,1× dan derau Gaussian dengan SNR
  15–35 dB (M1, M2). M3 juga diberi jendela yang isinya hanya derau, dengan SNR 5–30 dB.

### Speech Recognition pipeline
```
mikrofon → 16 kHz mono → fitur akustik → model akustik → dekoder → teks/fonem → NLU → (intent, barang) → daftar belanja
```

### Selected model
Model yang dipilih adalah **M1: Zipformer streaming transducer berbasis fonem**. Basisnya checkpoint bookbot
`pruned-transducer-stateless7-streaming-id` yang di-fine-tune dengan data proyek lalu diekspor ke ONNX
int8. Akurasinya hampir menyamai model terbaik (item F1 0,966, sementara M2 0,986), padahal latensinya
kira-kira 31 kali lebih kecil (56 ms dibanding 1745 ms pada p50). M1 juga mendukung *streaming* dan
ukurannya masih muat untuk browser (berkas model WASM sekitar 127 MB).

### Model architecture
- **Encoder Zipformer**: Transformer bertingkat yang setiap tingkatnya bekerja pada laju frame berbeda
  (lewat downsampling dan upsampling). Encoder diproses per *chunk* dengan cache, sehingga bisa streaming.
- **Prediction network (decoder)**: jaringan kecil yang hanya melihat beberapa token sebelumnya (stateless).
- **Joiner**: menggabungkan keluaran encoder dan decoder untuk menghasilkan distribusi token berikutnya.
- **Loss**: *pruned RNN-T*, mengikuti resep icefall `pruned_transducer_stateless7_streaming`.
- **Kosakata**: fonem IPA bahasa Indonesia ditambah simbol `|` sebagai pembatas kata.

Model pembandingnya:
- **M0 Whisper tiny**: Transformer encoder-decoder multibahasa, dijalankan dengan faster-whisper (int8,
  CPU) tanpa pelatihan tambahan.
- **M2 wav2vec2 XLS-R large** (`indonesian-nlp/wav2vec2-large-xlsr-indonesian`): 24 lapisan Transformer
  di atas CNN gelombang, dengan kepala CTC tingkat karakter. Fine-tune dilakukan dengan feature encoder
  dibekukan.
- **M3 BC-ResNet**: CNN *broadcasted residual*, yaitu konvolusi frekuensi 3×1 ditambah konvolusi waktu 1×3
  berdilatasi. Versi yang dipakai lebih sederhana (tanpa SubSpectralNorm) dan dilatih dari nol sebagai
  klasifikasi multi-label pada jendela 1,2 detik.

### Local inference
- **Laptop**: sherpa-onnx (onnxruntime) dengan model int8, 2 thread, chunk 100 ms, dan *greedy search*.
- **Browser**: sherpa-onnx yang dikompilasi ke WebAssembly dengan emscripten. Model diunduh satu kali dari
  Hugging Face dan disimpan di Cache Storage. Sesudah itu semua pemrosesan audio terjadi di perangkat
  pengguna, dan tidak ada audio yang dikirim ke server.

### Relevant algorithms
- **RNN-T (transducer)** dengan *greedy search* untuk dekode streaming di M1.
- **CTC** (*Connectionist Temporal Classification*) untuk M2. **Penjajaran paksa CTC (Viterbi)** dipakai
  untuk mencari batas waktu tiap kata sebagai label M3 (`potong_kata.py`).
- **Edit distance (Levenshtein)** untuk menghitung WER/CER/PER dan juga dipakai di NLU.
- **Pencocokan aproksimatif lokal pada fonem** (`nlu_phoneme.py`). Nama barang dan kata perintah diubah dulu
  ke fonem dengan g2p. Setelah itu dicari bagian keluaran ASR yang cocok, dengan batas kesalahan
  `floor(0,22 × panjang pola)`. Pasangan fonem yang sering tertukar (k↔ʔ, h↔ʔ, e↔ə, p↔b, t↔d, k↔ɡ,
  tʃ↔dʒ) hanya dihitung 0,3, bukan 1. Dari semua kecocokan, dipilih yang terbaik dan tidak saling tumpang
  tindih.
- **NLU teks** (`nlu.py`) untuk M0 dan M2. Langkahnya: cocokkan frasa terpanjang dengan leksikon dan nama
  lain ("cabe", "migor", "indomie"), cocokkan sisa token secara fuzzy (SequenceMatcher ≥ 0,85), lalu
  tentukan intent dari kata kunci (`batal`, `nggak jadi` → hapus; `sudah`, `udah dapat` → centang;
  selain itu tambah).
- **Deteksi awal dan akhir ucapan berbasis energi** di aplikasi web (dijelaskan di bab 3).

### Model limitations
- Keluaran fonem tidak bisa dibaca langsung sebagai teks dan sangat bergantung pada NLU fonem. WER tidak
  bisa dihitung, yang bisa hanya PER terhadap fonem hasil g2p.
- Hanya 50 barang di leksikon yang dikenali. Barang baru baru bisa dikenali setelah `nlu.py` diubah dan polanya
  diekspor ulang.
- Fine-tune hanya memakai 5 pembicara, jadi belum terbukti apakah model tetap bagus untuk aksen, usia, atau
  mikrofon lain.
- Model WASM sekitar 127 MB membuat unduhan pertama berat, dan di ponsel dengan memori kecil bisa gagal dimuat.

---

## 3. System Design

### System architecture
```
LAPTOP / COLAB (pengembangan)                              BROWSER PENGGUNA (produksi)
dataset → latih_m1.py (Colab GPU) → ekspor_m1.py (ONNX)    ┌─────────────────────────────────────┐
        → build sherpa-onnx WASM (Colab) ─────────────┐    │ index.html + JS (Vercel, statis)     │
        → unggah_model_hf.py ─> Hugging Face (.data) ─┼──> │ sherpa-onnx WASM + model .data (cache)│
nlu.py → ekspor_nlu_web.py → nlu_patterns.json ───────┘    │ voice.js → asr.js → nlu.js → store.js │
                                                           └─────────────────────────────────────┘
```
Vercel cuma melayani berkas statis. Tidak ada server ASR dan tidak ada backend.

### Data flow
1. Audio diambil dari mikrofon (`getUserMedia`, mono, dengan echo cancellation, noise suppression, dan auto gain).
2. AudioWorklet (`pcm-worklet.js`) meneruskan potongan PCM ke thread utama.
3. `voice.js` menurunkan sample rate ke 16 kHz dan mendeteksi kapan ucapan mulai dan selesai.
4. `asr.js` memberikan audio ke recognizer sherpa-onnx, lalu mengambil fonem sementara dan fonem final.
5. `nlu.js` mengubah fonem menjadi intent dan barang berdasarkan pola di `nlu_patterns.json`.
6. `store.js` memperbarui daftar dan riwayat di `localStorage`, kemudian `main.js` memperbarui tampilan.

### Audio streaming
Audio dipotong per 100 ms. Ucapan dianggap mulai setelah ada 2 potongan berturut-turut (200 ms) yang
energinya melewati perkiraan derau latar ditambah margin (14, 10, atau 6 dB untuk sensitivitas rendah,
sedang, atau tinggi). Tiga potongan sebelum titik mulai (*pre-roll*, 300 ms) ikut dikirim ke model supaya
awal kata tidak terpotong. Ucapan ditutup setelah diam selama **jeda diam** (bawaan 700 ms dan bisa diatur)
atau setelah 10 detik.

### Preprocessing
- **Dataset**: `perbaiki_format.py` membetulkan berkas `.wav` yang formatnya palsu, `validasi.py`
  mencocokkan rekaman dengan naskah, dan `konversi.py` memakai ffmpeg untuk mengubahnya ke 16 kHz mono.
- **Aplikasi**: sample rate perangkat diturunkan ke 16 kHz dengan rata-rata kotak. Perkiraan derau latar
  dibuat cepat turun tetapi lambat naik, sehingga ambang bicara bisa menyesuaikan dengan ruangan.
- **Fitur**: fbank 80 dimensi dihitung di dalam sherpa-onnx.

### Local ASR model
Yang dipakai adalah M1 hasil fine-tune putaran (fold) 2, karena loss validasinya paling rendah (0,144).
Encoder, decoder, dan joiner versi int8 beserta `tokens.txt` dibungkus di dalam
`sherpa-onnx-wasm-main-asr.data`.

### Inference pipeline
```
chunk 100 ms → acceptWaveform → decode (selama isReady) → fonem parsial
akhir ucapan → padding 0,4 dtk senyap → inputFinished → decode akhir → fonem final → NLU → aksi
```
Langkah penutup di browser dibuat sama dengan `run_m1_zipformer.py`, supaya hasil di web bisa dibandingkan
dengan hasil evaluasi di laptop.

### Real-time transcription
Selama pengguna berbicara, fonem parsial bisa ditampilkan (opsi "tampilkan fonem" di Pengaturan). Begitu
ucapan selesai, hasil final langsung diterapkan ke daftar. Latensi yang ditampilkan dihitung dari datangnya
potongan audio terakhir sampai daftar selesai diperbarui (dekode akhir ditambah NLU), tanpa menghitung
jeda diam.

### Application interface
Aplikasi web TrolleyTalk (`web/src/main.js`) punya empat halaman:
- **Beranda**: tombol mikrofon, indikator level suara, fonem parsial, dan notifikasi hasil perintah.
- **Daftar**: barang belanja yang dikelompokkan per kategori dengan ikon (`catalog.js`), status centang,
  dan detail barang (tandai sudah/belum dibeli atau hapus).
- **Riwayat**: perintah yang sudah dikenali beserta latensinya.
- **Pengaturan**: jeda diam, sensitivitas mikrofon, tampilan fonem, tombol hapus cache model, dan tombol
  kosongkan daftar. URL model tetap memakai URL bawaan dan tidak bisa diganti pengguna.

---

## 4. Implementation

### Development environment
- M1 dan M2 dilatih di Google Colab dengan GPU. Untuk M1 dipakai T4, dan lima putaran fine-tune selesai
  dalam 21,5 menit (sekitar 4 menit per putaran). M2 butuh sekitar 26 menit untuk lima putaran.
- M3 dilatih dari nol di CPU laptop, sekitar 6 menit per putaran (sekitar 30 menit untuk uji cepat dan lima
  putaran). Epoch terbaik per putaran: 30, 15, 40, 40, dan 35.
- Evaluasi dan pengukuran latensi M0, M1, dan M3 dilakukan di laptop. M2 diukur di CPU Colab.
- Aplikasi web dikembangkan dengan Node.js dan Vite (dev server lokal), lalu di-deploy ke Vercel.

### Hardware
- Laptop evaluasi: Intel Core i7-13620H (generasi ke-13), RAM 16 GB, Windows 11 Home Single Language.
- Colab: GPU NVIDIA T4 untuk pelatihan, CPU Colab untuk latensi M2.
- Uji web oleh pengembang: laptop yang sama dengan Chrome 158.0.8127.108.

### Software
Python 3.12.4 di laptop dan 3.13.18 di Colab, ffmpeg, Node.js v24.18.0, browser modern yang mendukung WebAssembly SIMD dan AudioWorklet, serta
emscripten untuk build WASM di Colab.

### Frameworks/libraries
| Bagian | Pustaka |
|---|---|
| Audio & data | numpy, soundfile, ffmpeg |
| M0 | faster-whisper (CTranslate2, int8) |
| M1 latih | PyTorch, k2, icefall, lhotse, g2p_id_py |
| M1 inferensi | sherpa-onnx, onnx, onnxruntime |
| M2 | PyTorch, transformers (Wav2Vec2ForCTC) |
| M3 | PyTorch (BC-ResNet ditulis sendiri) |
| Model hub | huggingface_hub |
| Web | Vite 7, JavaScript murni tanpa framework, sherpa-onnx WASM |

### Model
| Model | Basis | Pelatihan | Pengaturan utama |
|---|---|---|---|
| M0 | Whisper tiny | tidak dilatih | int8, CPU 4 thread, `initial_prompt` berisi daftar barang |
| M1 | bookbot Zipformer streaming ID (fonem) | fine-tune 5 putaran | 30 epoch, batch 8, ScaledAdam lr 0,004, fp16, epoch terbaik dipilih dari loss val; ekspor ONNX int8 |
| M2 | wav2vec2 XLS-R large Indonesia | fine-tune 5 putaran | 20 epoch, batch 8, lr 3e-5, feature encoder dibekukan, epoch terbaik dipilih dari CER val |
| M3 | BC-ResNet τ=2 | dari nol, 5 putaran | 40 epoch × 2048 contoh, batch 64, lr 2e-3, pos-weight 4, 52 keluaran sigmoid |

### Application implementation
| Berkas | Fungsi |
|---|---|
| `web/src/voice.js` | Mikrofon, konversi ke 16 kHz, deteksi ucapan dari energi, streaming ke model |
| `web/src/asr.js` | Mengunduh dan meng-cache model (Cache Storage), memuat sherpa-onnx WASM, membuat recognizer |
| `web/src/nlu.js` | Versi JavaScript dari `nlu_phoneme.parse_phonemes` |
| `web/src/store.js` | Daftar, riwayat, dan pengaturan di `localStorage` |
| `web/src/catalog.js` | 50 barang beserta kategori dan ikon |
| `web/scripts/cek_nlu.mjs` | Membandingkan NLU JavaScript dengan NLU Python pada 400 rekaman |

NLU JavaScript sudah dicek dengan `npm run cek-nlu`. Hasilnya 400 sama dan 0 beda dibanding Python, jadi
angka akurasi dari evaluasi juga berlaku untuk aplikasinya.

### Technical decisions
1. **Fonem, bukan teks (M1).** Sudah ada model ASR bahasa Indonesia berbasis fonem yang ringan dan bisa
   streaming. Selain itu, NLU fonem lebih tahan terhadap salah eja yang sering muncul di keluaran teks
   (misalnya M0 menulis "teregu" untuk "terigu").
2. **Fine-tune, bukan zero-shot.** Fine-tune menaikkan item F1 M1 dari 0,872 ke 0,966, dan latensinya
   tidak berubah.
3. **Pembagian data uji yang ketat.** Semua pembicara membaca naskah yang sama, jadi memisahkan pembicara
   saja tidak cukup. Data uji di `splits.json` berisi pembicara baru **dan** kalimat baru.
4. **int8.** Model jadi lebih kecil dan lebih cepat di CPU/WASM, tanpa penurunan akurasi yang berarti pada M1.
5. **Inferensi di browser.** Tidak ada biaya server, audio tidak meninggalkan perangkat, dan aplikasi
   tetap bisa dipakai offline setelah model tersimpan di cache.
6. **Berkas .data disimpan di Hugging Face.** Ukurannya melebihi batas 100 MB per berkas di GitHub,
   jadi tidak bisa ditaruh di repo.
7. **M2 tidak dipilih** meskipun paling akurat, karena latensinya 1,7–3,1 detik dan modelnya terlalu besar
   untuk browser.

---

## 5. Technical Experiment

### Dataset/audio samples
| Atribut | Nilai |
|---|---|
| Naskah | 80 kalimat: 40 `tambah`, 30 `centang`, 10 `hapus` |
| Barang | 50 barang dapur, rata-rata 2,25 barang per kalimat |
| Pembicara | 5 (spk01–spk05) |
| Rekaman | 400 (80 × 5), total sekitar 22,7 menit (1364 detik) |
| Durasi per rekaman | 1,51–7,68 detik, rata-rata 3,41 detik |
| Format | asli 48/44,1 kHz, diubah ke 16 kHz mono |

Beberapa contoh kalimat: "Beli telur sama ikan.", "Kangkung dua ikat udah dapat.", dan
"Batal air mineral sama jus jeruk."

### Experimental design
Eksperimen memakai validasi silang 5 putaran (`splits.py`). Ke-80 kalimat dibagi ke dalam 5 kelompok,
masing-masing 16 kalimat dengan komposisi jenis perintah yang seimbang. Untuk putaran ke-*i*:
- **uji**: pembicara *i* dengan kelompok kalimat *i* (16 rekaman),
- **validasi**: pembicara *i+1* dengan kelompok kalimat *i+1*,
- **latih**: 3 pembicara lainnya dengan 3 kelompok kalimat lainnya.

Kalau kelima putaran digabung, didapat **80 rekaman uji**. Setiap rekaman itu adalah pasangan pembicara dan
kalimat yang tidak pernah dilihat model waktu dilatih. Semua model, termasuk yang tidak dilatih, dinilai
pada 80 rekaman yang sama.

### Baseline
- **M0 Whisper tiny** tanpa pelatihan, sebagai gambaran ASR umum.
- **M1 tanpa fine-tune**, untuk melihat seberapa besar pengaruh fine-tune pada model yang dipilih.
- **M2 zero-shot**, untuk melihat pengaruh fine-tune pada M2.

### Experimental conditions
- Rekaman diambil di dalam ruangan yang cukup tenang, dan tidak ditambah derau saat pengujian.
- Inferensi dilakukan per rekaman. Untuk M1, streaming disimulasikan dengan chunk 100 ms.
- Latensi M0, M1, dan M3 diukur di laptop, sedangkan M2 di CPU Colab dengan batch 1.
- NLU untuk M0 dan M1 memakai pengaturan bawaan (`_nlu2` untuk M0). Varian `kw30` tidak dijadikan
  pembanding utama karena pengaturannya dicari dengan melihat sebagian rekaman uji.

### Evaluation metrics
- **Item precision, recall, dan F1**: seberapa cocok kumpulan barang yang dikenali dengan barang di naskah.
- **Akurasi intent**: apakah intent yang dikenali sama dengan jenis kalimatnya.
- **Kalimat benar**: intent **dan** semua barangnya benar. Ini metrik paling ketat, dan yang paling dekat
  dengan apa yang dirasakan pengguna.
- **WER/CER** (M0, M2): edit distance tingkat kata dan karakter setelah normalisasi (huruf kecil, tanpa
  tanda baca, dan CER dihitung tanpa spasi).
- **PER** (M1): edit distance fonem terhadap fonem g2p dari naskah. Ini hanya perkiraan karena acuannya
  hasil g2p, bukan transkripsi fonetik yang dibuat manual.
- **Latensi p50/p95/maks** (ms): untuk model streaming dihitung sejak potongan audio terakhir diterima,
  sedangkan untuk M0 dan M2 berupa waktu memproses satu kalimat utuh.

Semua metrik di atas dihitung oleh `evaluasi.py --uji80` dari berkas di `hasil/`. WER, CER, dan PER memakai
fungsi `error_rate()` di `metrics.py`, yaitu jumlah edit distance (Levenshtein) dibagi jumlah token di naskah
acuan, dengan token berupa kata, karakter, atau fonem.

### Results
| Model | Item F1 | Presisi | Recall | Intent | Kalimat benar |
|---|---|---|---|---|---|
| M0 Whisper tiny (tanpa prompt) | 0,707 | 0,990 | 0,550 | 70,0% | 18,8% |
| M0 Whisper tiny (+prompt) | 0,855 | 0,934 | 0,789 | 73,8% | 45,0% |
| M1 tanpa fine-tune (int8) | 0,872 | 0,966 | 0,794 | 85,0% | 47,5% |
| **M1 fine-tune (int8), dipakai di web** | **0,966** | **0,994** | **0,939** | **98,8%** | **86,2%** |
| M2 zero-shot | 0,915 | 0,969 | 0,867 | 93,8% | 73,8% |
| M2 fine-tune | 0,986 | 0,994 | 0,978 | 98,8% | 93,8% |
| M3 BC-ResNet | 0,259 | 0,210 | 0,339 | 45,0% | 2,5% |

Jumlah kalimat benar untuk tiap jenis perintah:

| Model | tambah (40) | centang (30) | hapus (10) |
|---|---|---|---|
| M0 (+prompt) | 22 | 13 | 1 |
| M1 tanpa fine-tune | 18 | 16 | 4 |
| M1 fine-tune | 35 | 26 | 8 |
| M2 fine-tune | 37 | 29 | 9 |
| M3 | 1 | 1 | 0 |

### WER/CER
| Model | WER | CER | PER |
|---|---|---|---|
| M0 Whisper tiny (tanpa prompt) | 57,2% | 18,8% | – |
| M0 Whisper tiny (+prompt) | 36,0% | 22,0% | – |
| M1 tanpa fine-tune | – | – | 14,0% |
| M1 fine-tune | – | – | 4,4% |
| M2 zero-shot | 25,8% | 5,8% | – |
| M2 fine-tune | 12,1% | 2,5% | – |
| M3 | – | – | – (bukan transkripsi) |

Dengan prompt, WER M0 turun dari 57,2% ke 36,0%, tetapi CER-nya justru naik dari 18,8% ke 22,0%. Ini karena
Whisper sempat berhalusinasi mengulang huruf: di satu rekaman keluarannya "jujjjj…" sampai ratusan karakter,
sehingga CER melonjak meskipun kata-kata lain lebih tepat. Fine-tune menurunkan PER M1 dari 14,0% ke 4,4%
dan WER M2 dari 25,8% ke 12,1%.

### Latency/responsiveness
| Model | p50 (ms) | p95 (ms) | maks (ms) | Mesin |
|---|---|---|---|---|
| M0 Whisper tiny (+prompt) | 351 | 376 | 806 | laptop |
| M1 tanpa fine-tune (int8) | 56 | 149 | 161 | laptop, 2 thread |
| M1 fine-tune (int8) | 56 | 73 | 87 | laptop, 2 thread |
| M2 fine-tune | 1745 | 3078 | 3856 | CPU Colab |
| M3 BC-ResNet | 10 | 12 | 13 | laptop |

M1 butuh sekitar 56 ms untuk merespons setelah pengguna berhenti bicara. Angka ini jauh di bawah kisaran
100–200 ms yang umumnya sudah terasa instan. Di aplikasi, pengguna masih harus menunggu jeda diam 700 ms
sebelum ucapan ditutup, dan WASM yang jalan di satu thread lebih lambat dari onnxruntime native. Latensi di
browser Chrome 158 di laptop yang sama adalah 76 ms (median 11 perintah, rentang 40–86 ms), termasuk NLU.
Delapan dari sepuluh perintah uji dikenali benar seluruhnya. Rinciannya ada di `DOKUMENTASI_WEB.md` bagian 5.

### Error analysis
- **Barang yang paling sering terlewat** (dari 80 rekaman uji):
  - M0: telur (5), tisu (3), wortel (3).
  - M1 tanpa fine-tune: wortel (4), apel (3), bawang merah (2), sawi (2).
  - M1 fine-tune: tahu, jahe, cabai, apel, air mineral, mie instan (masing-masing 1).
  - M2 fine-tune: tepung beras, mie instan, teh celup, brokoli (masing-masing 1).
- **Kata menempel atau terpecah** (M0): misalnya "belitelur", "perluti su", dan "sabuncukipirin". NLU teks
  tidak bisa mencocokkannya, sehingga recall M0 rendah.
- **Intent salah** (M0 dan M1 tanpa fine-tune): di M0, "udah dapat" terbaca "udandapat", jadi perintah
  centang terbaca sebagai tambah. M1 tanpa fine-tune mendengarnya sebagai "mudah dapat", dan pada kalimat yang
  sama nama barangnya juga meleset ("kangkung" menjadi `k a m p u ŋ`). Setelah fine-tune, kesalahan intent
  hampir hilang (intent M1 naik dari 85,0% ke 98,8%).
- **Batas kata hilang di keluaran fonem** (M1 fine-tune): "bawang bombay, jahe" terbaca
  `b a w a ŋ | p o b a j a h e`. Kata jahe menyatu dengan kata sebelumnya sehingga tidak terdeteksi.
- **Kata sambung yang mirip barang**: "perlu tisu air mineral" terbaca
  `b ə l u | t i s u | a ʔ i r | m ə r a l`, sehingga air mineral hilang di M1.
- **M3 hampir gagal total**: deteksi kata kunci per jendela menghasilkan banyak positif palsu (presisi 0,210),
  dan hanya 2 dari 80 kalimat yang benar. Dugaan penyebabnya: data latih sangat sedikit (sekitar 48 kalimat ×
  3 pembicara per putaran), model dilatih dari nol, dan label batas kata dari penjajaran paksa CTC kurang
  presisi.
- **Kalimat yang sulit untuk semua model**: 3 dari 80 kalimat salah di semua model, dan hanya 2 kalimat
  yang benar di semua model (karena M3 hampir selalu salah). Ada 6 kalimat yang hanya berhasil dikenali M2.

---

## 6. User Testing

> Data user testing belum ada di repo. Bagian yang bergantung pada data itu ditandai **[ISI]** dan
> dibiarkan kosong.

### Target users
Orang yang biasa menyusun daftar belanja rumah tangga dalam bahasa Indonesia dan sudah terbiasa memakai ponsel.

### Number of users
**[ISI: jumlah peserta]**. Peserta bukan spk01–spk05, sehingga suaranya benar-benar baru bagi model.

### User characteristics relevant to the application
**[ISI per peserta]**: usia, jenis kelamin, daerah asal atau aksen, seberapa sering berbelanja, pengalaman
memakai asisten suara, perangkat dan browser yang dipakai, serta tempat pengujian (dapur, kamar,
supermarket).

### Testing scenario
Peserta menyusun daftar belanja untuk satu menu (**[ISI: menu yang dipakai]**) dengan suara saja. Setelah
itu mereka berpura-pura berbelanja dengan mencentang barang yang "sudah diambil" dan membatalkan satu barang.

### Tasks
Tugas yang dikerjakan peserta:
1. Membuka aplikasi dan menunggu model termuat (unduhan pertama).
2. Menambahkan paling sedikit 6 barang dalam 2–3 ucapan (misalnya "Tolong catat wortel, kentang, dan kol").
3. Mencentang 3 barang ("Wortel sudah diambil").
4. Menghapus 1 barang ("Nggak jadi beli kol").
5. Membetulkan satu kesalahan pengenalan dengan cara apa saja yang tersedia (mengulang ucapan atau
   menyentuh layar).
6. Mengubah satu pengaturan (jeda diam atau sensitivitas) bila peserta merasa butuh.

### Testing procedure
1. Fasilitator menjelaskan tujuan pengujian dan meminta persetujuan peserta. Peserta diberi tahu bahwa
   tidak ada audio yang direkam atau dikirim ke server.
2. Fasilitator memperlihatkan demo singkat sekitar 1 menit dengan beberapa contoh kalimat.
3. Peserta mengerjakan tugas 1–6 sendiri, sementara fasilitator mencatat.
4. Untuk setiap perintah dicatat percobaan ke berapa yang berhasil, jenis kesalahannya, dan latensi dari
   tab Riwayat.
5. Peserta mengisi kuesioner, lalu diwawancarai sebentar (5–10 menit).

Waktu dan tempat pengujian: **[ISI]**.

### Questionnaire/interview method
- **SUS (System Usability Scale)**: 10 butir dengan skala 1–5, menghasilkan skor 0–100.
- **Butir tambahan skala 1–5**: "Aplikasi mengenali barang yang saya ucapkan", "Respons terasa cepat", dan
  "Saya lebih memilih suara daripada mengetik untuk daftar belanja".
- **Pertanyaan wawancara**: bagian yang paling membantu, bagian yang paling mengganggu, kapan peserta mau
  memakainya, dan barang atau ucapan apa yang tidak dikenali.

### User feedback
**[ISI: kutipan atau ringkasan masukan per peserta]**

### User evaluation results
| Metrik | Hasil |
|---|---|
| Tingkat keberhasilan tugas | **[ISI]** |
| Perintah berhasil pada percobaan pertama | **[ISI]** |
| Latensi median di perangkat peserta | **[ISI]** ms |
| Rata-rata skor SUS | **[ISI]** |
| Rata-rata butir tambahan | **[ISI]** |

---

## 7. Discussion

> Bab ini menggabungkan hasil teknis dengan hasil user testing. Poin yang bergantung pada user testing
> ditandai **[ISI]**.

### System strengths
- Akurat untuk domain tertutup ini: item F1 0,966, intent 98,8%, dan 86,2% kalimat benar seluruhnya,
  padahal pembicara dan kalimatnya baru bagi model.
- Latensinya kecil (56 ms p50) dan mendukung streaming, sehingga respons muncul begitu pengguna
  berhenti bicara.
- Berjalan lokal di browser. Audio tidak keluar dari perangkat, tidak ada biaya server, dan aplikasi bisa
  dipakai offline setelah model tersimpan di cache.
- NLU fonem cukup toleran terhadap variasi pelafalan dan nama informal seperti "cabe", "migor", atau
  "udah dapet".

### System weaknesses
- Hanya mengenal 50 barang dan 3 intent yang sudah ditentukan.
- Unduhan pertamanya sekitar 127 MB.
- Deteksi ucapan berbasis energi mudah terganggu oleh derau latar.

### Recognition errors
Kesalahan M1 yang masih tersisa kebanyakan berupa barang yang terlewat (recall 0,939). Barang palsu jarang
muncul (presisi 0,994). Penyebab utamanya batas kata yang hilang dan kata yang menyatu dengan kata di
sebelahnya, seperti contoh "bawang bombay, jahe" di bab 5. Kesalahan intent hampir tidak ada lagi setelah
fine-tune. Kesalahan yang dilaporkan peserta: **[ISI]**.

### Latency
Total waktu tunggu di aplikasi kurang lebih jeda diam (700 ms) ditambah dekode akhir dan NLU. Bagian
terbesarnya justru jeda diam, bukan modelnya. Jeda diam yang lebih pendek membuat respons lebih cepat,
tetapi pengguna yang berhenti sebentar di tengah daftar panjang bisa terpotong. Persepsi kecepatan menurut
peserta: **[ISI]**.

### Usability
**[ISI: hasil SUS dan observasi]**. Hal yang diamati selama pengujian: apakah peserta tahu kapan aplikasi
sedang mendengar (**[ISI]**), apakah fonem parsial membantu atau malah membingungkan (**[ISI]**), dan
seberapa gampang peserta membetulkan kesalahan (**[ISI]**).

### User satisfaction
**[ISI]**

### Problems identified by users
**[ISI]**. Dari batasan teknisnya, masalah yang kemungkinan muncul adalah barang di luar 50 item tidak
dikenali, jumlah barang tidak terbaca dari suara, dan unduhan model pertama yang lama.

### Limitations
- Data uji hanya 80 rekaman dari 5 pembicara, jadi selisih kecil antarmodel (misalnya M1 dan M2) belum
  bisa dipastikan secara statistik.
- Pola kalimat dan daftar barang di data latih sama dengan data uji. Hasilnya hanya berlaku untuk domain
  tertutup ini.
- Latensi M2 diukur di mesin yang berbeda dengan model lain.
- Latensi evaluasi belum mencakup deteksi akhir ucapan dan NLU (kecuali M3).
- NLU dirancang setelah melihat kesalahan pada data yang sama, sehingga hasil M0 dan M1 agak optimistis.
- Belum ada pengujian formal di tempat bising, di perangkat target (ponsel), atau dengan barang di luar 50 item.

### Potential improvements
- Menambah pembicara dan merekam di tempat bising (dapur, pasar) untuk fine-tune berikutnya.
- Mengganti deteksi energi dengan VAD berbasis model, misalnya Silero VAD yang juga tersedia di sherpa-onnx.
- Kaskade M1 → M2: hasil M1 ditampilkan lebih dulu, lalu dikoreksi oleh model yang lebih akurat kalau
  tersedia (analisisnya ada di `gabung_model.py`).
- Leksikon yang bisa ditambah sendiri oleh pengguna, dengan pola fonem dibuat langsung di browser.
- Mengambil jumlah dan satuan dari ucapan ("dua ikat", "satu kilo").
- Memperkecil model (pruning atau distilasi) supaya unduhan pertama lebih ringan dan bisa jalan di ponsel
  kelas bawah.

---

## 8. Conclusion

### Main findings
Model streaming berbasis fonem yang di-fine-tune dengan data sedikit (sekitar 144 rekaman latih per
putaran, dari 3 pembicara × 48 kalimat) bisa mendekati akurasi model wav2vec2 yang jauh lebih besar
(item F1 0,966 dibanding 0,986), dengan latensi sekitar 31 kali lebih rendah (56 ms dibanding 1745 ms).
Pengaruh terbesar datang dari fine-tune: item F1 M1 naik dari 0,872 ke 0,966, dan kalimat benar naik dari
47,5% ke 86,2%. Whisper tiny tanpa pelatihan dan BC-ResNet yang dilatih dari nol tidak cukup akurat untuk
aplikasi ini.

### Achievement of project objectives
1. Dataset 400 rekaman (80 kalimat × 5 pembicara): **tercapai**.
2. Perbandingan empat model pada 80 rekaman uji dengan pembicara dan kalimat baru: **tercapai**.
3. Pemilihan model untuk inferensi lokal (M1 fine-tune int8): **tercapai**.
4. Aplikasi web dengan inferensi di browser: **tercapai**, dan NLU JavaScript memberi hasil yang sama
   dengan Python (400/400).
5. Validasi dengan pengguna: **[ISI setelah user testing]**.

### System performance
M1 fine-tune int8: item F1 0,966 (presisi 0,994, recall 0,939), intent 98,8%, kalimat benar 86,2%, PER
sekitar 4,4%, latensi p50/p95 56/73 ms di laptop.

### User testing findings
**[ISI]**

### Main limitations
Domainnya tertutup (50 barang), data ujinya kecil (5 pembicara), belum diuji di tempat bising maupun di
ponsel, unduhan model pertama sekitar 127 MB, dan deteksi ucapannya masih berbasis energi.

### Future improvements
Menambah data bising dan pembicara baru, memakai VAD berbasis model, membuat leksikon yang bisa diperluas
pengguna, mengambil jumlah barang dari ucapan, mencoba kaskade M1→M2, dan memperkecil model untuk
perangkat seluler.
