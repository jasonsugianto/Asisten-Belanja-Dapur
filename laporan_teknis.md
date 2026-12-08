# Laporan Teknis: TrolleyTalk, Asisten Daftar Belanja Dapur Berbasis Suara

> Bagian bertanda **[ISI]** belum memiliki data di repo dan harus dilengkapi penulis, terutama
> spesifikasi laptop (bagian 4) dan seluruh hasil user testing (bagian 6). Semua angka lain diambil
> dari berkas di `hasil/`, `dokumentasi_hasil.md`, dan kode sumber.

---

## 1. Introduction

### Background
Daftar belanja dapur biasanya ditulis di kertas atau aplikasi catatan. Saat memasak atau berbelanja,
tangan pengguna sering basah, kotor, atau sedang memegang troli dan barang, sehingga mengetik di
ponsel tidak praktis. Input suara bisa menggantikan ketikan, tetapi layanan pengenal suara umum
(cloud) membutuhkan internet, mengirim audio ke server pihak ketiga, dan sering salah mengenali nama
barang lokal seperti "santan", "kangkung", atau "kecap manis".

### Real-world problem
Pengguna perlu mencatat, mencentang, dan menghapus barang belanja tanpa menyentuh layar, dengan
bahasa sehari-hari campuran baku dan informal ("tambahin", "udah dapat", "nggak jadi").

### Target user
Orang yang mengatur belanja rumah tangga dalam bahasa Indonesia: ibu/bapak rumah tangga, anak kos,
dan siapa saja yang menyusun daftar belanja sambil memasak atau mengecek isi kulkas, lalu memakai
daftar itu di pasar atau supermarket.

### User problem
- Tangan tidak bebas saat memasak atau mendorong troli.
- Mengetik nama barang satu per satu lambat.
- Asisten suara umum tidak memahami perintah daftar belanja (tambah/centang/hapus) dan butuh internet.

### Problem statement
Bagaimana membangun pengenal perintah suara bahasa Indonesia untuk daftar belanja yang (1) akurat
mengenali intent dan nama barang, (2) cukup cepat untuk terasa *real-time*, dan (3) berjalan lokal di
perangkat pengguna tanpa server ASR?

### Project objectives
1. Membuat dataset perintah belanja: 80 kalimat × 5 pembicara.
2. Membandingkan empat pendekatan ASR (M0–M3) pada data uji yang sama dengan pembicara **dan**
   kalimat yang belum pernah dilihat saat pelatihan.
3. Memilih model dengan keseimbangan akurasi dan latensi terbaik untuk inferensi lokal.
4. Membangun aplikasi web yang menjalankan model terpilih langsung di browser.

### Project scope
- Bahasa Indonesia, domain tertutup: **50 barang dapur** dan **3 intent** (`tambah`, `centang`, `hapus`).
- Satu ucapan dapat berisi beberapa barang (rata-rata 2,25 barang per kalimat).
- Jumlah/satuan ("dua liter") tidak diekstrak dari suara; bisa diisi manual di aplikasi.
- Tidak mencakup barang di luar 50 item, percakapan bebas, atau pengujian formal di lingkungan bising.

---

## 2. Speech Recognition Fundamentals

### Speech Recognition concepts
*Automatic Speech Recognition* (ASR) memetakan sinyal audio menjadi urutan simbol: kata, karakter,
atau fonem. Proyek ini memakai tiga jenis keluaran:
- **Teks kata/karakter** (M0 Whisper, M2 wav2vec2).
- **Fonem IPA** (M1 Zipformer), misalnya `t ə l u r` untuk "telur".
- **Kata kunci tertutup** (M3 BC-ResNet), berupa probabilitas 52 kelas (50 barang + hapus + centang).

Karena tujuannya perintah, keluaran ASR masih harus diterjemahkan oleh tahap **NLU** (*Natural
Language Understanding*) menjadi intent dan daftar barang.

### Speech processing
- **Resampling** ke 16 kHz mono. Rekaman asli 48 kHz (320 berkas) dan 44,1 kHz (80 berkas).
- **Fitur akustik**: fbank/log-mel 80 dimensi (M1), log-mel 40 dimensi dengan STFT 512, hop 10 ms (M3).
  M2 dan M0 memakai ekstraktor fiturnya sendiri (CNN gelombang mentah pada wav2vec2, log-mel pada Whisper).
- **Normalisasi** amplitudo per rekaman (M2) atau per jendela (M3).
- **Augmentasi** saat pelatihan: perubahan kecepatan 0,9–1,1× dan derau Gaussian pada SNR 15–35 dB
  (M1, M2); M3 juga memakai jendela berisi derau saja pada SNR 5–30 dB.

### Speech Recognition pipeline
```
mikrofon → 16 kHz mono → fitur akustik → model akustik → dekoder → teks/fonem → NLU → (intent, barang) → daftar belanja
```

### Selected model
**M1: Zipformer streaming transducer berbasis fonem**, checkpoint bookbot
`pruned-transducer-stateless7-streaming-id` yang di-fine-tune dengan data proyek, lalu diekspor ke ONNX int8.
Alasan pemilihan: akurasinya mendekati model terbaik (item F1 0,966 vs 0,986 untuk M2), tetapi
latensinya sekitar 57× lebih kecil (31 ms vs 1761 ms p50). Selain itu, M1 mendukung *streaming* dan
cukup kecil untuk dijalankan di browser (berkas model WASM ±127 MB).

### Model architecture
- **Encoder Zipformer**: Transformer bertingkat dengan laju frame berbeda per tingkat
  (downsampling/upsampling), dijalankan per *chunk* dengan cache sehingga bisa streaming.
- **Prediction network (decoder)**: jaringan kecil yang menerima token sebelumnya (stateless, konteks pendek).
- **Joiner**: menggabungkan keluaran encoder dan decoder menjadi distribusi token berikutnya.
- **Loss**: *pruned RNN-T* (resep icefall `pruned_transducer_stateless7_streaming`).
- **Kosakata**: fonem IPA Indonesia ditambah pembatas kata `|`.

Model pembanding:
- **M0 Whisper tiny**: encoder-decoder Transformer multibahasa (faster-whisper, int8, CPU), tanpa pelatihan.
- **M2 wav2vec2 XLS-R large** (`indonesian-nlp/wav2vec2-large-xlsr-indonesian`): 24 lapisan
  Transformer di atas CNN gelombang, kepala CTC karakter. Di-fine-tune dengan feature encoder dibekukan.
- **M3 BC-ResNet**: CNN *broadcasted residual* (konvolusi frekuensi 3×1 + konvolusi waktu 1×3
  berdilatasi). Versi sederhana tanpa SubSpectralNorm, dilatih dari nol sebagai klasifikasi multi-label
  pada jendela 1,2 detik.

### Local inference
- **Laptop**: sherpa-onnx (onnxruntime) dengan model int8, 2 thread, chunk 100 ms, *greedy search*.
- **Browser**: sherpa-onnx dikompilasi ke WebAssembly (emscripten). Model diunduh sekali dari Hugging Face
  lalu disimpan di Cache Storage. Setelah itu semua pemrosesan audio berlangsung di perangkat pengguna;
  tidak ada audio yang dikirim ke server.

### Relevant algorithms
- **RNN-T (transducer)** dan *greedy search* untuk dekode streaming M1.
- **CTC** (*Connectionist Temporal Classification*) untuk M2, dan **penjajaran paksa CTC (Viterbi)** untuk
  mencari batas waktu tiap kata sebagai label M3 (`potong_kata.py`).
- **Edit distance (Levenshtein)** untuk WER/CER/PER dan untuk NLU.
- **Pencocokan aproksimatif lokal pada fonem** (`nlu_phoneme.py`): setiap nama barang dan kata perintah
  diubah ke fonem dengan g2p, lalu dicari substring keluaran ASR yang cocok dengan batas kesalahan
  `floor(0,22 × panjang pola)`. Pasangan fonem yang sering tertukar (k↔ʔ, h↔ʔ, e↔ə, p↔b, t↔d, k↔ɡ, tʃ↔dʒ)
  diberi biaya 0,3, bukan 1. Kecocokan terbaik yang tidak tumpang tindih kemudian dipilih.
- **NLU teks** (`nlu.py`) untuk M0/M2: pencocokan frasa terpanjang terhadap leksikon + alias
  ("cabe", "migor", "indomie"), pencocokan fuzzy (SequenceMatcher ≥ 0,85) untuk sisa token, dan
  deteksi intent dengan kata kunci (`batal`, `nggak jadi` → hapus; `sudah`, `udah dapat` → centang;
  selain itu tambah).
- **Deteksi awal/akhir ucapan berbasis energi** di aplikasi web (lihat bagian 3).

### Model limitations
- Keluaran fonem tidak bisa langsung dibaca sebagai teks dan bergantung pada NLU fonem; WER tidak
  bisa dihitung langsung, hanya PER terhadap fonem hasil g2p.
- Hanya mengenali 50 barang di leksikon; barang baru perlu ditambahkan ke `nlu.py` lalu pola diekspor ulang.
- Fine-tune dengan 5 pembicara, sehingga generalisasi ke aksen, usia, dan mikrofon lain belum terbukti.
- Model WASM ±127 MB memberatkan unduhan pertama dan bisa gagal dimuat di ponsel dengan memori kecil.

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
Vercel hanya menyajikan berkas statis. Tidak ada server ASR maupun backend.

### Data flow
1. Mikrofon (`getUserMedia`, mono, echo cancellation, noise suppression, auto gain).
2. AudioWorklet (`pcm-worklet.js`) mengirim potongan PCM ke thread utama.
3. `voice.js` menurunkan sampel ke 16 kHz dan mendeteksi awal/akhir ucapan.
4. `asr.js` mengumpankan audio ke recognizer sherpa-onnx dan mengambil fonem sementara maupun final.
5. `nlu.js` mengubah fonem menjadi intent dan barang dengan pola dari `nlu_patterns.json`.
6. `store.js` memperbarui daftar dan riwayat di `localStorage`, lalu `main.js` memperbarui tampilan.

### Audio streaming
Audio dibagi per 100 ms. Ucapan dianggap dimulai setelah 2 potongan berturut-turut (200 ms) berenergi
di atas perkiraan derau latar + margin (14/10/6 dB untuk sensitivitas rendah/sedang/tinggi). Tiga
potongan sebelum titik mulai (*pre-roll*, 300 ms) ikut diumpankan agar awal kata tidak terpotong.
Ucapan diakhiri setelah diam selama **jeda diam** (bawaan 700 ms, bisa diatur) atau setelah 10 detik.

### Preprocessing
- **Dataset**: `perbaiki_format.py` memperbaiki berkas `.wav` yang formatnya palsu, `validasi.py`
  mencocokkan rekaman dengan naskah, dan `konversi.py` (ffmpeg) mengubah ke 16 kHz mono.
- **Aplikasi**: penurunan sampel memakai rata-rata kotak dari sample rate perangkat ke 16 kHz. Perkiraan
  derau latar cepat turun dan lambat naik, sehingga ambang bicara menyesuaikan ruangan.
- **Fitur**: fbank 80 dimensi dihitung di dalam sherpa-onnx.

### Local ASR model
M1 fine-tune putaran (fold) 2, dipilih karena loss validasinya terendah (0,146). Encoder, decoder, dan
joiner versi int8 beserta `tokens.txt` dikemas dalam `sherpa-onnx-wasm-main-asr.data`.

### Inference pipeline
```
chunk 100 ms → acceptWaveform → decode (selama isReady) → fonem parsial
akhir ucapan → padding 0,4 dtk senyap → inputFinished → decode akhir → fonem final → NLU → aksi
```
Langkah akhir di browser sama dengan `run_m1_zipformer.py`, sehingga hasil di web dan di evaluasi laptop sebanding.

### Real-time transcription
Selama pengguna bicara, fonem parsial ditampilkan (opsi "tampilkan fonem" di Pengaturan). Setelah
ucapan berakhir, hasil final langsung diterapkan ke daftar. Latensi yang ditampilkan dihitung sejak
potongan audio terakhir tiba sampai daftar diperbarui (dekode akhir + NLU). Jeda diam tidak termasuk.

### Application interface
Aplikasi web TrolleyTalk (`web/src/main.js`) terdiri dari:
- **Beranda**: tombol mikrofon, indikator level suara, fonem parsial, dan notifikasi hasil perintah.
- **Daftar**: barang belanja per kategori dengan ikon (`catalog.js`), status tercentang, dan detail barang
  (jumlah diisi manual).
- **Riwayat**: perintah yang dikenali beserta latensinya.
- **Pengaturan**: jeda diam, sensitivitas mikrofon, tampilan fonem, URL model, dan hapus cache model.

---

## 4. Implementation

### Development environment
- Pelatihan M1 dan M2: Google Colab dengan GPU (T4 untuk M1; lima putaran fine-tune M1 butuh sekitar 1–1,5 jam).
- Evaluasi dan pengukuran latensi M0, M1, M3: laptop. M2 diukur di CPU Colab.
- Aplikasi web: Node.js + Vite (dev server lokal), deploy ke Vercel.

### Hardware
- Laptop evaluasi: **[ISI: CPU, RAM, sistem operasi]**
- Colab: GPU NVIDIA T4 (pelatihan); CPU Colab (latensi M2).
- Perangkat uji web: **[ISI: model ponsel/laptop dan browser yang dipakai saat user testing]**
- Mikrofon perekaman dataset: **[ISI bila diketahui]**

### Software
Python 3.10+, ffmpeg, Node.js, browser modern dengan WebAssembly SIMD dan AudioWorklet, serta emscripten (build WASM di Colab).

### Frameworks/libraries
| Bagian | Pustaka |
|---|---|
| Audio & data | numpy, soundfile, ffmpeg |
| M0 | faster-whisper (CTranslate2, int8) |
| M1 latih | PyTorch, k2, icefall, lhotse, g2p_id_py |
| M1 inferensi | sherpa-onnx, onnx, onnxruntime |
| M2 | PyTorch, transformers (Wav2Vec2ForCTC) |
| M3 | PyTorch (implementasi BC-ResNet sendiri) |
| Model hub | huggingface_hub |
| Web | Vite 7, JavaScript murni (tanpa framework), sherpa-onnx WASM |

### Model
| Model | Basis | Pelatihan | Pengaturan utama |
|---|---|---|---|
| M0 | Whisper tiny | tidak dilatih | int8, CPU 4 thread, `initial_prompt` berisi daftar barang |
| M1 | bookbot Zipformer streaming ID (fonem) | fine-tune 5 putaran | 30 epoch, batch 8, ScaledAdam lr 0,004, fp16, epoch terbaik menurut loss val; ekspor ONNX int8 |
| M2 | wav2vec2 XLS-R large Indonesia | fine-tune 5 putaran | 20 epoch, batch 8, lr 3e-5, feature encoder dibekukan, epoch terbaik menurut CER val |
| M3 | BC-ResNet τ=2 | dari nol, 5 putaran | 40 epoch × 2048 contoh, batch 64, lr 2e-3, pos-weight 4, 52 keluaran sigmoid |

### Application implementation
| Berkas | Fungsi |
|---|---|
| `web/src/voice.js` | Mikrofon, penurunan ke 16 kHz, deteksi ucapan berbasis energi, streaming ke model |
| `web/src/asr.js` | Unduh dan cache model (Cache Storage), memuat sherpa-onnx WASM, membuat recognizer |
| `web/src/nlu.js` | Port JavaScript dari `nlu_phoneme.parse_phonemes` |
| `web/src/store.js` | Daftar, riwayat, pengaturan di `localStorage` |
| `web/src/catalog.js` | 50 barang, kategori, ikon |
| `web/scripts/cek_nlu.mjs` | Membandingkan NLU JavaScript dengan NLU Python pada 400 rekaman |

NLU JavaScript diverifikasi dengan `npm run cek-nlu`, yang menghasilkan 400 sama dan 0 beda terhadap
hasil Python. Dengan begitu, akurasi evaluasi berlaku juga untuk aplikasi.

### Technical decisions
1. **Fonem, bukan teks (M1)**: model ASR Indonesia berbasis fonem yang ringan dan streaming sudah
   tersedia. NLU fonem toleran terhadap salah ejaan yang biasa terjadi pada keluaran teks (contoh M0:
   "teregu" untuk "terigu").
2. **Fine-tune, bukan zero-shot**: fine-tune menaikkan item F1 M1 dari 0,808 ke 0,966 dengan latensi tetap.
3. **Pembagian uji ketat**: semua pembicara membaca naskah yang sama, sehingga memisahkan pembicara saja
   tidak cukup. Set uji di `splits.json` berisi pembicara baru **dan** kalimat baru.
4. **int8**: memperkecil model dan mempercepat CPU/WASM tanpa penurunan akurasi yang terlihat pada M1.
5. **Inferensi di browser**: tidak ada biaya server, audio tidak keluar dari perangkat, dan aplikasi
   tetap bisa dipakai offline setelah model tersimpan di cache.
6. **Model .data di Hugging Face**: ukurannya melebihi batas 100 MB per berkas GitHub, jadi tidak bisa disimpan di repo.
7. **M2 tidak dipilih** walau paling akurat, karena latensi 1,7–3,1 detik dan ukuran model terlalu besar untuk browser.

---

## 5. Technical Experiment

### Dataset/audio samples
| Atribut | Nilai |
|---|---|
| Naskah | 80 kalimat: 40 `tambah`, 30 `centang`, 10 `hapus` |
| Barang | 50 barang dapur, rata-rata 2,25 barang per kalimat |
| Pembicara | 5 (spk01–spk05) |
| Rekaman | 400 (80 × 5), total ±22,7 menit (1364 detik) |
| Durasi per rekaman | 1,51–7,68 detik, rata-rata 3,41 detik |
| Format | asli 48/44,1 kHz → 16 kHz mono |

Contoh kalimat: "Beli telur sama ikan.", "Kangkung dua ikat udah dapat.", "Batal air mineral sama jus jeruk."

### Experimental design
Validasi silang 5 putaran (`splits.py`). Ke-80 kalimat dibagi menjadi 5 kelompok berisi 16 kalimat
yang seimbang per jenis perintah. Pada putaran *i*:
- **uji** = pembicara *i* × kelompok *i* (16 rekaman),
- **validasi** = pembicara *i+1* × kelompok *i+1*,
- **latih** = 3 pembicara lain × 3 kelompok lain.

Gabungan kelima putaran menghasilkan **80 rekaman uji**, masing-masing pasangan pembicara–kalimat yang
tidak pernah dilihat model saat pelatihan. Semua model, termasuk yang tidak dilatih, dibandingkan pada
80 rekaman yang sama.

### Baseline
- **M0 Whisper tiny** tanpa pelatihan: baseline ASR umum.
- **M1 tanpa fine-tune**: baseline untuk mengukur manfaat fine-tune pada model terpilih.
- **M2 zero-shot**: baseline untuk mengukur manfaat fine-tune pada M2.

### Experimental conditions
- Rekaman bersih (ruangan dalam), tanpa derau tambahan saat uji.
- Inferensi per rekaman. M1 disimulasikan streaming dengan chunk 100 ms.
- Latensi M0, M1, dan M3 diukur di laptop; M2 di CPU Colab (batch 1).
- NLU M0 dan M1 memakai pengaturan bawaan (`_nlu2` untuk M0). Varian `kw30` tidak dipakai sebagai
  pembanding utama karena disetel memakai sebagian rekaman uji.

### Evaluation metrics
- **Item precision / recall / F1**: kecocokan himpunan barang yang dikenali dengan barang di naskah.
- **Akurasi intent**: intent yang dikenali sama dengan jenis kalimat.
- **Kalimat benar**: intent **dan** seluruh barang benar. Ini metrik paling ketat dan paling dekat dengan pengalaman pengguna.
- **WER/CER** (M0, M2): edit distance kata/karakter setelah normalisasi (huruf kecil, tanpa tanda baca;
  CER dihitung tanpa spasi).
- **PER** (M1): edit distance fonem terhadap fonem g2p dari naskah (perkiraan, karena referensinya
  berasal dari g2p, bukan transkripsi fonetik manual).
- **Latensi p50/p95/maks** (ms): untuk model streaming dihitung sejak potongan audio terakhir diterima;
  untuk M0/M2 berupa waktu memproses seluruh kalimat.

### Results
| Model | Item F1 | Presisi | Recall | Intent | Kalimat benar |
|---|---|---|---|---|---|
| M0 Whisper tiny (tanpa prompt) | 0,707 | 0,990 | 0,550 | 70,0% | 18,8% |
| M0 Whisper tiny (+prompt) | 0,855 | 0,934 | 0,789 | 73,8% | 45,0% |
| M1 tanpa fine-tune (int8) | 0,808 | 0,955 | 0,700 | 72,5% | 37,5% |
| **M1 fine-tune (int8), dipakai di web** | **0,966** | **0,994** | **0,939** | **98,8%** | **86,2%** |
| M2 zero-shot | 0,915 | 0,969 | 0,867 | 93,8% | 73,8% |
| M2 fine-tune | 0,986 | 0,994 | 0,978 | 98,8% | 93,8% |
| M3 BC-ResNet | 0,241 | 0,194 | 0,317 | 47,5% | 0,0% |

Kalimat benar per jenis perintah:

| Model | tambah (40) | centang (30) | hapus (10) |
|---|---|---|---|
| M0 (+prompt) | 22 | 13 | 1 |
| M1 tanpa fine-tune | 15 | 15 | 0 |
| M1 fine-tune | 34 | 26 | 9 |
| M2 fine-tune | 37 | 29 | 9 |
| M3 | 0 | 0 | 0 |

### WER/CER
| Model | WER | CER | PER |
|---|---|---|---|
| M0 Whisper tiny (tanpa prompt) | 57,2% | 18,8% | – |
| M0 Whisper tiny (+prompt) | 36,0% | 22,0% | – |
| M1 tanpa fine-tune | – | – | 14,0% |
| M1 fine-tune | – | – | 4,6% |
| M2 zero-shot | 25,8% | 5,8% | – |
| M2 fine-tune | 11,7% | 2,5% | – |
| M3 | – | – | – (bukan transkripsi) |

Prompt menurunkan WER M0 dari 57,2% ke 36,0%, tetapi CER naik dari 18,8% ke 22,0%. Penyebabnya
halusinasi pengulangan: pada satu rekaman Whisper menghasilkan "jujjjj…" ratusan karakter, sehingga CER
melonjak walaupun kata lain lebih tepat. Fine-tune menurunkan PER M1 dari 14,0% ke 4,6% dan WER M2 dari
25,8% ke 11,7%.

### Latency/responsiveness
| Model | p50 (ms) | p95 (ms) | maks (ms) | Mesin |
|---|---|---|---|---|
| M0 Whisper tiny (+prompt) | 356 | 388 | 925 | laptop |
| M1 tanpa fine-tune (int8) | 30 | 35 | 37 | laptop, 2 thread |
| M1 fine-tune (int8) | 31 | 38 | 41 | laptop, 2 thread |
| M2 fine-tune | 1761 | 3113 | 3596 | CPU Colab |
| M3 BC-ResNet | 9 | 12 | 19 | laptop |

M1 merespons dalam ±31 ms setelah pengguna berhenti bicara, jauh di bawah ambang ±100–200 ms yang
umumnya dirasakan instan. Di aplikasi, pengguna juga menunggu jeda diam 700 ms sebelum ucapan diakhiri,
dan WASM satu thread lebih lambat daripada onnxruntime native. Latensi di browser: **[ISI: median dari
tab Riwayat pada perangkat uji]**.

### Error analysis
- **Barang yang paling sering terlewat** (80 rekaman uji):
  - M0: telur (5), tisu (3), wortel (3).
  - M1 tanpa fine-tune: wortel (4), minyak goreng (3), jus jeruk (3), teh celup (3).
  - M1 fine-tune: tahu, jahe, cabai, apel, air mineral, mie instan (masing-masing 1).
  - M2 fine-tune: tepung beras, mie instan, teh celup, brokoli (masing-masing 1).
- **Kata menempel/terpecah** (M0): "belitelur", "perluti su", "sabuncukipirin". NLU teks gagal
  mencocokkan, sehingga recall M0 rendah.
- **Intent salah** (M0, M1 tanpa fine-tune): "udah dapat" terdengar "udandapat" atau "mudah dapat",
  sehingga perintah centang terbaca sebagai tambah atau tidak dikenali. Fine-tune memperbaiki kasus ini
  (intent M1 72,5% → 98,8%).
- **Batas kata hilang pada fonem** (M1 fine-tune): "bawang bombay, jahe" terbaca `b a w a ŋ | p o b a j a h e`.
  Jahe melebur ke kata sebelumnya, sehingga barang itu terlewat.
- **Kata sambung mirip barang**: "perlu tisu air mineral" terbaca `b ə l u | t i s u | k a i r | m ə r a l`,
  sehingga air mineral hilang pada M1.
- **M3 gagal total**: deteksi kata kunci per jendela menghasilkan banyak positif palsu (presisi 0,194)
  dan tidak satu kalimat pun benar. Penyebab yang paling mungkin: data latih sangat kecil (±48 kalimat × 3
  pembicara per putaran), model dilatih dari nol, dan label batas kata dari penjajaran paksa CTC tidak presisi.
- **Kalimat sulit untuk semua model**: 3 dari 80 kalimat salah di semua model. Tidak ada kalimat yang benar
  di semua model, karena M3 tidak pernah benar. Ada 6 kalimat yang hanya benar di M2.

---

## 6. User Testing

> Repo belum berisi data user testing. Bagian ini berisi rancangan pengujian yang bisa dijalankan
> dengan aplikasi yang sudah ada. Ganti setiap **[ISI]** dengan data nyata. Jangan isi dengan angka perkiraan.

### Target users
Orang yang menyusun daftar belanja rumah tangga dalam bahasa Indonesia dan terbiasa memakai ponsel.

### Number of users
**[ISI: jumlah peserta, disarankan minimal 5]**. Peserta sebaiknya bukan spk01–spk05 agar suaranya
benar-benar baru bagi model.

### User characteristics relevant to the application
**[ISI per peserta]**: usia, jenis kelamin, daerah asal/aksen, seberapa sering berbelanja, pengalaman
memakai asisten suara, perangkat dan browser, serta lingkungan uji (dapur, kamar, supermarket).

### Testing scenario
Peserta menyiapkan daftar belanja untuk memasak satu menu (misalnya sayur sop dan teh manis) hanya dengan
suara, lalu mensimulasikan berbelanja dengan mencentang barang yang "sudah diambil" dan membatalkan satu barang.

### Tasks
1. Membuka aplikasi dan memuat model (unduhan pertama).
2. Menambahkan minimal 6 barang dalam 2–3 ucapan (contoh: "Tolong catat wortel, kentang, dan kol").
3. Mencentang 3 barang ("Wortel sudah diambil").
4. Menghapus 1 barang ("Nggak jadi beli kol").
5. Memperbaiki satu kesalahan pengenalan dengan cara apa pun yang tersedia (ucap ulang atau sentuh layar).
6. Mengubah satu pengaturan (jeda diam atau sensitivitas) bila merasa perlu.

### Testing procedure
1. Jelaskan tujuan dan minta persetujuan peserta. Tidak ada audio yang direkam atau dikirim ke server.
2. Beri demo singkat (±1 menit) dengan contoh kalimat.
3. Peserta mengerjakan tugas 1–6 tanpa bantuan; fasilitator mencatat.
4. Catat per perintah: berhasil pada percobaan ke berapa, jenis kesalahan, dan latensi dari tab Riwayat.
5. Peserta mengisi kuesioner, lalu wawancara singkat (5–10 menit).

### Questionnaire/interview method
- **SUS (System Usability Scale)**: 10 butir skala 1–5, skor 0–100.
- **Butir tambahan skala 1–5**: "Aplikasi mengenali barang yang saya ucapkan", "Respons terasa cepat",
  "Saya lebih memilih suara daripada mengetik untuk daftar belanja".
- **Pertanyaan wawancara**: bagian yang paling membantu, bagian yang paling mengganggu, situasi saat
  peserta mau memakainya, dan barang atau ucapan yang tidak dikenali.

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

> Bagian ini menggabungkan hasil teknis dengan user testing. Poin yang bergantung pada user testing
> ditandai **[ISI]** dan perlu disesuaikan setelah data tersedia.

### System strengths
- Akurasi tinggi pada domain tertutup: item F1 0,966, intent 98,8%, dan 86,2% kalimat benar seluruhnya
  pada pembicara dan kalimat baru.
- Latensi sangat rendah (31 ms p50) dengan streaming, sehingga respons terasa langsung setelah pengguna berhenti bicara.
- Berjalan lokal di browser: audio tidak keluar dari perangkat, tidak ada biaya server, dan aplikasi bisa
  dipakai offline setelah model tersimpan di cache.
- NLU fonem tahan terhadap variasi pelafalan dan alias informal ("cabe", "migor", "udah dapet").

### System weaknesses
- Hanya mengenali 50 barang dan 3 intent yang sudah ditentukan.
- Unduhan pertama ±127 MB.
- Deteksi ucapan berbasis energi mudah terganggu derau latar.

### Recognition errors
Kesalahan M1 yang tersisa terutama berupa barang yang terlewat (recall 0,939), jarang barang palsu
(presisi 0,994). Penyebab utamanya batas kata hilang dan kata yang melebur dengan kata di sebelahnya
(contoh "bawang bombay, jahe" di bagian 5). Kesalahan intent hampir hilang setelah fine-tune.
Kesalahan yang dilaporkan peserta: **[ISI]**.

### Latency
Waktu tunggu total di aplikasi kira-kira jeda diam (700 ms) + dekode akhir + NLU. Komponen terbesar
adalah jeda diam, bukan model. Menurunkan jeda diam mempercepat respons tetapi berisiko memotong
pengguna yang berhenti sejenak di tengah daftar panjang. Persepsi kecepatan oleh peserta: **[ISI]**.

### Usability
**[ISI: hasil SUS dan observasi]**. Hal yang perlu diamati: apakah peserta tahu kapan aplikasi mendengar,
apakah fonem parsial membantu atau membingungkan, dan seberapa mudah memperbaiki kesalahan.

### User satisfaction
**[ISI]**

### Problems identified by users
**[ISI]**. Masalah yang diperkirakan muncul dari batasan teknis: barang di luar 50 item tidak dikenali,
jumlah barang tidak dibaca dari suara, dan unduhan model pertama lama.

### Limitations
- Set uji hanya 80 rekaman dari 5 pembicara, sehingga selisih kecil antarmodel (misalnya M1 vs M2) tidak pasti secara statistik.
- Pola kalimat dan barang di data latih sama dengan data uji. Hasil berlaku untuk domain tertutup ini.
- Latensi M2 diukur di mesin yang berbeda dari model lain.
- Latensi evaluasi belum termasuk deteksi akhir ucapan dan NLU (kecuali M3).
- NLU dirancang setelah melihat kesalahan pada data yang sama, sehingga hasil M0 dan M1 sedikit optimistis.
- Belum ada pengujian formal pada derau, di perangkat target (ponsel), atau dengan barang di luar 50 item.

### Potential improvements
- Menambah pembicara dan rekaman di lingkungan bising (dapur, pasar) untuk fine-tune lanjutan.
- Mengganti deteksi energi dengan VAD berbasis model (misalnya Silero VAD, yang juga tersedia di sherpa-onnx).
- Kaskade M1 → M2: tampilkan hasil M1 lebih dulu, lalu koreksi dengan model akurat bila tersedia
  (analisis di `gabung_model.py`).
- Leksikon yang bisa ditambah pengguna, dengan pola fonem dibuat di browser.
- Ekstraksi jumlah/satuan ("dua ikat", "satu kilo").
- Memperkecil model (pruning/distilasi) agar unduhan pertama lebih ringan dan bisa berjalan di ponsel kelas bawah.

---

## 8. Conclusion

### Main findings
Model streaming berbasis fonem yang di-fine-tune dengan data kecil (±144 rekaman latih per putaran: 3 pembicara × 48 kalimat)
mencapai akurasi yang mendekati model besar wav2vec2 (item F1 0,966 vs 0,986), dengan latensi
±57× lebih rendah (31 ms vs 1761 ms). Fine-tune adalah faktor terbesar: item F1 M1 naik dari 0,808 ke
0,966, dan kalimat benar naik dari 37,5% ke 86,2%. Whisper tiny tanpa pelatihan dan BC-ResNet yang dilatih
dari nol tidak cukup akurat untuk aplikasi ini.

### Achievement of project objectives
1. Dataset 400 rekaman (80 kalimat × 5 pembicara): **tercapai**.
2. Perbandingan empat model pada 80 rekaman uji dengan pembicara dan kalimat baru: **tercapai**.
3. Pemilihan model untuk inferensi lokal (M1 fine-tune int8): **tercapai**.
4. Aplikasi web dengan inferensi di browser: **tercapai**; NLU JavaScript identik dengan Python (400/400).
5. Validasi dengan pengguna: **[ISI setelah user testing]**.

### System performance
M1 fine-tune int8: item F1 0,966 (presisi 0,994, recall 0,939), intent 98,8%, kalimat benar 86,2%,
PER ±4,6%, latensi p50/p95 31/38 ms di laptop.

### User testing findings
**[ISI]**

### Main limitations
Domain tertutup (50 barang), data uji kecil (5 pembicara), belum diuji pada derau dan di ponsel, unduhan
model pertama ±127 MB, serta deteksi ucapan berbasis energi.

### Future improvements
Menambah data bising dan pembicara baru, memakai VAD berbasis model, membuat leksikon yang dapat diperluas
pengguna, mengekstrak jumlah barang, mencoba kaskade M1→M2, dan memperkecil model untuk perangkat seluler.
