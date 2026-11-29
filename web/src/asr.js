// Memuat M1 (Zipformer streaming fine-tune, int8) yang di-build ke WebAssembly dengan sherpa-onnx.
// Berkas kecil (JS + .wasm) ada di public/sherpa/; berkas model besar (.data, ~127 MB) diunduh dari
// Hugging Face sekali lalu disimpan di Cache Storage browser.

export const VERSI_CACHE = 'trolleytalk-model-v1';

// tokens.txt model M1; dipakai hanya bila getResult() tidak mengembalikan daftar token
const TOKEN = ['ɡ', 'o', 'd', 'ʃ', 'v', 't', 'x', 'r', 'ʔ', 'b', 's', 'p', 'i', 'dʒ', '|', 'ə', 'z', 'f', 'n', 'm', 'ɲ',
  'tʃ', 'ŋ', 'k', 'j', 'l', 'h', 'w', 'a', 'u', 'e'].sort((a, b) => b.length - a.length);

function pecahTeks(teks) {
  const out = []; let i = 0;
  const t = teks.replace(/\s+/g, '');
  while (i < t.length) {
    const tok = TOKEN.find((x) => t.startsWith(x, i));
    if (tok) { out.push(tok); i += tok.length; } else i += 1;
  }
  return out;
}

function tokenDari(hasil) {
  if (hasil && Array.isArray(hasil.tokens)) {
    return hasil.tokens.map((t) => String(t).replace(/▁/g, '').trim()).filter(Boolean);
  }
  return pecahTeks(typeof hasil === 'string' ? hasil : hasil?.text || '');
}

function muatSkrip(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.async = false;
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Gagal memuat ${src}. Sudahkah berkas sherpa disalin ke web/public/sherpa/?`));
    document.head.appendChild(s);
  });
}

async function unduhModel(url, onProgress) {
  let cache = null;
  try {
    cache = await caches.open(VERSI_CACHE);
    const hit = await cache.match(url);
    if (hit) { onProgress({ tahap: 'cache' }); return await hit.arrayBuffer(); }
  } catch { cache = null; }                                     // Cache Storage tidak tersedia (mis. mode privat)

  const r = await fetch(url);
  if (!r.ok) throw new Error(`Model tidak bisa diunduh (HTTP ${r.status}). Periksa URL model di Pengaturan.`);
  const total = Number(r.headers.get('content-length')) || 0;
  const reader = r.body.getReader();
  const bagian = []; let dapat = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bagian.push(value); dapat += value.length;
    onProgress({ tahap: 'unduh', dapat, total });
  }
  const buf = new Uint8Array(dapat); let o = 0;
  for (const b of bagian) { buf.set(b, o); o += b.length; }
  bagian.length = 0;
  if (cache) { try { await cache.put(url, new Response(buf)); } catch { /* kuota penuh: lewati cache */ } }
  return buf.buffer;
}

export async function hapusCacheModel() {
  try { return await caches.delete(VERSI_CACHE); } catch { return false; }
}

class Pengenal {
  constructor(rec) { this.rec = rec; }
  streamBaru() { return this.rec.createStream(); }
  terima(stream, sampel) {
    stream.acceptWaveform(16000, sampel);
    while (this.rec.isReady(stream)) this.rec.decode(stream);
  }
  akhiri(stream) {                                              // sama dengan run_m1_zipformer.py: padding 0,4 dtk
    stream.acceptWaveform(16000, new Float32Array(6400));
    stream.inputFinished();
    while (this.rec.isReady(stream)) this.rec.decode(stream);
  }
  fonem(stream) { return tokenDari(this.rec.getResult(stream)); }
  bebaskan(stream) { try { stream.free?.(); } catch { /* abaikan */ } }
}

let janji = null;
export function muatPengenal(urlData, onProgress = () => {}) {
  if (!janji) janji = muat(urlData, onProgress).catch((e) => { janji = null; throw e; });
  return janji;
}

async function muat(urlData, onProgress) {
  if (!urlData) throw new Error('URL model belum diatur. Buka Pengaturan (ikon roda gigi).');
  const base = new URL('sherpa/', document.baseURI).href;
  let data = await unduhModel(urlData, onProgress);
  onProgress({ tahap: 'inisialisasi' });
  await muatSkrip(base + 'sherpa-onnx-asr.js');
  if (typeof window.createOnlineRecognizer !== 'function') {
    throw new Error('sherpa-onnx-asr.js tidak berisi createOnlineRecognizer. Pakai berkas dari build yang sama dengan model.');
  }
  const Module = await new Promise((resolve, reject) => {
    const M = {
      locateFile: (p) => (p.endsWith('.data') ? urlData : base + p),
      getPreloadedPackage: (_nama, ukuran) => {
        const d = data; data = null;                           // lepaskan referensi setelah dipakai
        if (d && d.byteLength === ukuran) return d;
        hapusCacheModel();                                     // model di cache beda versi: unduh ulang oleh emscripten
        return null;
      },
      print: () => {},
      printErr: (t) => console.warn('[sherpa]', t),
      setStatus: () => {},
      onRuntimeInitialized: () => resolve(M),
      onAbort: (e) => reject(new Error(`WebAssembly berhenti: ${e}`)),
    };
    window.Module = M;
    muatSkrip(base + 'sherpa-onnx-wasm-main-asr.js').catch(reject);
  });
  // konfigurasi bawaan sherpa-onnx: ./encoder.onnx, ./decoder.onnx, ./joiner.onnx, ./tokens.txt (isi .data)
  const rec = window.createOnlineRecognizer(Module);
  return new Pengenal(rec);
}
