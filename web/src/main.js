import { KATEGORI, label, infoBarang } from './catalog.js';
import { state, simpan, onUbah, terapkanPerintah, catatRiwayat, ubahItem, hapusItem } from './store.js';
import { muatNlu } from './nlu.js';
import { muatPengenal, hapusCacheModel, VERSI_CACHE } from './asr.js';
import { Pendengar } from './voice.js';
import { URL_MODEL_BAWAAN, UKURAN_MODEL_MB } from './config.js';
import { ikon, logo } from './icons.js';

const app = document.getElementById('app');
const ui = {
  tab: 'beranda', filter: 'Semua', buka: { sudah: true, belum: true }, sheet: null, toast: null,
  suara: { status: 'belum', pesan: '', progres: null }, latensi: null,
};
const TIPS = [
  'Ucapkan: “Tolong catat susu dan telur” untuk menambah barang.',
  'Ucapkan: “Telur sudah diambil” untuk menandai barang sudah dibeli.',
  'Ucapkan: “Batal beli cabai” untuk menghapus barang dari daftar.',
  'Bicara dengan jelas dekat ponsel. Setelah Anda diam sejenak, perintah langsung diproses.',
];
const tip = TIPS[Math.floor(Math.random() * TIPS.length)];
let nlu = null, pengenal = null, pendengar = null, timerToast = 0, timerBerhasil = 0;
const level = new Array(28).fill(-70);

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const urlModel = () => state.pengaturan.urlModel || URL_MODEL_BAWAAN;
const jam = (t) => new Date(t).toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' });

// ---------------------------------------------------------------- suara
function aturSuara(status, extra = {}) {
  ui.suara = { status, pesan: '', progres: null, ...extra };
  render();
}

async function siapkanModel() {
  if (pengenal) return true;
  aturSuara('memuat', { pesan: 'Menyiapkan model…' });
  try {
    if (!nlu) nlu = await muatNlu(new URL('nlu_patterns.json', document.baseURI).href);
    pengenal = await muatPengenal(urlModel(), (p) => {
      if (p.tahap === 'unduh') {
        const persen = p.total ? Math.round((p.dapat / p.total) * 100) : null;
        const mb = (p.dapat / 1e6).toFixed(0);
        aturSuara('memuat', { pesan: persen != null ? `Mengunduh model… ${persen}%` : `Mengunduh model… ${mb} MB`, progres: persen });
      } else if (p.tahap === 'cache') aturSuara('memuat', { pesan: 'Memuat model dari penyimpanan…' });
      else aturSuara('memuat', { pesan: 'Menyiapkan pengenal suara…' });
    });
    aturSuara('siap');
    return true;
  } catch (e) {
    console.error(e);
    aturSuara('galat', { pesan: e.message || String(e) });
    return false;
  }
}

async function mulaiDengar() {
  pendengar = new Pendengar({
    pengenal,
    pengaturan: () => state.pengaturan,
    onLevel: (db) => { level.shift(); level.push(db); gambarGelombang(); },
    onMulaiUcapan: () => tulisParsial([]),
    onParsial: tulisParsial,
    onUcapan: tanganiUcapan,
  });
  try {
    await pendengar.mulai();
    aturSuara('mendengar');
  } catch (e) {
    pendengar = null;
    const pesan = {
      NotAllowedError: 'Izin mikrofon ditolak. Izinkan mikrofon di pengaturan browser, lalu ketuk lagi.',
      SecurityError: 'Mikrofon hanya bisa dipakai lewat HTTPS.',
      NotFoundError: 'Mikrofon tidak ditemukan di perangkat ini.',
      NotReadableError: 'Mikrofon sedang dipakai aplikasi lain.',
    }[e?.name] || e?.message || String(e);
    aturSuara('galat', { pesan, mic: true });
  }
}

async function berhentiDengar() {
  clearTimeout(timerBerhasil);
  const p = pendengar; pendengar = null;
  if (p) await p.hentikan();
  if (pengenal) aturSuara('siap');
}

async function tekanMic() {
  const s = ui.suara.status;
  if (s === 'memuat') return;
  if (pendengar) return berhentiDengar();
  if (!pengenal) { if (await siapkanModel()) await mulaiDengar(); return; }
  await mulaiDengar();
}

function tanganiUcapan({ fonem, tiba }) {
  const fonemBersih = fonem.filter((p) => p !== '|');
  if (fonemBersih.length < 2) return;                          // hanya derau
  const hasil = nlu.parse(fonem);
  const latensiMs = performance.now() - tiba;
  const { ok, pesan } = terapkanPerintah(hasil);
  ui.latensi = latensiMs;
  catatRiwayat({ fonem: fonem.join(' '), intent: hasil.intent, items: hasil.items, latensiMs: Math.round(latensiMs), ok, pesan });
  tampilkanToast(pesan, ok);
  if (ok) {
    aturSuara('berhasil', { pesan });
    clearTimeout(timerBerhasil);
    timerBerhasil = setTimeout(() => { if (pendengar && ui.suara.status === 'berhasil') aturSuara('mendengar'); }, 1600);
  }
}

function tulisParsial(fonem) {
  const el = document.getElementById('parsial');
  if (!el) return;
  el.textContent = state.pengaturan.tampilkanFonem ? fonem.join(' ').replace(/ ?\| ?/g, ' · ') : '';
}

function gambarGelombang() {
  const el = document.getElementById('gelombang');
  if (!el) return;
  const bars = el.children;
  for (let i = 0; i < bars.length; i++) {
    const h = Math.max(8, Math.min(100, ((level[i] + 70) / 55) * 100));
    bars[i].style.height = `${h}%`;
  }
}

function tampilkanToast(pesan, ok = true) {
  ui.toast = { pesan, ok };
  clearTimeout(timerToast);
  timerToast = setTimeout(() => { ui.toast = null; render(); }, 3500);
  render();
}

// ---------------------------------------------------------------- tampilan
function kartuSuara() {
  const { status, pesan, progres } = ui.suara;
  const judul = {
    belum: 'Ketuk mikrofon untuk mulai',
    memuat: pesan,
    siap: 'Siap mendengarkan',
    mendengar: 'Sedang mendengarkan…',
    berhasil: pesan,
    galat: ui.suara.mic ? 'Mikrofon belum bisa dipakai' : 'Pengenal suara belum siap',
  }[status];
  const sub = {
    belum: `Model suara (±${UKURAN_MODEL_MB} MB) diunduh sekali, lalu disimpan di browser.`,
    memuat: 'Ini hanya terjadi sekali. Pengenalan suara berjalan di perangkat Anda.',
    siap: 'Ketuk mikrofon, lalu sebutkan barang yang ingin ditambahkan ke daftar belanjaan.',
    mendengar: 'Katakan nama barang yang ingin ditambahkan ke daftar belanjaan.',
    berhasil: ui.latensi != null ? `Diproses dalam ${Math.round(ui.latensi)} ms setelah Anda selesai bicara.` : '',
    galat: pesan,
  }[status];
  const tengah = status === 'memuat'
    ? '<div class="spinner" aria-hidden="true"></div>'
    : status === 'berhasil' ? `<span class="mic-ikon">${ikon.centang(34)}</span>` : `<span class="mic-ikon">${ikon.mic(34)}</span>`;
  return `
  <section class="kartu-suara s-${status}" aria-live="polite">
    <button class="tombol-mic" data-aksi="mic" aria-label="${pendengar ? 'Berhenti mendengarkan' : 'Mulai mendengarkan'}" ${status === 'memuat' ? 'disabled' : ''}>
      ${tengah}
    </button>
    <div class="teks-suara">
      <h2>${esc(judul)}</h2>
      <p>${esc(sub)}</p>
      ${status === 'memuat' && progres != null ? `<div class="progres"><span style="width:${progres}%"></span></div>` : ''}
      ${status === 'mendengar' ? `<div class="gelombang" id="gelombang">${level.map(() => '<i></i>').join('')}</div><div class="parsial" id="parsial"></div>` : ''}
      ${status === 'galat' && !ui.suara.mic ? '<button class="tautan" data-aksi="pengaturan">Buka Pengaturan</button>' : ''}
    </div>
  </section>`;
}

function chips() {
  return `<div class="chips" role="tablist">${['Semua', ...KATEGORI].map((k) =>
    `<button class="chip ${ui.filter === k ? 'aktif' : ''}" data-aksi="filter" data-nilai="${esc(k)}">${esc(k)}</button>`).join('')}</div>`;
}

const tersaring = () => state.items.filter((x) => ui.filter === 'Semua' || x.kategori === ui.filter);

function barisItem(it) {
  const info = infoBarang(it.nama);
  return `
  <li class="item ${it.sudah ? 'sudah' : ''}">
    <button class="cek" data-aksi="toggle" data-id="${it.id}" aria-label="${it.sudah ? 'Tandai belum dibeli' : 'Tandai sudah dibeli'}: ${esc(label(it.nama))}">
      ${it.sudah ? ikon.centang(16) : ''}
    </button>
    <button class="isi-item" data-aksi="detail" data-id="${it.id}">
      <span class="ubin">${info.ikon}</span>
      <span class="nama-item"><b>${esc(label(it.nama))}</b><small>${esc(it.jumlah || it.kategori)}</small></span>
      <span class="panah">${ikon.kanan()}</span>
    </button>
  </li>`;
}

function seksi(kunci, judul, items) {
  const buka = ui.buka[kunci];
  return `
  <section class="seksi seksi-${kunci}">
    <button class="kepala-seksi" data-aksi="lipat" data-nilai="${kunci}" aria-expanded="${buka}">
      <span class="tanda">${kunci === 'sudah' ? ikon.centang(14) : ''}</span>
      <span>${judul} (${items.length})</span>
      <span class="lipat">${buka ? ikon.atas() : ikon.bawah()}</span>
    </button>
    ${buka ? (items.length ? `<ul>${items.map(barisItem).join('')}</ul>` : '<p class="kosong-kecil">Belum ada barang.</p>') : ''}
  </section>`;
}

function ringkasan() {
  const n = state.items.length, selesai = state.items.filter((x) => x.sudah).length;
  return `
  <button class="kartu-ringkas" data-aksi="tab" data-nilai="daftar">
    <span class="ikon-hijau">${ikon.keranjang(22)}</span>
    <span class="nama-item"><b>Daftar Belanjaan</b><small>${n} item • ${selesai} selesai</small></span>
    <span class="panah">${ikon.kanan()}</span>
  </button>`;
}

function halamanBeranda() {
  const xs = tersaring();
  const isi = state.items.length
    ? seksi('sudah', 'Sudah Dibeli', xs.filter((x) => x.sudah)) + seksi('belum', 'Belum Dibeli', xs.filter((x) => !x.sudah))
    : '<div class="kosong"><p><b>Daftar masih kosong.</b></p><p>Ketuk mikrofon lalu ucapkan, misalnya, “Tolong catat susu dan telur”.</p></div>';
  return `${kartuSuara()}${ringkasan()}${chips()}${isi}
  <aside class="tips"><span>${ikon.lampu()}</span><p><b>Tips:</b> ${esc(tip)}</p></aside>`;
}

function halamanDaftar() {
  const xs = tersaring();
  const grup = KATEGORI.concat('Lainnya').map((k) => [k, xs.filter((x) => x.kategori === k)]).filter(([, v]) => v.length);
  const n = state.items.length, selesai = state.items.filter((x) => x.sudah).length;
  return `
  <div class="judul-halaman"><h2>Daftar Belanjaan</h2><p>${n} item • ${selesai} selesai</p></div>
  ${chips()}
  ${grup.length ? grup.map(([k, v]) => `
    <section class="seksi"><div class="kepala-grup">${esc(k)} <span>${v.length}</span></div>
    <ul>${v.sort((a, b) => a.sudah - b.sudah).map(barisItem).join('')}</ul></section>`).join('')
    : '<div class="kosong"><p>Tidak ada barang di kategori ini.</p></div>'}
  ${n ? `<div class="aksi-bawah">
    <button class="tombol sekunder" data-aksi="hapus-selesai" ${selesai ? '' : 'disabled'}>Hapus yang sudah dibeli</button>
    <button class="tombol bahaya" data-aksi="kosongkan">Kosongkan daftar</button></div>` : ''}`;
}

const NAMA_INTENT = { tambah: 'Tambah', centang: 'Centang', hapus: 'Hapus', none: 'Tidak dikenali' };
function halamanRiwayat() {
  const r = state.riwayat;
  const lat = r.map((x) => x.latensiMs).filter((x) => x != null).sort((a, b) => a - b);
  const p50 = lat.length ? lat[Math.floor((lat.length - 1) / 2)] : null;
  return `
  <div class="judul-halaman"><h2>Riwayat Perintah</h2><p>${r.length} perintah${p50 != null ? ` • median latensi ${p50} ms` : ''}</p></div>
  ${r.length ? `<ul class="riwayat">${r.map((x) => `
    <li class="${x.ok ? '' : 'gagal'}">
      <div class="baris-riwayat"><span class="lencana l-${x.intent}">${NAMA_INTENT[x.intent] || x.intent}</span>
        <time>${jam(x.waktu)}</time><span class="lat">${x.latensiMs} ms</span></div>
      <p>${esc(x.items.length ? x.items.map(label).join(', ') : x.pesan)}</p>
      ${state.pengaturan.tampilkanFonem ? `<code>${esc(x.fonem)}</code>` : ''}
    </li>`).join('')}</ul>
    <div class="aksi-bawah"><button class="tombol sekunder" data-aksi="hapus-riwayat">Hapus riwayat</button></div>`
    : '<div class="kosong"><p>Belum ada perintah suara.</p></div>'}`;
}

function sheet() {
  if (!ui.sheet) return '';
  let isi = '';
  if (ui.sheet.jenis === 'item') {
    const it = state.items.find((x) => x.id === ui.sheet.id);
    if (!it) { ui.sheet = null; return ''; }
    const info = infoBarang(it.nama);
    isi = `
      <div class="detail-kepala"><span class="ubin besar">${info.ikon}</span><div><h3>${esc(label(it.nama))}</h3><p>${esc(it.kategori)}</p></div></div>
      <label class="field">Jumlah / catatan<input id="jumlah" value="${esc(it.jumlah)}" placeholder="mis. 1 liter, 2 pack" maxlength="40"></label>
      <button class="tombol utama" data-aksi="toggle" data-id="${it.id}">${it.sudah ? 'Tandai belum dibeli' : 'Tandai sudah dibeli'}</button>
      <button class="tombol bahaya" data-aksi="hapus-item" data-id="${it.id}">${ikon.sampah()} Hapus dari daftar</button>`;
  } else {
    const p = state.pengaturan;
    isi = `
      <h3>Pengaturan</h3>
      <div class="info-model"><b>Model suara</b><p>M1 Zipformer streaming fine-tune (int8), berjalan di browser dengan sherpa-onnx WebAssembly.</p>
        <p>Status: ${pengenal ? 'siap' : ui.suara.status === 'memuat' ? 'sedang dimuat' : 'belum dimuat'}</p></div>
      <label class="field">URL model (.data)<input id="url-model" value="${esc(p.urlModel)}" placeholder="${esc(URL_MODEL_BAWAAN || 'https://huggingface.co/<user>/trolleytalk-m1/resolve/main/wasm/sherpa-onnx-wasm-main-asr.data')}"></label>
      <p class="catatan">Kosongkan untuk memakai URL bawaan${URL_MODEL_BAWAAN ? '' : ' (belum diatur di Vercel)'}. Perubahan berlaku setelah halaman dimuat ulang.</p>
      <label class="field">Jeda diam sebelum diproses: <b id="nilai-jeda">${p.jedaDiamMs} ms</b>
        <input id="jeda" type="range" min="400" max="1500" step="100" value="${p.jedaDiamMs}"></label>
      <label class="field">Sensitivitas mikrofon
        <select id="sensitivitas">${['rendah', 'sedang', 'tinggi'].map((s) => `<option value="${s}" ${p.sensitivitas === s ? 'selected' : ''}>${s[0].toUpperCase() + s.slice(1)}</option>`).join('')}</select></label>
      <label class="saklar"><input id="fonem" type="checkbox" ${p.tampilkanFonem ? 'checked' : ''}> Tampilkan fonem yang terdengar</label>
      <div class="aksi-bawah kolom">
        <button class="tombol sekunder" data-aksi="hapus-cache">Hapus model dari penyimpanan</button>
        <button class="tombol bahaya" data-aksi="kosongkan">Kosongkan daftar belanjaan</button>
      </div>`;
  }
  return `<div class="latar" data-aksi="tutup"></div>
  <div class="sheet" role="dialog" aria-modal="true"><button class="tutup" data-aksi="tutup" aria-label="Tutup">${ikon.silang()}</button>${isi}</div>`;
}

function toast() {
  if (!ui.toast) return '';
  return `<div class="toast ${ui.toast.ok ? '' : 'gagal'}" role="status">
    <span class="tanda">${ui.toast.ok ? ikon.centang(16) : '!'}</span><p>${esc(ui.toast.pesan)}</p>
    <button data-aksi="tutup-toast" aria-label="Tutup notifikasi">${ikon.silang(16)}</button></div>`;
}

function render() {
  const fokus = document.activeElement?.id;
  const halaman = { beranda: halamanBeranda, daftar: halamanDaftar, riwayat: halamanRiwayat }[ui.tab]();
  app.innerHTML = `
  <header class="atas">
    <div class="merek">${logo}<span>TrolleyTalk</span></div>
    <button class="ikon-btn" data-aksi="pengaturan" aria-label="Pengaturan">${ikon.gear(22)}</button>
  </header>
  <main>${halaman}</main>
  ${toast()}
  <nav class="bawah">${[['beranda', 'Beranda', ikon.rumah], ['daftar', 'Daftar', ikon.daftar], ['riwayat', 'Riwayat', ikon.grafik]]
    .map(([k, t, f]) => `<button class="${ui.tab === k ? 'aktif' : ''}" data-aksi="tab" data-nilai="${k}">${f(22)}<span>${t}</span></button>`).join('')}</nav>
  ${sheet()}`;
  if (ui.suara.status === 'mendengar') gambarGelombang();
  if (fokus) document.getElementById(fokus)?.focus();
}

// ---------------------------------------------------------------- interaksi
app.addEventListener('click', async (ev) => {
  const el = ev.target.closest('[data-aksi]');
  if (!el || el.disabled) return;
  const { aksi, nilai, id } = el.dataset;
  switch (aksi) {
    case 'mic': return tekanMic();
    case 'tab': ui.tab = nilai; window.scrollTo(0, 0); break;
    case 'filter': ui.filter = nilai; break;
    case 'lipat': ui.buka[nilai] = !ui.buka[nilai]; break;
    case 'toggle': { const it = state.items.find((x) => x.id === id); if (it) ubahItem(id, { sudah: !it.sudah }); return; }
    case 'detail': ui.sheet = { jenis: 'item', id }; break;
    case 'hapus-item': hapusItem(id); ui.sheet = null; tampilkanToast('Barang dihapus dari daftar'); return;
    case 'pengaturan': ui.sheet = { jenis: 'pengaturan' }; break;
    case 'tutup': ui.sheet = null; simpan(); return;
    case 'tutup-toast': ui.toast = null; break;
    case 'hapus-selesai': state.items = state.items.filter((x) => !x.sudah); simpan(); return;
    case 'kosongkan':
      if (confirm('Kosongkan seluruh daftar belanjaan?')) { state.items = []; ui.sheet = null; simpan(); }
      return;
    case 'hapus-riwayat': state.riwayat = []; simpan(); return;
    case 'hapus-cache': {
      const ok = await hapusCacheModel();
      tampilkanToast(ok ? 'Model dihapus dari penyimpanan. Model akan diunduh ulang saat dipakai.' : 'Tidak ada model tersimpan.', true);
      return;
    }
    default: return;
  }
  render();
});

app.addEventListener('input', (ev) => {
  const t = ev.target;
  if (t.id === 'jumlah' && ui.sheet?.jenis === 'item') {
    const it = state.items.find((x) => x.id === ui.sheet.id);
    if (it) { it.jumlah = t.value; localStorage.setItem('trolleytalk:v1', JSON.stringify(state)); }
  } else if (t.id === 'jeda') {
    state.pengaturan.jedaDiamMs = Number(t.value);
    document.getElementById('nilai-jeda').textContent = `${t.value} ms`;
    localStorage.setItem('trolleytalk:v1', JSON.stringify(state));
  }
});

app.addEventListener('change', (ev) => {
  const t = ev.target;
  if (t.id === 'url-model') state.pengaturan.urlModel = t.value.trim();
  else if (t.id === 'sensitivitas') state.pengaturan.sensitivitas = t.value;
  else if (t.id === 'fonem') state.pengaturan.tampilkanFonem = t.checked;
  else return;                    // jumlah & jeda sudah disimpan saat 'input'; render ulang di sini memutus klik
  simpan();
});

onUbah(render);
render();

// muat otomatis bila model sudah tersimpan di browser (tanpa unduh ulang)
(async () => {
  try {
    const url = urlModel();
    if (url && (await (await caches.open(VERSI_CACHE)).match(url))) siapkanModel();
  } catch { /* Cache Storage tidak tersedia */ }
})();

// untuk pengujian tanpa mikrofon: window.__trolley.ucapan(['s','u','s','u'])
window.__trolley = {
  async ucapan(fonem) {
    if (!nlu) nlu = await muatNlu(new URL('nlu_patterns.json', document.baseURI).href);
    tanganiUcapan({ fonem, tiba: performance.now() });
  },
};
