// Status aplikasi (daftar, riwayat, pengaturan), disimpan di localStorage browser.
import { infoBarang, label } from './catalog.js';

const KUNCI = 'trolleytalk:v1';
export const PENGATURAN_AWAL = { jedaDiamMs: 700, sensitivitas: 'sedang', tampilkanFonem: true };

function muat() {
  try {
    const s = JSON.parse(localStorage.getItem(KUNCI) || '{}');
    // buang field lama (urlModel, jumlah) dari data yang tersimpan sebelum fitur itu dihapus
    const { urlModel, ...pengaturan } = s.pengaturan || {};
    const items = (s.items || []).map(({ jumlah, ...it }) => it);
    return { items, riwayat: s.riwayat || [], pengaturan: { ...PENGATURAN_AWAL, ...pengaturan } };
  } catch {
    return { items: [], riwayat: [], pengaturan: { ...PENGATURAN_AWAL } };
  }
}

export const state = muat();
const pendengar = new Set();
export const onUbah = (fn) => pendengar.add(fn);
export function simpan() {
  localStorage.setItem(KUNCI, JSON.stringify(state));
  pendengar.forEach((fn) => fn());
}

const cari = (nama) => state.items.find((x) => x.nama === nama);

function tambahItem(nama, sudah = false) {
  const { kategori } = infoBarang(nama);
  const it = { id: crypto.randomUUID?.() || String(Date.now() + Math.random()), nama, kategori, sudah, dibuat: Date.now() };
  state.items.push(it);
  return it;
}

const daftarLabel = (xs) => xs.map((x) => `"${label(x)}"`).join(', ');

// Terapkan hasil NLU {intent, items}. Mengembalikan pesan untuk notifikasi.
export function terapkanPerintah({ intent, items }) {
  if (intent === 'none' || !items.length) {
    return { ok: false, pesan: 'Barang tidak dikenali. Coba ucapkan lagi, misalnya "catat susu dan telur".' };
  }
  const baru = [], ada = [], berubah = [], tidakAda = [];
  for (const nama of items) {
    const it = cari(nama);
    if (intent === 'tambah') {
      if (!it) { tambahItem(nama); baru.push(nama); }
      else if (it.sudah) { it.sudah = false; berubah.push(nama); }
      else ada.push(nama);
    } else if (intent === 'centang') {
      if (!it) { tambahItem(nama, true); berubah.push(nama); }
      else { it.sudah = true; berubah.push(nama); }
    } else if (intent === 'hapus') {
      if (it) { state.items = state.items.filter((x) => x !== it); berubah.push(nama); }
      else tidakAda.push(nama);
    }
  }
  simpan();
  const bagian = [];
  if (intent === 'tambah') {
    if (baru.length) bagian.push(`${daftarLabel(baru)} berhasil ditambahkan`);
    if (berubah.length) bagian.push(`${daftarLabel(berubah)} dikembalikan ke "Belum Dibeli"`);
    if (ada.length) bagian.push(`${daftarLabel(ada)} sudah ada di daftar`);
  } else if (intent === 'centang') {
    bagian.push(`${daftarLabel(berubah)} ditandai sudah dibeli`);
  } else {
    if (berubah.length) bagian.push(`${daftarLabel(berubah)} dihapus dari daftar`);
    if (tidakAda.length) bagian.push(`${daftarLabel(tidakAda)} tidak ada di daftar`);
  }
  return { ok: true, pesan: bagian.join('. ') };
}

export function catatRiwayat(entri) {
  state.riwayat.unshift({ waktu: Date.now(), ...entri });
  state.riwayat = state.riwayat.slice(0, 100);
  simpan();
}

export function ubahItem(id, perubahan) {
  const it = state.items.find((x) => x.id === id);
  if (it) { Object.assign(it, perubahan); simpan(); }
}

export function hapusItem(id) {
  state.items = state.items.filter((x) => x.id !== id);
  simpan();
}
