// 50 barang yang dikenali M1 (sama dengan LEXICON di nlu.py), dengan kategori dan ikon.
export const KATEGORI = ['Sayur & Buah', 'Dairy', 'Protein', 'Bumbu', 'Bahan Pokok', 'Minuman', 'Rumah Tangga'];

const DATA = {
  'Sayur & Buah': {
    bayam: '🥬', tomat: '🍅', wortel: '🥕', kentang: '🥔', kangkung: '🥬', jeruk: '🍊', timun: '🥒', kol: '🥬',
    sawi: '🥬', brokoli: '🥦', buncis: '🫛', pisang: '🍌', semangka: '🍉', apel: '🍎',
  },
  Dairy: { susu: '🥛', mentega: '🧈' },
  Protein: {
    telur: '🥚', 'telur puyuh': '🥚', ayam: '🍗', 'daging sapi': '🥩', ikan: '🐟', udang: '🦐', tempe: '🟫', tahu: '⬜',
  },
  Bumbu: {
    cabai: '🌶️', 'bawang merah': '🧅', 'bawang putih': '🧄', 'bawang bombay': '🧅', garam: '🧂', 'gula merah': '🟤',
    'kecap manis': '🍶', 'kecap asin': '🍶', 'saus sambal': '🌶️', jahe: '🫚', kunyit: '🟠',
  },
  'Bahan Pokok': {
    beras: '🍚', 'minyak goreng': '🛢️', 'gula pasir': '🍬', 'tepung beras': '🌾', 'tepung terigu': '🌾',
    'mie instan': '🍜', roti: '🍞', santan: '🥥',
  },
  Minuman: { 'teh celup': '🍵', kopi: '☕', 'air mineral': '💧', 'jus jeruk': '🧃', sirup: '🍹' },
  'Rumah Tangga': { 'sabun cuci piring': '🧴', tisu: '🧻' },
};

export const KATALOG = {};
for (const [kategori, isi] of Object.entries(DATA)) {
  for (const [nama, ikon] of Object.entries(isi)) KATALOG[nama] = { nama, kategori, ikon };
}

export const label = (nama) => nama.replace(/\b\w/g, (c) => c.toUpperCase());
export const infoBarang = (nama) => KATALOG[nama] || { nama, kategori: 'Lainnya', ikon: '🛒' };
