// Port JavaScript dari nlu_phoneme.parse_phonemes (Python). Logika harus identik:
// cek dengan `npm run cek-nlu` terhadap hasil Python di hasil/m1_finetune_full.csv.
// Pola fonem dibuat oleh ekspor_nlu_web.py -> public/nlu_patterns.json.

export function buatNlu(cfg) {
  const BUKAN = new Set(cfg.bukanFonem);
  const murah = new Set(cfg.cheapPairs.flatMap(([a, b]) => [`${a}\u0000${b}`, `${b}\u0000${a}`]));
  const biaya = (a, b) => (a === b ? 0 : murah.has(`${a}\u0000${b}`) ? cfg.cheapCost : 1);
  const lebihKecil = (x, y) => x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]);   // tuple (jarak, awal)
  const min3 = (a, b, c) => { let m = a; if (lebihKecil(b, m)) m = b; if (lebihKecil(c, m)) m = c; return m; };

  // semua (jarak, awal, akhir) tempat pola cocok dengan potongan teks dengan <= k edit
  function localMatches(pat, text, k) {
    const m = pat.length, n = text.length;
    let prev = Array.from({ length: n + 1 }, (_, j) => [0, j]);
    for (let i = 1; i <= m; i++) {
      const cur = [[i, 0]];
      for (let j = 1; j <= n; j++) {
        const c = biaya(pat[i - 1], text[j - 1]);
        const sub = [prev[j - 1][0] + c, prev[j - 1][1]];
        const del = [prev[j][0] + 1, prev[j][1]];
        const ins = [cur[j - 1][0] + 1, cur[j - 1][1]];
        cur.push(min3(sub, del, ins));
      }
      prev = cur;
    }
    const out = [];
    prev.forEach(([d, s], j) => { if (d <= k + 1e-9 && j > s) out.push([d, s, j]); });
    return out;
  }

  const banding = (a, b) => {                       // urutan tuple Python
    for (let i = 0; i < a.length; i++) {
      if (a[i] < b[i]) return -1;
      if (a[i] > b[i]) return 1;
    }
    return 0;
  };

  function parse(fonem, { rate = cfg.rate, kwRate = null } = {}) {
    const text = fonem.filter((p) => !BUKAN.has(p));
    const cands = [];
    for (const { ph, kind, value } of cfg.patterns) {
      const m = ph.length;
      const k = Math.floor((kind !== 'item' ? (kwRate || rate) : rate) * m);
      for (const [d, s, e] of localMatches(ph, text, k)) cands.push([-(m - d), d, s, e, kind, value]);
    }
    cands.sort(banding);
    const used = new Set(), items = [];
    let hapus = false, centang = false;
    for (const [, , s, e, kind, val] of cands) {
      let tumpang = false;
      for (let p = s; p < e; p++) if (used.has(p)) { tumpang = true; break; }
      if (tumpang) continue;
      for (let p = s; p < e; p++) used.add(p);
      if (kind === 'item') { if (!items.some(([s2, v2]) => s2 === s && v2 === val)) items.push([s, val]); }
      else if (kind === 'hapus') hapus = true;
      else centang = true;
    }
    items.sort(banding);
    const out = [];
    for (const [, v] of items) if (!out.includes(v)) out.push(v);
    const intent = hapus ? 'hapus' : centang ? 'centang' : out.length ? 'tambah' : 'none';
    return { intent, items: out };
  }

  return { parse };
}

export async function muatNlu(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Gagal memuat ${url} (HTTP ${r.status})`);
  return buatNlu(await r.json());
}
