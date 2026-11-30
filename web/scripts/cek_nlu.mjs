// Bandingkan NLU JavaScript (src/nlu.js) dengan hasil NLU Python yang tersimpan di CSV hasil M1.
//   npm run cek-nlu
//   node scripts/cek_nlu.mjs ../hasil/m1_finetune_full.csv public/nlu_patterns.json
import { readFileSync } from 'node:fs';
import { buatNlu } from '../src/nlu.js';

const [csvPath = '../hasil/m1_finetune_full.csv', polaPath = 'public/nlu_patterns.json'] = process.argv.slice(2);

function bacaCsv(teks) {
  const baris = []; let sel = '', row = [], kutip = false;
  for (let i = 0; i < teks.length; i++) {
    const c = teks[i];
    if (kutip) {
      if (c === '"' && teks[i + 1] === '"') { sel += '"'; i++; }
      else if (c === '"') kutip = false;
      else sel += c;
    } else if (c === '"') kutip = true;
    else if (c === ',') { row.push(sel); sel = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && teks[i + 1] === '\n') i++;
      row.push(sel); sel = ''; if (row.length > 1 || row[0] !== '') baris.push(row); row = [];
    } else sel += c;
  }
  if (sel || row.length) { row.push(sel); baris.push(row); }
  const [kepala, ...isi] = baris;
  return isi.map((r) => Object.fromEntries(kepala.map((k, i) => [k.replace(/^\uFEFF/, ''), r[i] ?? ''])));
}

const nlu = buatNlu(JSON.parse(readFileSync(polaPath, 'utf-8')));
const rows = bacaCsv(readFileSync(csvPath, 'utf-8')).filter((r) => r.hyp_ph);
let beda = 0;
for (const r of rows) {
  const p = nlu.parse(r.hyp_ph.split(' '));
  const itemsPy = r.pred_items ? r.pred_items.split('|') : [];
  if (p.intent !== r.pred_intent || p.items.join('|') !== itemsPy.join('|')) {
    if (beda++ < 10) console.log(`BEDA ${r.spk}/${r.id}: python ${r.pred_intent} [${itemsPy}] | js ${p.intent} [${p.items}]`);
  }
}
console.log(`${rows.length} rekaman, ${rows.length - beda} sama, ${beda} beda`);
if (!rows.length || beda) process.exit(1);
