"""Ekspor pola NLU fonem (nlu_phoneme.py) ke JSON untuk web TrolleyTalk.
Web tidak bisa menjalankan g2p_id, jadi fonem setiap nama barang/kata perintah dihitung di sini.
  python ekspor_nlu_web.py                 -> web/public/nlu_patterns.json
Jalankan ulang setiap kali LEXICON / INTENT_* di nlu.py atau aturan di nlu_phoneme.py berubah.
Cek hasil port JavaScript:  cd web && npm run cek-nlu"""
import argparse, json
from pathlib import Path
import nlu_phoneme as N
from nlu import LEXICON, INTENT_HAPUS, INTENT_CENTANG

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="web/public/nlu_patterns.json")
a = ap.parse_args()

dec = {c: p for p, c in N._SYM.items()}                      # karakter internal -> fonem
patterns = []
for canon, aliases in LEXICON.items():
    for al in [canon] + aliases:
        patterns.append({"ph": list(N.to_phonemes(al)), "kind": "item", "value": canon, "src": al})
for kind, kws in (("hapus", INTENT_HAPUS), ("centang", INTENT_CENTANG)):
    for kw in kws:
        patterns.append({"ph": list(N.to_phonemes(kw)), "kind": kind, "value": kw, "src": kw})

# cek: urutan & isi sama dengan PATTERNS yang dipakai parse_phonemes
assert [(N.enc(p["ph"]), p["kind"], p["value"]) for p in patterns] == N.PATTERNS, "pola berbeda dengan nlu_phoneme.PATTERNS"

murah = sorted({tuple(sorted((dec[x], dec[y]))) for x, y in N._CHEAP})
out = {
    "versi": 1,
    "rate": 0.22,                    # parse_phonemes(rate=0.22) bawaan
    "cheapCost": N.CHEAP_COST,
    "cheapPairs": [list(p) for p in murah],
    "bukanFonem": sorted(N.BUKAN_FONEM),
    "patterns": patterns,
}
p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(patterns)} pola ({sum(x['kind'] == 'item' for x in patterns)} barang/alias), "
      f"{len(murah)} pasangan murah -> {p}")
