"""Unggah model M1 fine-tune (ONNX int8) ke Hugging Face Hub untuk web TrolleyTalk.
  hf auth login                     (sekali; token dengan izin "Write")
  python unggah_model_hf.py --repo <user>/trolleytalk-m1
Bawaan --fold 2: putaran dengan loss val terendah (0,146). Repo dibuat publik supaya browser bisa
mengunduh tanpa login. Berkas WebAssembly (.data) diunggah belakangan dari Colab (DOKUMENTASI_WEB.md)."""
import argparse, json
from pathlib import Path
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="mis. jasonsugianto/trolleytalk-m1")
ap.add_argument("--fold", type=int, default=2)
ap.add_argument("--model-dir", default="models/m1_ft")
a = ap.parse_args()

d = Path(a.model_dir) / f"fold{a.fold}"
onnx = sorted(d.glob("*.int8.onnx"))
need = {p for p in ("encoder", "decoder", "joiner") if not any(f.name.startswith(p) for f in onnx)}
if need or not (d / "tokens.txt").exists():
    raise SystemExit(f"{d} tidak lengkap (kurang: {sorted(need) or 'tokens.txt'}). Ekstrak m1_ft.zip ke models/ dulu.")
info = json.loads((d / "info.json").read_text(encoding="utf-8")) if (d / "info.json").exists() else {}

kartu = f"""---
language: id
license: apache-2.0
tags: [sherpa-onnx, icefall, zipformer, streaming, phoneme-recognition, webassembly]
base_model: bookbot/pruned-transducer-stateless7-streaming-id
---
# TrolleyTalk M1: Zipformer streaming fonem, fine-tune

Model pengenal fonem bahasa Indonesia untuk asisten belanja dapur berbasis suara (TrolleyTalk).
Titik awal: `bookbot/pruned-transducer-stateless7-streaming-id`, di-fine-tune dengan rekaman perintah belanja
(putaran {a.fold}, epoch {info.get('epoch', '?')}, loss val {info.get('val_loss', float('nan')):.3f}).

Hasil 80 rekaman uji (pembicara dan kalimat baru, 5 putaran): item F1 0,966, intent 98,8%, kalimat benar 86,2%,
latensi p50/p95 31/38 ms (laptop, CPU, 2 thread).

- `onnx/`: encoder, decoder, joiner (int8) dan `tokens.txt` untuk sherpa-onnx.
- `wasm/sherpa-onnx-wasm-main-asr.data`: model yang sama, dikemas untuk sherpa-onnx WebAssembly (dipakai web).
"""

api = HfApi()
api.create_repo(a.repo, repo_type="model", private=False, exist_ok=True)
api.upload_folder(repo_id=a.repo, folder_path=str(d), path_in_repo="onnx",
                  allow_patterns=["*.int8.onnx", "tokens.txt", "info.json"],
                  commit_message=f"M1 fine-tune fold{a.fold} (int8)")
api.upload_file(path_or_fileobj=kartu.encode("utf-8"), path_in_repo="README.md", repo_id=a.repo,
                commit_message="Kartu model")
print("Tersimpan:", f"https://huggingface.co/{a.repo}/tree/main/onnx")
for f in api.list_repo_files(a.repo):
    print("  ", f)
