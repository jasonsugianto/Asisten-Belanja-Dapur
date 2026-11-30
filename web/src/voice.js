// Mikrofon -> 16 kHz -> deteksi awal/akhir ucapan (energi) -> M1 streaming.
// Audio diumpankan ke model selama orang bicara; setelah diam selama `jedaDiamMs`, ucapan diakhiri.
// Latensi = sejak potongan audio terakhir tiba sampai fonem final keluar (cara ukur sama dengan
// run_m1_zipformer.py), ditambah waktu NLU oleh pemanggil. Jeda diam tidak termasuk.

const MARGIN_DB = { rendah: 14, sedang: 10, tinggi: 6 };
const MAKS_UCAPAN_MS = 10000;

class Penurun {                                                // rata-rata kotak, ke 16 kHz
  constructor(rate) { this.r = rate / 16000; this.acc = 0; this.n = 0; this.t = 0; this.next = this.r; }
  proses(x) {
    if (this.r === 1) return x;
    const out = new Float32Array(Math.ceil(x.length / this.r) + 1); let k = 0;
    for (let i = 0; i < x.length; i++) {
      this.acc += x[i]; this.n++; this.t += 1;
      if (this.t >= this.next) { out[k++] = this.acc / this.n; this.acc = 0; this.n = 0; this.next += this.r; }
    }
    if (this.t > 1e6) { this.t -= 1e6; this.next -= 1e6; }
    return out.subarray(0, k);
  }
}

export class Pendengar {
  constructor({ pengenal, pengaturan, onLevel, onParsial, onMulaiUcapan, onUcapan }) {
    Object.assign(this, { pengenal, pengaturan, onLevel, onParsial, onMulaiUcapan, onUcapan });
    this.aktif = false;
  }

  async mulai() {
    this.media = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    this.ctx = new AudioContext();
    if (this.ctx.sampleRate < 16000) throw new Error(`Sample rate mikrofon ${this.ctx.sampleRate} Hz tidak didukung`);
    await this.ctx.audioWorklet.addModule(new URL('pcm-worklet.js', document.baseURI).href);
    this.src = this.ctx.createMediaStreamSource(this.media);
    this.node = new AudioWorkletNode(this.ctx, 'pcm-capture');
    this.penurun = new Penurun(this.ctx.sampleRate);
    this.node.port.onmessage = (e) => this.potongan(this.penurun.proses(e.data));
    this.src.connect(this.node);
    await this.ctx.resume();
    Object.assign(this, { berjalan: true, aktif: false, lantai: -50, berturut: 0, preroll: [] });
  }

  async hentikan() {
    if (this.aktif) this.akhiri(performance.now());
    this.berjalan = false;
    this.media?.getTracks().forEach((t) => t.stop());
    try { this.node?.disconnect(); this.src?.disconnect(); await this.ctx?.close(); } catch { /* sudah tertutup */ }
  }

  potongan(x) {
    if (!this.berjalan || !x.length) return;
    const tiba = performance.now();
    let e = 0;
    for (let i = 0; i < x.length; i++) e += x[i] * x[i];
    const db = 10 * Math.log10(e / x.length + 1e-12);
    this.onLevel?.(db);
    const p = this.pengaturan();
    const bicara = db > this.lantai + (MARGIN_DB[p.sensitivitas] ?? 10) && db > -62;
    const durMs = (x.length / 16000) * 1000;

    if (!this.aktif) {
      // perkiraan derau latar: cepat turun, lambat naik
      this.lantai = db < this.lantai ? 0.7 * this.lantai + 0.3 * db : 0.97 * this.lantai + 0.03 * db;
      this.preroll.push(x); if (this.preroll.length > 3) this.preroll.shift();
      this.berturut = bicara ? this.berturut + 1 : 0;
      if (this.berturut >= 2) {                                // 200 ms suara berturut-turut = ucapan dimulai
        this.stream = this.pengenal.streamBaru();
        for (const c of this.preroll) this.pengenal.terima(this.stream, c);
        Object.assign(this, { aktif: true, diamMs: 0, lamaMs: 0, preroll: [], berturut: 0 });
        this.onMulaiUcapan?.();
        this.onParsial?.(this.pengenal.fonem(this.stream));
      }
      return;
    }

    this.pengenal.terima(this.stream, x);
    this.lamaMs += durMs;
    this.diamMs = bicara ? 0 : this.diamMs + durMs;
    if (this.diamMs >= p.jedaDiamMs || this.lamaMs >= MAKS_UCAPAN_MS) this.akhiri(tiba);
    else this.onParsial?.(this.pengenal.fonem(this.stream));
  }

  akhiri(tiba) {
    this.aktif = false;
    const s = this.stream; this.stream = null;
    this.pengenal.akhiri(s);
    const fonem = this.pengenal.fonem(s);
    this.pengenal.bebaskan(s);
    this.onUcapan?.({ fonem, tiba });
  }
}
