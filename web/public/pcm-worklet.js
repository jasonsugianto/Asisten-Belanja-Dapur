// AudioWorklet: kumpulkan audio mikrofon (mono) per ~100 ms lalu kirim ke halaman.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.n = Math.round(sampleRate * 0.1);
    this.buf = new Float32Array(this.n);
    this.pos = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) {
      let i = 0;
      while (i < ch.length) {
        const k = Math.min(ch.length - i, this.n - this.pos);
        this.buf.set(ch.subarray(i, i + k), this.pos);
        this.pos += k; i += k;
        if (this.pos === this.n) {
          this.port.postMessage(this.buf.slice(0));
          this.pos = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('pcm-capture', PcmCapture);
