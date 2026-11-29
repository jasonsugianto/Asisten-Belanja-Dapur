const svg = (d, w = 24) =>
  `<svg viewBox="0 0 24 24" width="${w}" height="${w}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;

export const ikon = {
  mic: (w) => svg('<rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10a7 7 0 0 0 14 0"/><path d="M12 17v4"/><path d="M8 21h8"/>', w),
  keranjang: (w) => svg('<circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/><path d="M2 3h3l2.6 11.2a2 2 0 0 0 2 1.6h8.1a2 2 0 0 0 2-1.5L21.5 7H6.2"/>', w),
  gear: (w) => svg('<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/>', w),
  kanan: (w = 18) => svg('<path d="m9 18 6-6-6-6"/>', w),
  atas: (w = 18) => svg('<path d="m18 15-6-6-6 6"/>', w),
  bawah: (w = 18) => svg('<path d="m6 9 6 6 6-6"/>', w),
  centang: (w = 16) => svg('<path d="M20 6 9 17l-5-5"/>', w),
  silang: (w = 18) => svg('<path d="M18 6 6 18M6 6l12 12"/>', w),
  rumah: (w) => svg('<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>', w),
  daftar: (w) => svg('<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>', w),
  grafik: (w) => svg('<path d="M6 20V10M12 20V4M18 20v-6"/>', w),
  lampu: (w = 20) => svg('<path d="M9 18h6M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1V17h6v-.2c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2z"/>', w),
  sampah: (w = 18) => svg('<path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/>', w),
};

export const logo = `<svg viewBox="0 0 48 40" width="40" height="34" aria-hidden="true">
  <path d="M3 5h6l4.5 19h20l4.5-14H11" fill="none" stroke="#22C55E" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="16" cy="32" r="3.5" fill="#22C55E"/><circle cx="31" cy="32" r="3.5" fill="#22C55E"/>
  <path d="M40 4a9 9 0 0 1 0 12M44 1a14 14 0 0 1 0 18" fill="none" stroke="#22C55E" stroke-width="2.5" stroke-linecap="round"/>
</svg>`;
