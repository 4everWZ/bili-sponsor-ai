// SPDX-License-Identifier: GPL-3.0-only
// Adapted from wrinkle1146/BilibiliSponsorBlock (GPL-3.0), commit
// cfd3247812c0bef31bef5984b18bf3a0fee33d2d, src/ai/subtitleFetcher.ts.
// https://github.com/wrinkle1146/BilibiliSponsorBlock/blob/cfd3247812c0bef31bef5984b18bf3a0fee33d2d/src/ai/subtitleFetcher.ts
// Only the RFC 1321 MD5 and WBI signing helpers were adapted (TypeScript annotations removed).
// The extension uses the normal first-party session; no credentials are read/exported.
const MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
];

export function md5Hex(input) {
    const bytes = new TextEncoder().encode(input);
    const bitLen = bytes.length * 8;
    const paddedLen = (((bytes.length + 8) >> 6) + 1) << 6;
    const buf = new Uint8Array(paddedLen);
    buf.set(bytes);
    buf[bytes.length] = 0x80;
    const view = new DataView(buf.buffer);
    view.setUint32(paddedLen - 8, bitLen >>> 0, true);
    view.setUint32(paddedLen - 4, Math.floor(bitLen / 0x100000000) >>> 0, true);

    let a0 = 0x67452301;
    let b0 = 0xefcdab89;
    let c0 = 0x98badcfe;
    let d0 = 0x10325476;

    const s = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const k = new Uint32Array(64);
    for (let i = 0; i < 64; i++) {
        k[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 0x100000000) >>> 0;
    }

    const M = new Uint32Array(16);
    for (let offset = 0; offset < paddedLen; offset += 64) {
        for (let j = 0; j < 16; j++) {
            M[j] = view.getUint32(offset + j * 4, true);
        }
        let A = a0;
        let B = b0;
        let C = c0;
        let D = d0;
        for (let i = 0; i < 64; i++) {
            let F;
            let g;
            if (i < 16) {
                F = (B & C) | (~B & D);
                g = i;
            } else if (i < 32) {
                F = (D & B) | (~D & C);
                g = (5 * i + 1) & 15;
            } else if (i < 48) {
                F = B ^ C ^ D;
                g = (3 * i + 5) & 15;
            } else {
                F = C ^ (B | ~D);
                g = (7 * i) & 15;
            }
            const tmp = D;
            D = C;
            C = B;
            const sum = (A + F + k[i] + M[g]) >>> 0;
            const rot = ((sum << s[i]) | (sum >>> (32 - s[i]))) >>> 0;
            B = (B + rot) >>> 0;
            A = tmp;
        }
        a0 = (a0 + A) >>> 0;
        b0 = (b0 + B) >>> 0;
        c0 = (c0 + C) >>> 0;
        d0 = (d0 + D) >>> 0;
    }

    const out = new DataView(new ArrayBuffer(16));
    out.setUint32(0, a0, true);
    out.setUint32(4, b0, true);
    out.setUint32(8, c0, true);
    out.setUint32(12, d0, true);
    let hex = "";
    for (let i = 0; i < 16; i++) {
        hex += out.getUint8(i).toString(16).padStart(2, "0");
    }
    return hex;
}

export function extractWbiKeyFromUrl(url) {
    const tail = url.split("/").pop() || "";
    return tail.split(".")[0] || "";
}

export function buildWbiSignedQuery(
    params,
    imgKey,
    subKey,
    nowSec = Math.round(Date.now() / 1000)
) {
    const rawKey = imgKey + subKey;
    const mixinKey = MIXIN_KEY_ENC_TAB.map((i) => rawKey[i] ?? "").join("").slice(0, 32);
    const signed = {};
    for (const [key, val] of Object.entries({ ...params, wts: nowSec })) {
        signed[key] = String(val).replace(/[!'()*]/g, "");
    }
    const query = Object.keys(signed)
        .sort()
        .map((key) => `${encodeURIComponent(key)}=${encodeURIComponent(signed[key])}`)
        .join("&");
    const wRid = md5Hex(query + mixinKey);
    return `${query}&w_rid=${wRid}`;
}
